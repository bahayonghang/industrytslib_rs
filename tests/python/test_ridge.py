"""用安装的 wheel 核对 Ridge 的窗口、推理包和内存边界。"""

import gc
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import industrytslib_rs as its
import numpy as np

_REFERENCES = Path(__file__).resolve().parents[2] / "evidence" / "references"
_ID = "MLTrainer:regressor:Ridge"
_COLUMNS = ["value", "double_value"]


def _case():
    reference = json.loads((_REFERENCES / "synthetic.json").read_text(encoding="utf-8"))
    return reference["items"][_ID]["rank_deficient"]


def _structure(inputs):
    params = inputs["parameters"]
    return dict(
        seq_len=len(inputs["windows"][0]),
        pred_len=params["pred_len"],
        target_columns=_COLUMNS,
        **params["ml_params"],
    )


def _sdk():
    directory = Path(os.environ["ITS_SDK_EXAMPLES"])
    if not directory.is_absolute():
        raise ValueError("ITS_SDK_EXAMPLES 必须是绝对路径")
    return directory / ("ridge_reference.exe" if os.name == "nt" else "ridge_reference")


def _run(command, request):
    return subprocess.run(
        command,
        input=json.dumps(request, allow_nan=False),
        stdout=subprocess.PIPE,
        encoding="utf-8",
        check=True,
        timeout=30,
    ).stdout


# 训练进程仅收到输入，不接触参考输出。进程退出后由无 Python 依赖的 SDK 推理。
_EXPORT = """
import json, sys
import industrytslib_rs as its
import numpy as np

data = json.load(sys.stdin)
params = data['parameters']
columns = ['value', 'double_value']
model = its.Ridge.fit(
    np.array(data['windows'], dtype=np.float64),
    np.array(data['targets'], dtype=np.float64),
    columns=columns, target_columns=columns, pred_len=params['pred_len'],
    mean=[data['mean'], 2 * data['mean']], scale=[data['scale']] * 2,
    fit_range=data['fit_range'], standardized=True, **params['ml_params'],
)
model.save(sys.argv[1], package_id='wheel')
"""


class RidgeTests(unittest.TestCase):
    def test_raw_training_uses_target_order_and_only_future_steps(self):
        # 单样本拟合只有截距；标签前缀属于历史，末两步按 b、a 顺序给出。
        windows = np.array([[[3.0, 5.0]]])
        targets = np.array([[[91.0, 92.0], [12.0, 3.0], [18.0, 5.0]]])
        model = its.Ridge.fit(
            windows,
            targets,
            columns=["a", "b"],
            target_columns=["b", "a"],
            pred_len=2,
            mean=[1.0, 6.0],
            scale=[2.0, 3.0],
            fit_range=(0, 4),
        )
        np.testing.assert_array_equal(model.intercept, [2.0, 1.0, 4.0, 2.0])
        prediction = model.predict(windows, columns=["a", "b"])
        np.testing.assert_array_equal(prediction, targets[:, -2:], strict=True)
        self.assertFalse(prediction.flags.writeable)

    def test_single_target_keeps_axes_and_rejects_bad_training_batches(self):
        # 唯一特征的斜率为 2；标签含历史，窗口和标签都是倒序切片。
        x = np.array([[[-1.0]], [[0.0]], [[1.0]]])[::-1]
        y = np.array([[[9.0], [-2.0]], [[9.0], [0.0]], [[9.0], [2.0]]])[::-1]
        settings = {
            "columns": ["x"],
            "target_columns": ["x"],
            "pred_len": 1,
            "alpha": 0.0,
            "fit_intercept": False,
            "mean": [0.0],
            "scale": [1.0],
            "fit_range": (0, 3),
        }
        model = its.Ridge.fit(x, y, **settings)
        output = model.predict(x, columns=["x"])
        self.assertEqual(output.shape, (3, 1, 1))
        np.testing.assert_allclose(output, y[:, -1:], atol=1e-12, rtol=0)
        np.testing.assert_allclose(model.coefficients, [[2.0]], atol=1e-12, rtol=0)
        labels = model.labels(y, target_columns=["x"])
        np.testing.assert_array_equal(labels, [[2.0], [0.0], [-2.0]])
        for array in (
            model.coefficients,
            model.intercept,
            model.design(x, columns=["x"]),
            labels,
        ):
            self.assertEqual(array.dtype, np.float64)
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        for wrong in (y[:2], y[:, :0], y.reshape(3, 1, 2), y.astype(np.float32)):
            with self.assertRaises(its.ShapeError):
                its.Ridge.fit(x, wrong, **settings)
        tiny = its.CancelToken(memory_bytes=x.nbytes + y.nbytes)
        with self.assertRaises(its.ResourceError):
            its.Ridge.fit(x, y, token=tiny, **settings)
        self.assertEqual(tiny.used_bytes, 0)

    def test_cold_sdk_export_wheel_load_and_converted_package(self):
        case = _case()
        inputs = case["inputs"]
        request = {"id": _ID, "branch": "rank_deficient", "inputs": inputs}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sdk"
            _run([_sdk(), "--export", path], request)
            for directory in (path, _REFERENCES / "ridge-v1"):
                with self.subTest(directory=directory.name):
                    model = its.Ridge.load(
                        directory, columns=_COLUMNS, **_structure(inputs)
                    )
                    windows = np.asarray(inputs["holdout"], dtype=np.float64)
                    prediction = model.predict(
                        windows, columns=_COLUMNS, standardized=True
                    )
                    self.assertEqual(prediction.dtype, np.float64)
                    self.assertEqual(prediction.shape, (len(windows), 2, 2))
                    np.testing.assert_allclose(
                        prediction[:, :, 0],
                        case["outputs"]["holdout_first_channel"],
                        atol=1e-8,
                        rtol=1e-9,
                    )

    def test_cold_wheel_export_sdk_load_without_labels(self):
        case = _case()
        inputs = case["inputs"]
        inference = {
            "columns": _COLUMNS,
            "structure": _structure(inputs),
            "standardized_windows": inputs["windows"],
        }
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "wheel"
            _run([sys.executable, "-I", "-B", "-c", _EXPORT, path], inputs)
            prediction = json.loads(_run([_sdk(), "--predict", path], inference))
        np.testing.assert_allclose(
            prediction, case["outputs"]["prediction"], atol=1e-10, rtol=1e-8
        )

    def test_strict_structure_columns_and_payload_validation(self):
        inputs = _case()["inputs"]
        spec = dict(columns=_COLUMNS, **_structure(inputs))
        path = _REFERENCES / "ridge-v1"
        model = its.Ridge.load(path, **spec)
        for change in (
            {"columns": _COLUMNS[::-1]},
            {"target_columns": _COLUMNS[::-1]},
            {"seq_len": 2},
            {"pred_len": 1},
            {"alpha": 0.5},
            {"fit_intercept": False},
        ):
            with (
                self.subTest(change=change),
                self.assertRaises(its.IndustryTSError) as exc,
            ):
                its.Ridge.load(path, **(spec | change))
            self.assertEqual(exc.exception.code, "invalid_package")
        with tempfile.TemporaryDirectory() as root:
            package = Path(root) / "saved"
            model.save(package, package_id="saved")
            with self.assertRaises(its.IndustryTSError):
                model.save(package, package_id="saved")
            empty = Path(root) / "existing"
            empty.mkdir()
            with self.assertRaises(its.ModelError):
                model.save(empty, package_id="existing")
            self.assertEqual(list(empty.iterdir()), [])
            with (package / "weights.json").open("ab") as file:
                file.write(b" ")
            with self.assertRaises(its.IndustryTSError) as exc:
                its.Ridge.load(package, **spec)
            self.assertEqual(exc.exception.code, "invalid_package")

    def test_shape_and_column_checks_precede_flat_prediction(self):
        inputs = _case()["inputs"]
        model = its.Ridge.load(
            _REFERENCES / "ridge-v1", columns=_COLUMNS, **_structure(inputs)
        )
        windows = np.asarray(inputs["windows"], dtype=np.float64)
        for wrong in (
            windows.transpose(0, 2, 1),
            windows.reshape(-1, 6),
            windows.astype(np.float32),
        ):
            with (
                self.subTest(shape=wrong.shape),
                self.assertRaises(its.IndustryTSError) as exc,
            ):
                model.predict(wrong, columns=_COLUMNS)
            self.assertEqual(exc.exception.code, "invalid_shape")
        for standardized in (True, False):
            with self.assertRaises(its.IndustryTSError) as exc:
                model.predict(
                    windows, columns=_COLUMNS[::-1], standardized=standardized
                )
            self.assertEqual(exc.exception.field, "columns")
        with self.assertRaises(its.IndustryTSError):
            model.predict(windows, columns=_COLUMNS, copy=False)

    def test_strided_readonly_snapshots_prediction_owner_and_budget(self):
        case = _case()
        inputs = case["inputs"]
        token = its.CancelToken()
        model = its.Ridge.load(
            _REFERENCES / "ridge-v1",
            columns=_COLUMNS,
            token=token,
            **_structure(inputs),
        )
        windows = np.asarray(inputs["windows"], dtype=np.float64)[::-2]
        windows.setflags(write=False)
        prediction = model.predict(
            windows, columns=_COLUMNS, standardized=True, original_units=False
        )
        self.assertEqual(sum(v["bytes"] for v in token.copies.values()), windows.nbytes)
        retained = prediction[:, 1, :]
        nbytes = prediction.nbytes
        del model, windows, prediction
        gc.collect()
        self.assertEqual(token.used_bytes, nbytes)
        with self.assertRaises(ValueError):
            retained.setflags(write=True)
        expected = np.asarray(case["outputs"]["prediction"])[::-2, 2:]
        np.testing.assert_allclose(retained, expected, atol=1e-10, rtol=1e-8)
        del retained
        gc.collect()
        self.assertEqual(token.used_bytes, 0)

    def test_per_call_cancel_and_quota_do_not_invalidate_model(self):
        inputs = _case()["inputs"]
        spec = dict(columns=_COLUMNS, **_structure(inputs))
        package = _REFERENCES / "ridge-v1"
        model = its.Ridge.load(package, **spec)
        windows = np.asarray(inputs["holdout"], dtype=np.float64)
        tiny = its.CancelToken(memory_bytes=windows.nbytes)
        with self.assertRaises(its.ResourceError):
            its.Ridge.load(package, token=tiny, **spec)
        with self.assertRaises(its.ResourceError):
            model.predict(windows, columns=_COLUMNS, token=tiny)
        self.assertEqual(tiny.used_bytes, 0)
        stop = its.CancelToken()
        stop.cancel()
        with self.assertRaises(its.CancelledError):
            model.predict(windows, columns=_COLUMNS, token=stop)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "cancelled"
            with self.assertRaises(its.CancelledError):
                model.save(path, package_id="stop", token=stop)
            self.assertFalse(path.exists())
        prediction = model.predict(windows, columns=_COLUMNS, standardized=True)
        self.assertEqual(prediction.shape, (len(windows), 2, 2))
