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

    def test_label_tail_copy_counts_only_compacted_values(self):
        inputs = _case()["inputs"]
        x = np.asarray(inputs["windows"])
        y = np.asarray(inputs["targets"])
        steps = inputs["parameters"]["pred_len"]
        settings = dict(
            columns=_COLUMNS, target_columns=_COLUMNS, pred_len=steps, standardized=True,
            mean=[inputs["mean"], 2 * inputs["mean"]], scale=[inputs["scale"]] * 2,
            fit_range=inputs["fit_range"], **inputs["parameters"]["ml_params"],
        )
        model = its.Ridge.fit(x, y, **settings)
        tail = y[:, -steps:]
        token = its.CancelToken()
        for batch in (tail, y):
            labels = model.labels(batch, target_columns=_COLUMNS, standardized=True, token=token)
            np.testing.assert_array_equal(labels, tail.reshape(len(y), -1))
        self.assertEqual(token.copies["ridge_label_tail"]["count"], 1)
        self.assertEqual(token.copies["ridge_label_tail"]["bytes"], tail.nbytes)

        for index in (0, 1, tail.size - 1):
            bad = y.copy()
            bad[:, -steps:].flat[index] = np.nan
            for fit in (False, True):
                with self.subTest(fit=fit, index=index):
                    token = its.CancelToken()
                    with self.assertRaises(its.ModelError) as caught:
                        if fit:
                            its.Ridge.fit(x, bad, **settings, token=token)
                        else:
                            model.labels(bad, target_columns=_COLUMNS, standardized=True, token=token)
                    self.assertEqual(caught.exception.field, "targets")
                    self.assertEqual(token.used_bytes, 0)
                    if index == 0:
                        self.assertNotIn("ridge_label_tail", token.copies)
                    else:
                        cost = token.copies["ridge_label_tail"]
                        self.assertEqual(cost["count"], 1)
                        self.assertEqual(cost["bytes"], index * y.itemsize)

    def test_fit_reserves_solver_and_full_label_snapshots_before_copy(self):
        x = np.ones((131072, 1, 1))
        opts = dict(
            columns=["x"], target_columns=["x"], pred_len=1,
            mean=[0.0], scale=[1.0], fit_range=(0, 3),
        )
        token = its.CancelToken(memory_bytes=3 << 20)
        with self.assertRaises(its.ResourceError):
            its.Ridge.fit(x, x, **opts, token=token)
        self.assertEqual(token.used_bytes, 0)
        self.assertFalse(any(key.startswith("numpy_") for key in token.copies))

        # 前缀原地压紧后，原始标签的整块分配仍与求解器同时存活。
        x = x[:64]
        y = np.full((len(x), 9, 1), 7.0)
        y[:, -1] = 2.0
        owner = its.CancelToken()
        model = its.Ridge.fit(x, y, **opts, standardized=True, token=owner)
        peak = owner.peak_bytes
        np.testing.assert_array_equal(model.intercept, [2.0])
        self.assertEqual(owner.copies["numpy_writable"]["bytes"], x.nbytes + y.nbytes)
        del model
        self.assertEqual(owner.used_bytes, 0)
        short = its.CancelToken(memory_bytes=peak - 1)
        with self.assertRaises(its.ResourceError):
            its.Ridge.fit(x, y, **opts, standardized=True, token=short)
        self.assertEqual(short.used_bytes, 0)
        self.assertFalse(any(key.startswith("numpy_") for key in short.copies))
        exact = its.CancelToken(memory_bytes=peak)
        fitted = its.Ridge.fit(x, y, **opts, standardized=True, token=exact)
        np.testing.assert_array_equal(fitted.predict(x, columns=["x"]), 2.0)
        del fitted
        self.assertEqual(exact.used_bytes, 0)

    def test_predict_reserves_output_before_window_copy_in_each_space(self):
        x = np.ones((131072, 1, 1))
        owner = its.CancelToken()
        model = its.Ridge.fit(
            x[:3], x[:3], columns=["x"], target_columns=["x"], pred_len=1,
            mean=[0.0], scale=[1.0], fit_range=(0, 3), token=owner,
        )
        resident = owner.used_bytes
        for standardized in (False, True):
            for original_units in (False, True):
                opts = dict(
                    columns=["x"], standardized=standardized, original_units=original_units
                )
                with self.subTest(**opts):
                    short = its.CancelToken(memory_bytes=(1 << 20) + 65536)
                    with self.assertRaises(its.ResourceError):
                        model.predict(x, **opts, token=short)
                    self.assertEqual(short.used_bytes, 0)
                    self.assertFalse(any(key.startswith("numpy_") for key in short.copies))
                    request = its.CancelToken(memory_bytes=resident + 2 * x.nbytes + 64)
                    result = model.predict(x, **opts, token=request)
                    np.testing.assert_array_equal(result, x, strict=True)
                    self.assertEqual(request.copies["numpy_writable"]["bytes"], x.nbytes)
                    self.assertEqual(request.used_bytes, result.nbytes)
                    del result
                    self.assertEqual(request.used_bytes, 0)
                    self.assertEqual(owner.used_bytes, resident)

        tiny = its.CancelToken(memory_bytes=1)
        with self.assertRaises(its.ShapeError):
            model.predict(x[:, :0], columns=["x"], token=tiny)
        with self.assertRaises(its.ModelError):
            model.predict(x, columns=["wrong"], token=tiny)
        self.assertEqual(tiny.used_bytes, 0)
        self.assertFalse(tiny.copies)

    @unittest.skipUnless(sys.implementation.name == "cpython", "检查 CPython 的 UTF-8 缓存")
    def test_rejected_solver_and_package_id_do_not_cache_utf8(self):
        x = np.ones((1, 1, 1))
        opts = dict(
            columns=["x"], target_columns=["x"], pred_len=1,
            mean=[0.0], scale=[1.0], fit_range=(0, 1),
        )
        model = its.Ridge.fit(x, x, **opts)
        text = "温" * (1 << 20)
        before = sys.getsizeof(text)
        token = its.CancelToken(memory_bytes=8192)
        with self.assertRaises(its.ConfigurationError) as caught:
            its.Ridge.fit(x, x, **opts, solver=text, token=token)
        self.assertEqual(caught.exception.field, "solver")
        self.assertEqual(sys.getsizeof(text), before)
        with tempfile.TemporaryDirectory() as root, self.assertRaises(its.ResourceError):
            model.save(Path(root) / "model", package_id=text, token=token)
        self.assertEqual(sys.getsizeof(text), before)
        self.assertEqual(token.used_bytes, 0)
        self.assertFalse(token.copies)

    def test_config_quota_and_dimensions_precede_value_extraction(self):
        x = np.ones((1, 1, 1))
        settings = dict(
            columns=["x"],
            target_columns=["x"],
            pred_len=1,
            mean=[0.0],
            scale=[1.0],
            fit_range=(0, 1),
        )
        # 长度已不匹配时不应触碰元素；长度正确时也须先取得快照许可。
        long = [object()] * 100_000
        for change, code in (
            ({"columns": long}, "invalid_shape"),
            ({"target_columns": long}, "invalid_shape"),
            ({"mean": long}, "invalid_ridge"),
            ({"scale": long}, "invalid_ridge"),
            ({"mean": [object()]}, "resource_exhausted"),
            ({"scale": [object()]}, "resource_exhausted"),
        ):
            token = its.CancelToken(memory_bytes=7)
            with self.subTest(field=next(iter(change)), code=code):
                with self.assertRaises(its.IndustryTSError) as exc:
                    its.Ridge.fit(x, x, **(settings | change), token=token)
                self.assertEqual(exc.exception.code, code)
                self.assertEqual(token.used_bytes, 0)
                self.assertFalse(token.copies)
        for change, code in (
            ({"mean": [object()]}, "invalid_config"),
            ({"scale": {0: 1.0}}, "invalid_config"),
            ({"columns": "wrong"}, "invalid_config"),
            ({"target_columns": [None]}, "invalid_config"),
            ({"scale": [float("inf")]}, "invalid_ridge"),
            ({"mean": [float("nan")]}, "invalid_ridge"),
            ({"scale": [0.0]}, "invalid_ridge"),
        ):
            token = its.CancelToken()
            with self.subTest(change=change):
                with self.assertRaises(its.IndustryTSError) as exc:
                    its.Ridge.fit(x, x, **(settings | change), token=token)
                self.assertEqual(exc.exception.code, code)
                self.assertEqual(token.used_bytes, 0)

    def test_plan_preflight_precedes_matrix_quota_and_package_access(self):
        x = np.ones((1024, 1, 2))
        spec = dict(columns=["a", "b"], target_columns=["b", "a"], pred_len=1)
        transform = dict(mean=[0.0, 0.0], scale=[1.0, 1.0], fit_range=(0, 1024))
        invalid = (
            ("alpha", -1.0),
            ("columns", ["a", "a"]),
            ("target_columns", ["b", " "]),
            ("target_columns", ["a", "absent"]),
        )
        for field, value in (
            *invalid,
            ("scale", [1.0, 0.0]),
            ("mean", [float("inf"), 0.0]),
            ("fit_range", (2, 2)),
        ):
            # 小预算仅够配置；放宽后也不能为已知无效的配置复制矩阵。
            for limit in (1024, 4 * x.nbytes):
                token = its.CancelToken(memory_bytes=limit)
                args = spec | transform | {field: value}
                with self.subTest(field=field, value=value, limit=limit):
                    with self.assertRaises(its.IndustryTSError) as caught:
                        its.Ridge.fit(x, x, **args, token=token)
                    self.assertEqual(caught.exception.code, "invalid_ridge")
                    self.assertEqual(caught.exception.field, field)
                    self.assertEqual(
                        set(token.copies), {"config_names", "ridge_transform"}
                    )
                    self.assertEqual(token.used_bytes, 0)

        with tempfile.TemporaryDirectory() as root:
            missing = Path(root) / "missing"
            for field, value in (*invalid, ("seq_len", 0), ("pred_len", 0)):
                token = its.CancelToken()
                args = spec | {"seq_len": 1, field: value}
                with self.subTest(load=field, value=value):
                    with self.assertRaises(its.ModelError) as caught:
                        its.Ridge.load(missing, **args, token=token)
                    self.assertEqual(caught.exception.code, "invalid_ridge")
                    axis = {"seq_len": "columns", "pred_len": "target_columns"}
                    self.assertEqual(caught.exception.field, axis.get(field, field))
                    self.assertEqual(token.used_bytes, 0)

    def test_config_integer_precision_before_matrix_or_package(self):
        class Rounded(int):
            def __index__(self):
                return int(float(self))

        class Small(int):
            def __float__(self):
                return 1.0

        class Disguised(np.uint64):
            def __float__(self):
                return 1.0

            def __index__(self):
                return 1

            def item(self):
                return 1

        x = np.ones((1, 1, 1))
        spec = dict(columns=["a"], target_columns=["a"], pred_len=1)
        params = dict(mean=[0], scale=[1], fit_range=(0, 1), standardized=True)
        for value in (
            2**53 + 1, 2**100 + 1, np.int64(2**53 + 1), 2**1024,
            Rounded(2**53 + 1), Small(2**53 + 1), Disguised(2**63 + 1),
        ):
            for field in ("mean", "scale", "alpha"):
                token = its.CancelToken()
                args = params | {field: value if field == "alpha" else [value]}
                with self.subTest(field=field, value=value):
                    with self.assertRaises(its.ConfigurationError) as caught:
                        its.Ridge.fit(x, x, **spec, **args, token=token)
                    self.assertEqual(caught.exception.field, field)
                    self.assertFalse(any(key.startswith("numpy_") for key in token.copies))
                    self.assertEqual(token.used_bytes, 0)
        with tempfile.TemporaryDirectory() as path, self.assertRaises(its.ConfigurationError) as caught:
            its.Ridge.load(path, seq_len=1, alpha=2**53 + 1, **spec)
        self.assertEqual(caught.exception.field, "alpha")
        model = its.Ridge.fit(x, x, **spec, **(params | {"mean": [2**100], "scale": [2**53 + 2]}))
        np.testing.assert_array_equal(model.intercept, [1.0])

    def test_plan_preflight_rechecks_arrays_after_config_conversion(self):
        class Mean:
            def __init__(self, array):
                self.array = array

            def __float__(self):
                # Python 数值转换允许重入；同样多的元素不代表通道仍然相同。
                self.array.resize((2, 1, 2))
                return 0.0

        for field in ("windows", "targets"):
            x = np.ones((2, 2, 1))
            y = np.ones((2, 2, 1))
            token = its.CancelToken()
            with self.subTest(field=field):
                with self.assertRaises(its.ShapeError) as caught:
                    its.Ridge.fit(
                        x,
                        y,
                        columns=["x"],
                        target_columns=["x"],
                        pred_len=1,
                        mean=[Mean(x if field == "windows" else y)],
                        scale=[1.0],
                        fit_range=(0, 2),
                        token=token,
                    )
                self.assertEqual(caught.exception.field, field)
                self.assertFalse(any(key.startswith("numpy_") for key in token.copies))
                self.assertEqual(token.used_bytes, 0)

    def test_invalid_scale_charges_only_converted_standardization_entries(self):
        token = its.CancelToken()
        x = np.ones((1, 1, 2))
        with self.assertRaises(its.ConfigurationError):
            its.Ridge.fit(
                x, x[:, :, :1], columns=["a", "b"], target_columns=["z"], pred_len=1,
                mean=[1., 2.], scale=[1., None], fit_range=(0, 1), token=token,
            )
        self.assertEqual(token.copies["ridge_transform"]["bytes"], 3 * 8)
        self.assertFalse(any(key.startswith("numpy_") for key in token.copies))
        self.assertEqual(token.used_bytes, 0)

    def test_config_quota_follows_owned_names_and_transform(self):
        # 预算容纳各一份输入列名和目标列名，但不能再为它们重复收费。
        name = "温" * 16384
        columns = (name,)
        x = np.ones((1, 1, 1))
        token = its.CancelToken(memory_bytes=2 * len(name.encode()) + 8192)
        model = its.Ridge.fit(
            x,
            x,
            columns=columns,
            target_columns=columns,
            pred_len=1,
            mean=(0.0,),
            scale=np.ones(1),
            fit_range=(0, 1),
            token=token,
        )
        self.assertGreaterEqual(token.used_bytes, 2 * len(name.encode()) + 16)
        self.assertEqual(token.copies["config_names"]["count"], 2)
        self.assertEqual(token.copies["ridge_transform"]["bytes"], 16)
        np.testing.assert_array_equal(model.predict(x, columns=columns), x, strict=True)
        del model
        self.assertEqual(token.used_bytes, 0)

        budget = its.CancelToken(memory_bytes=64 << 10)
        with self.assertRaises(its.ResourceError):
            its.Ridge.load(
                _REFERENCES / "ridge-v1",
                columns=columns,
                target_columns=columns,
                seq_len=1,
                pred_len=1,
                token=budget,
            )
        self.assertEqual(budget.used_bytes, 0)

    def test_borrowed_model_prediction_and_matrices_after_fit_and_load(self):
        # 单样本只有截距。系数占 32 KiB，远大于窗口和预测临时空间。
        x = np.ones((1, 64, 1))
        spec = dict(columns=["x"], target_columns=["x"], pred_len=64)
        owner = its.CancelToken()
        fitted = its.Ridge.fit(
            x, x, **spec, mean=[0.0], scale=[1.0], fit_range=(0, 1), token=owner
        )
        reader = its.CancelToken()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "model"
            fitted.save(path, package_id="fit")
            loaded = its.Ridge.load(path, seq_len=64, **spec, token=reader)

        for model, token in ((fitted, owner), (loaded, reader)):
            resident = token.used_bytes
            # 保留同一令牌上的另一份快照；借用者只为模型本身付费。
            coefficients = model.coefficients
            for call, kwargs, expected in (
                (model.predict, dict(columns=["x"], original_units=False), x),
                (model.design, dict(columns=["x"]), x.reshape(1, -1)),
                (model.labels, dict(target_columns=["x"]), x.reshape(1, -1)),
            ):
                with self.subTest(loaded=model is loaded, method=call.__name__):
                    tiny = its.CancelToken(memory_bytes=4096)
                    with self.assertRaises(its.ResourceError):
                        call(x, standardized=True, token=tiny, **kwargs)
                    self.assertEqual(tiny.used_bytes, 0)
                    self.assertFalse(tiny.copies)
                    request = its.CancelToken(memory_bytes=resident + 4096)
                    result = call(x, standardized=True, token=request, **kwargs)
                    np.testing.assert_array_equal(result, expected, strict=True)
                    self.assertGreaterEqual(request.peak_bytes, resident + x.nbytes)
                    self.assertEqual(request.used_bytes, result.nbytes)
                    del result
                    self.assertEqual(request.used_bytes, 0)
                    self.assertEqual(token.used_bytes, resident + coefficients.nbytes)
            del coefficients
            self.assertEqual(token.used_bytes, resident)

    def test_borrowed_model_save_charges_model_once_and_owns_package_id(self):
        owner = its.CancelToken()
        model = its.Ridge.load(
            _REFERENCES / "ridge-v1",
            columns=_COLUMNS,
            token=owner,
            **_structure(_case()["inputs"]),
        )
        resident = owner.used_bytes
        # 让保存成为峰值，按同一模型实测的编码工作区设置独立请求上限。
        package_id = "温度\x01" * 4096
        with tempfile.TemporaryDirectory() as root:
            original = Path(root) / "original"
            model.save(original, package_id=package_id, token=owner)
            self.assertEqual(owner.used_bytes, resident)
            target = Path(root) / "copy"
            with self.subTest(budget="workspace"):
                small = its.CancelToken(memory_bytes=owner.peak_bytes - resident)
                with self.assertRaises(its.ResourceError):
                    model.save(target, package_id=package_id, token=small)
                self.assertEqual(small.used_bytes, 0)
                self.assertEqual(list(Path(root).iterdir()), [original])
            with self.subTest(budget="model_and_workspace"):
                request = its.CancelToken(memory_bytes=owner.peak_bytes)
                saved = Path(root) / "saved"
                model.save(saved, package_id=package_id, token=request)
                self.assertEqual(request.peak_bytes, owner.peak_bytes)
                self.assertEqual(request.used_bytes, 0)
                self.assertEqual(owner.used_bytes, resident)
                cost = request.copies["ridge_package_id"]
                self.assertEqual(cost["bytes"], len(package_id.encode()))
                self.assertEqual(cost["count"], 1)
                manifest = json.loads(
                    (saved / "manifest.json").read_text(encoding="utf-8")
                )
                self.assertEqual(manifest["package_id"], package_id)

    def test_config_cancelled_before_invalid_arguments(self):
        stop = its.CancelToken()
        stop.cancel()
        spec = dict(columns=["x"], target_columns=["x"], pred_len=1)
        x = np.ones((1, 1, 1))
        with self.assertRaises(its.CancelledError):
            its.Ridge.fit(
                x, x, **spec, mean=[None], scale=[1.0], fit_range=(0, 1), token=stop
            )
        package = _REFERENCES / "ridge-v1"
        with self.assertRaises(its.CancelledError):
            its.Ridge.load(package, seq_len=-1, **spec, token=stop)
        model = its.Ridge.load(package, columns=_COLUMNS, **_structure(_case()["inputs"]))
        with self.assertRaises(its.CancelledError):
            model.predict(x, columns=["wrong"], token=stop)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "unpublished"
            with self.assertRaises(its.CancelledError):
                model.save(path, package_id=None, token=stop)
            tiny = its.CancelToken(memory_bytes=64 << 10)
            with self.assertRaises(its.ResourceError):
                model.save(path, package_id="\x01" * 65536, token=tiny)
            self.assertEqual(tiny.used_bytes, 0)
            self.assertFalse(tiny.copies)
            self.assertFalse(path.exists())
        self.assertEqual(stop.peak_bytes, 0)
        self.assertFalse(stop.copies)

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
                    train = np.asarray(inputs["windows"], dtype=np.float64)
                    targets = np.asarray(inputs["targets"], dtype=np.float64)
                    outputs = case["outputs"]
                    np.testing.assert_array_equal(
                        model.design(train, columns=_COLUMNS, standardized=True),
                        np.asarray(outputs["design"]),
                        strict=True,
                    )
                    np.testing.assert_array_equal(
                        model.labels(targets, target_columns=_COLUMNS, standardized=True),
                        np.asarray(outputs["labels"]),
                        strict=True,
                    )
                    standardized = model.predict(
                        train, columns=_COLUMNS, standardized=True, original_units=False
                    )
                    expected = np.asarray(outputs["prediction"]).reshape(len(train), 2, 2)
                    for actual, reference in (
                        (standardized, expected),
                        (model.coefficients, outputs["coefficients"]),
                        (model.intercept, outputs["intercept"]),
                    ):
                        self.assertEqual(actual.dtype, np.float64)
                        self.assertEqual(actual.shape, np.shape(reference))
                        np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=1e-8)
                    # 冻结样本第二列为 2*z；反变换的两列均值不同、缩放相同。
                    means = [inputs["mean"], 2 * inputs["mean"]]
                    original = model.predict(train, columns=_COLUMNS, standardized=True)
                    self.assertEqual(original.dtype, np.float64)
                    np.testing.assert_allclose(
                        original, expected * inputs["scale"] + means, atol=1e-8, rtol=1e-9
                    )
                    with self.assertRaises(its.ModelError) as exc:
                        model.predict(train, columns=_COLUMNS[::-1], standardized=True)
                    self.assertEqual(exc.exception.field, "columns")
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
            response = _run([_sdk(), "--predict", path], inference)
            prediction = np.asarray(json.loads(response))
        self.assertEqual(prediction.dtype, np.float64)
        self.assertEqual(prediction.shape, (len(inputs["windows"]), 4))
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
        self.assertEqual(token.copies["numpy_strided"]["bytes"], windows.nbytes)
        self.assertEqual(token.copies["config_names"]["count"], 2)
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
