"""从已安装的 wheel 验证 DLinear 轴、训练和跨进程推理包。"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import industrytslib_rs as its
import numpy as np

ID = "time_series:forecasting:DLinear"


def _python_process(mode, directory):
    """与 Rust 示例使用相同的独立加载请求，预测进程只收到结构和特征。"""
    request = json.load(sys.stdin)
    if mode == "--predict":
        config = request["config"]
        x = np.asarray(request["x"], np.float32)
        model = its.DLinear.load_inference(directory, **config)
    else:
        inputs = request["inputs"]
        config = {
            key: inputs["config"][key] for key in ("seq_len", "pred_len", "moving_avg")
        }
        config.update(channels=inputs["channels"], individual=inputs["individual"])
        weights = {k: np.asarray(v, np.float32) for k, v in inputs["weights"].items()}
        model = its.DLinear(**config, weights=weights)
        x = np.asarray(inputs["x"], np.float32)
        model.step(
            x,
            np.asarray(inputs["target"], np.float32),
            channels=config["channels"],
            valid=np.asarray(inputs["valid"], np.bool_),
            target_valid=np.asarray(inputs["target_valid"], np.bool_),
            lr=inputs["optimizer"]["lr"],
        )
        model.save_inference(directory)
    prediction = model.predict(x, channels=config["channels"])
    if prediction.dtype != np.float32 or prediction.flags.writeable:
        raise AssertionError("重载预测必须为只读 float32")
    json.dump(prediction.tolist(), sys.stdout, allow_nan=False)


def _run(command, mode, directory, request):
    result = subprocess.run(
        [*command, mode, directory],
        input=json.dumps(request),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    return json.loads(result.stdout)


class DLinearTest(unittest.TestCase):
    def setUp(self):
        self.channels = ["temperature", "flow"]
        self.config = {
            "seq_len": 3,
            "pred_len": 1,
            "moving_avg": 3,
            "individual": False,
            "channels": self.channels,
        }
        # 两路都只取末步，残差与趋势之和应逐通道还原末步观测。
        self.weights = {
            "Linear_Seasonal.weight": np.array([[0, 0, 1]], np.float32),
            "Linear_Seasonal.bias": np.zeros(1, np.float32),
            "Linear_Trend.weight": np.array([[0, 0, 1]], np.float32),
            "Linear_Trend.bias": np.zeros(1, np.float32),
        }
        self.x = np.array(
            [[[1, 10], [2, 20], [3, 30]], [[4, 40], [5, 50], [6, 60]]], np.float32
        )

    def test_window_axes_and_channel_order(self):
        model = its.DLinear(**self.config, weights=self.weights)
        x = self.x[:, ::-1, :]
        x.flags.writeable = False
        y = model.predict(x, channels=self.channels)
        self.assertEqual(y.shape, (2, 1, 2))
        self.assertEqual(y.dtype, np.float32)
        np.testing.assert_array_equal(y, [[[1, 10]], [[4, 40]]])
        with self.assertRaises(ValueError):
            y.setflags(write=True)
        with self.assertRaises(its.ShapeError):
            model.predict(x.swapaxes(1, 2), channels=self.channels)
        with self.assertRaises(its.ShapeError):
            model.predict(x, channels=self.channels[::-1])

    def test_prediction_charges_one_history_and_one_model(self):
        config = dict(
            channels=["x"], seq_len=1024, pred_len=1, moving_avg=1, individual=False
        )
        weights = {
            name: np.zeros((1, 1024), np.float32) if name.endswith(".weight") else value
            for name, value in self.weights.items()
        }
        weights["Linear_Trend.weight"][0, -1] = 1
        token = its.CancelToken(memory_bytes=26 << 20)
        model = its.DLinear(**config, weights=weights, token=token)
        resident = token.used_bytes
        x = np.ones((1024, 1024, 1), np.float32)
        # 一份 4 MiB 历史和五份同形工作区，重复预留历史会超过 26 MiB。
        y = model.predict(x, channels=("x",))
        np.testing.assert_array_equal(y, np.ones((1024, 1, 1), np.float32))
        self.assertEqual(token.used_bytes, resident + y.nbytes)
        self.assertGreaterEqual(token.peak_bytes, resident + 6 * x.nbytes)
        small = its.CancelToken(memory_bytes=23 << 20)
        with self.assertRaises(its.ResourceError):
            model.predict(x, channels=["x"], token=small)
        self.assertEqual(small.used_bytes, 0)
        self.assertFalse(small.copies)
        del model
        self.assertEqual(token.used_bytes, y.nbytes)
        del y
        self.assertEqual(token.used_bytes, 0)

    def test_training_reuses_input_permits(self):
        config = dict(
            channels=["x"], seq_len=1024, pred_len=1, moving_avg=1, individual=False
        )
        weights = {
            name: np.zeros((1, 1024), np.float32) if name.endswith(".weight") else value
            for name, value in self.weights.items()
        }
        x = np.ones((256, 1024, 1), np.float32)
        target = np.ones((256, 1, 1), np.float32)
        token = its.CancelToken(memory_bytes=15 * (1 << 20) + (1 << 19))
        model = its.DLinear(**config, weights=weights, token=token)
        resident = token.used_bytes
        small = its.CancelToken(memory_bytes=14 << 20)
        with self.assertRaises(its.ResourceError):
            model.step(x, target, channels=["x"], token=small, lr=0.125,
                       valid=np.ones_like(x, dtype=bool), target_valid=np.ones_like(target, dtype=bool))
        self.assertFalse(small.copies)
        self.assertEqual(small.used_bytes, 0)
        trace = model.step(x, target, channels=["x"], lr=0.125)
        self.assertEqual(trace["loss"], 1.0)
        np.testing.assert_array_equal(trace["prediction"], np.zeros_like(target))
        np.testing.assert_array_equal(trace["gradients"]["Linear_Trend.bias"], [-2])
        del trace
        self.assertEqual(token.used_bytes, resident)

    def test_step_separates_resident_and_request_lifetimes(self):
        owner = its.CancelToken()
        channels = ["流量" * 4096, "温度"]
        model = its.DLinear(
            **(self.config | {"channels": channels}), weights=self.weights, token=owner
        )
        resident = owner.used_bytes
        target = np.zeros((2, 1, 2), np.float32)
        small = its.CancelToken(memory_bytes=8192)
        with self.assertRaises(its.ResourceError):
            model.step(self.x, target, channels=channels, lr=0.125, token=small)
        self.assertEqual(small.used_bytes, 0)
        self.assertEqual(owner.used_bytes, resident)
        unchanged = model.parameters()
        for name, value in self.weights.items():
            np.testing.assert_array_equal(unchanged[name], value)
        del unchanged
        request = its.CancelToken()
        trace = model.step(self.x, target, channels=channels, lr=0.125, token=request)
        np.testing.assert_array_equal(trace["prediction"], self.x[:, -1:, :])
        self.assertEqual(owner.used_bytes, resident)
        self.assertGreaterEqual(
            request.peak_bytes, resident + self.x.nbytes + target.nbytes
        )
        view = trace["prediction"][:, :, 1]
        del trace
        self.assertEqual(request.used_bytes, target.nbytes)
        del model
        self.assertEqual(owner.used_bytes, 0)
        np.testing.assert_array_equal(view, [[30], [60]])
        del view
        self.assertEqual(request.used_bytes, 0)

    def test_loaded_model_charged_to_each_request(self):
        channels = ["流量" * 4096, "温度"]
        config = self.config | {"channels": channels}
        owner = its.CancelToken()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "forecast"
            its.DLinear(**config, weights=self.weights).save_inference(directory)
            model = its.DLinear.load_inference(directory, **config, token=owner)
        resident = owner.used_bytes
        self.assertGreaterEqual(resident, len(channels[0].encode()))
        small = its.CancelToken(memory_bytes=8192)
        with self.assertRaises(its.ResourceError):
            model.predict(self.x, channels=channels, token=small)
        self.assertEqual(small.used_bytes, 0)
        request = its.CancelToken()
        result = model.predict(self.x, channels=channels, token=request)
        self.assertGreaterEqual(request.peak_bytes, resident + self.x.nbytes)
        self.assertEqual(request.used_bytes, result.nbytes)
        self.assertEqual(owner.used_bytes, resident)
        del model
        self.assertEqual(owner.used_bytes, 0)
        np.testing.assert_array_equal(result, self.x[:, -1:, :])
        del result
        self.assertEqual(request.used_bytes, 0)

    def test_saving_with_a_separate_token_includes_resident_parameters(self):
        width = 16384
        weights = {
            name: np.ones((1, width), np.float32) if name.endswith(".weight") else value
            for name, value in self.weights.items()
        }
        owner = its.CancelToken()
        model = its.DLinear(
            **(self.config | {"seq_len": width, "channels": ["x"]}),
            weights=weights,
            token=owner,
        )
        resident = owner.used_bytes
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model"
            narrow = its.CancelToken(memory_bytes=256 << 10)
            with self.assertRaises(its.ResourceError):
                model.save_inference(path, token=narrow)
            self.assertEqual(list(path.parent.iterdir()), [])
            self.assertEqual(narrow.used_bytes, 0)
            request = its.CancelToken()
            model.save_inference(path, token=request)
            self.assertGreaterEqual(request.peak_bytes, resident + 2 * width * 4)
            self.assertEqual(request.used_bytes, 0)
            self.assertEqual(owner.used_bytes, resident)
            model.save_inference(Path(folder) / "owned")
            self.assertEqual(owner.used_bytes, resident)

    def test_names_admitted_before_copy(self):
        token = its.CancelToken(memory_bytes=2048)
        with self.assertRaises(its.IndustryTSError) as exc:
            its.DLinear(**self.config, weights=self.weights, token=token, copy=False)
        self.assertEqual(exc.exception.code, "copy_required")
        self.assertEqual(token.copies, {})
        with self.assertRaises(its.ResourceError):
            its.DLinear(
                **(self.config | {"channels": ["流" * 4096]}),
                weights=self.weights,
                token=token,
            )
        self.assertEqual(token.used_bytes, 0)
        self.assertEqual(token.copies, {})
        bad = {"x" * 4096: self.weights["Linear_Trend.bias"], **self.weights}
        del bad["Linear_Trend.bias"]
        with self.assertRaises(its.ResourceError):
            its.DLinear(**self.config, weights=bad, token=token)
        self.assertEqual(token.used_bytes, 0)
        self.assertNotIn("numpy_writable", token.copies)
        self.assertIn("config_names", token.copies)

    def test_parameter_lookup_cannot_extend_the_admitted_table(self):
        class Key(str):
            __hash__ = str.__hash__

            def __eq__(self, other):
                weights["k" * 65536] = weights["Linear_Trend.bias"]
                return super().__eq__(other)

        weights = self.weights.copy()
        name = "Linear_Seasonal.weight"
        weights[Key(name)] = weights.pop(name)
        token = its.CancelToken(memory_bytes=8192)
        with self.assertRaises(its.ModelError) as caught:
            its.DLinear(**self.config, weights=weights, token=token)
        self.assertEqual(caught.exception.field, "weights")
        self.assertEqual(len(weights), 4)
        self.assertNotIn("parameter_names", token.copies)
        self.assertNotIn("numpy_writable", token.copies)
        self.assertEqual(token.used_bytes, 0)

    def test_preflight_before_weight_snapshot_or_package_read(self):
        width = 16384
        config = self.config | {"seq_len": width}
        # 先放能装下的偏置，若逐项检查并复制，读到矩阵时已产生一次无效快照。
        weights = {
            "Linear_Trend.bias": np.zeros(1, np.float32),
            "Linear_Trend.weight": np.zeros((1, width), np.float32),
            "Linear_Seasonal.weight": np.zeros((1, width), np.float32),
            "Linear_Seasonal.bias": np.zeros(1, np.float32),
        }
        bad_key = weights.copy()
        bad_key["Linear_Seasonal.other"] = bad_key.pop("Linear_Seasonal.bias")
        bad_shape = weights | {"Linear_Seasonal.bias": np.zeros((1, 1), np.float32)}
        for case, channels, parameters in (
            ("duplicate", ["x", "x"], weights),
            ("blank", ["x", "\u3000"], weights),
            ("key", self.channels, bad_key),
            ("shape", self.channels, bad_shape),
        ):
            with self.subTest(case=case):
                token = its.CancelToken(memory_bytes=8192)
                with self.assertRaises(its.ModelError) as caught:
                    its.DLinear(
                        **(config | {"channels": channels}),
                        weights=parameters,
                        token=token,
                    )
                self.assertEqual(
                    (caught.exception.code, caught.exception.field),
                    ("invalid_model", "weights"),
                )
                self.assertEqual(set(token.copies), {"config_names"})
                self.assertEqual(token.used_bytes, 0)

        # 非目录路径不能掩盖预期结构本身的通道错误。
        for channels in (["x", "x"], ["x", " \t"]):
            with self.subTest(load=channels):
                token = its.CancelToken(memory_bytes=8192)
                with self.assertRaises(its.ModelError) as caught:
                    its.DLinear.load_inference(
                        Path(__file__), **(config | {"channels": channels}), token=token
                    )
                self.assertEqual(
                    (caught.exception.code, caught.exception.field),
                    ("invalid_package", "columns"),
                )
                self.assertEqual(token.used_bytes, 0)

    def test_import_reserves_both_projections_and_scratch_before_copy(self):
        config = self.config | {"channels": ["x"], "seq_len": 16384}
        weights = {
            name: np.zeros((1, 16384), np.float32) if name.endswith(".weight") else value
            for name, value in self.weights.items()
        }
        # 两个投影各 64 KiB。导入时还要替换一个矩阵，但不需要第二份完整模型。
        small = its.CancelToken(memory_bytes=160 << 10)
        with self.assertRaises(its.ResourceError):
            its.DLinear(**config, weights=weights, token=small)
        self.assertEqual(set(small.copies), {"config_names"})
        self.assertEqual(small.used_bytes, 0)
        enough = its.CancelToken(memory_bytes=201 << 10)
        model = its.DLinear(**config, weights=weights, token=enough)
        self.assertGreaterEqual(enough.peak_bytes - enough.used_bytes, 64 << 10)
        self.assertEqual(enough.copies["numpy_writable"]["bytes"], sum(v.nbytes for v in weights.values()))
        del model
        self.assertEqual(enough.used_bytes, 0)

    def test_preflight_channel_workspace_is_temporary(self):
        channels = [f"x{i}" for i in range(1024)]
        config = self.config | {"channels": channels, "seq_len": 2048}
        weights = {
            name: np.zeros((1, 2048), np.float32) if name.endswith(".weight") else value
            for name, value in reversed(self.weights.items())
        }
        # 只够名称快照，不够建立去重索引，不能先复制参数。
        small = its.CancelToken(memory_bytes=30 << 10)
        with self.assertRaises(its.ResourceError):
            its.DLinear(**config, weights=weights, token=small)
        self.assertEqual(set(small.copies), {"config_names"})
        self.assertEqual(small.used_bytes, 0)

        # 名称去重与投影导入分别放得下，同时预留则超额。
        token = its.CancelToken(memory_bytes=72 << 10)
        model = its.DLinear(**config, weights=weights, token=token)
        self.assertEqual(token.copies["config_names"]["count"], 1)
        del model
        self.assertEqual(token.used_bytes, 0)

    def test_tensor_export_copies_logical_axes_once(self):
        weights = {
            name: np.array([[1, 0, 0], [0, 0, 1]], np.float32)
            if name.endswith(".weight")
            else np.zeros(2, np.float32)
            for name in self.weights
        }
        config = self.config | {"pred_len": 2, "moving_avg": 1}
        model = its.DLinear(**config, weights=weights)
        request = its.CancelToken()
        target = self.x[:, ::2, :]
        trace = model.step(
            self.x, target, channels=self.channels, lr=0.125, token=request
        )
        np.testing.assert_array_equal(trace["trend_projection"], target)
        np.testing.assert_array_equal(trace["prediction"], target)
        arrays = [value for value in trace.values() if isinstance(value, np.ndarray)]
        arrays.extend(trace["gradients"].values())
        cost = request.copies["tensor_to_numpy"]
        self.assertEqual(cost["count"], len(arrays))
        self.assertEqual(cost["bytes"], sum(value.nbytes for value in arrays))
        self.assertEqual(request.used_bytes, cost["bytes"])

    def test_parameter_export_needs_only_one_copy(self):
        config = self.config | {"seq_len": 256, "pred_len": 128}
        weights = {
            name: np.arange(128 * 256, dtype=np.float32).reshape(128, 256)
            if name.endswith(".weight")
            else np.zeros(128, np.float32)
            for name in self.weights
        }
        owner = its.CancelToken(memory_bytes=560 << 10)
        model = its.DLinear(**config, weights=weights, token=owner)
        request = its.CancelToken(memory_bytes=560 << 10)
        for token in (owner, request):
            arrays = model.parameters(token=token)
            for name, value in weights.items():
                np.testing.assert_array_equal(arrays[name], value)
            self.assertEqual(
                token.copies["tensor_to_numpy"]["bytes"],
                sum(v.nbytes for v in weights.values()),
            )
            del arrays
        self.assertEqual(request.used_bytes, 0)
        small = its.CancelToken(memory_bytes=400 << 10)
        with self.assertRaises(its.ResourceError):
            model.parameters(token=small)
        self.assertEqual(small.used_bytes, 0)

    def test_candidate_stays_charged_until_gradient_export(self):
        config = self.config | {"seq_len": 256, "pred_len": 128, "moving_avg": 1}
        weights = {
            name: np.zeros((128, 256) if name.endswith(".weight") else 128, np.float32)
            for name in self.weights
        }
        owner = its.CancelToken()
        model = its.DLinear(**config, weights=weights, token=owner)
        resident = owner.used_bytes
        request = its.CancelToken(memory_bytes=1100 << 10)
        x = np.ones((1, 256, 2), np.float32)
        y = np.ones((1, 128, 2), np.float32)
        trace = model.step(x, y, channels=self.channels, lr=0.125, token=request)
        self.assertEqual(trace["loss"], 1.0)
        # 导出最后一个梯度时，旧权重、候选权重、原生梯度、只读梯度副本同时存活。
        self.assertGreaterEqual(
            request.peak_bytes, 4 * sum(value.nbytes for value in weights.values())
        )
        self.assertEqual(owner.used_bytes, resident)
        del trace
        self.assertEqual(request.used_bytes, 0)
        np.testing.assert_array_equal(
            model.parameters()["Linear_Trend.bias"], np.full(128, 1 / 512, np.float32)
        )

    def test_one_step_and_snapshot_lifetime(self):
        token = its.CancelToken()
        config = {**self.config, "channels": ["flow"]}
        model = its.DLinear(**config, weights=self.weights, token=token)
        x = np.ones((1, 3, 1), np.float32)
        target = np.zeros((1, 1, 1), np.float32)
        # 常数历史只有趋势；误差为 1，两路偏置梯度均为 2，趋势的三列梯度均为 2。
        trace = model.step(x, target, channels=["flow"], lr=0.125)
        self.assertEqual(trace["loss"], 1.0)
        np.testing.assert_array_equal(trace["prediction"], [[[1]]])
        np.testing.assert_array_equal(trace["input_gradient"], [[[0], [0], [2]]])
        np.testing.assert_array_equal(
            trace["gradients"]["Linear_Seasonal.weight"], [[0, 0, 0]]
        )
        np.testing.assert_array_equal(
            trace["gradients"]["Linear_Trend.weight"], [[2, 2, 2]]
        )
        for name in ("Linear_Seasonal.bias", "Linear_Trend.bias"):
            np.testing.assert_array_equal(trace["gradients"][name], [2])
        updated = model.parameters()["Linear_Trend.weight"]
        np.testing.assert_array_equal(model.predict(x, channels=["flow"]), [[[-0.25]]])
        gradient = trace["input_gradient"][:, -1:, :]
        del model, trace
        np.testing.assert_array_equal(updated, [[-0.25, -0.25, 0.75]])
        np.testing.assert_array_equal(gradient, [[[2]]])
        self.assertFalse(gradient.flags.writeable)
        self.assertFalse(updated.flags.writeable)
        self.assertEqual(token.used_bytes, updated.nbytes + x.nbytes)
        del updated, gradient
        self.assertEqual(token.used_bytes, 0)

    def test_step_preflight_checks_optimizer_and_both_windows_before_copy(self):
        class Small(int):
            def __float__(self):
                return 1.0

        class SmallScalar(np.int64):
            def __float__(self):
                return 1.0

            def __index__(self):
                return 1

        model = its.DLinear(**self.config, weights=self.weights)
        x = np.ones((1024, 3, 2), np.float32)
        y = x[:, :1]
        args = dict(x=x, target=y, channels=self.channels, lr=0.125)
        for change, code, field in (
            *[({"lr": rate}, "invalid_training", "optimizer")
              for rate in (
                  0, -1, float("inf"), float("nan"), 2**24 + 1,
                  Small(2**24 + 1), np.int64(2**24 + 1), SmallScalar(2**24 + 1),
              )],
            ({"target": y[:1]}, "invalid_shape", "target"),
            ({"target": y.astype(np.float64)}, "invalid_shape", "target"),
            ({"target_valid": np.ones_like(x, dtype=bool)}, "invalid_shape", "target"),
            ({"target_valid": np.ones_like(y)}, "invalid_shape", "target"),
            ({"valid": np.ones_like(y, dtype=bool)}, "invalid_shape", "x"),
        ):
            for limit in (8192, 1 << 22):
                token = its.CancelToken(memory_bytes=limit)
                with self.subTest(field=field, code=code, limit=limit):
                    with self.assertRaises(its.IndustryTSError) as caught:
                        model.step(**(args | change), token=token)
                    self.assertEqual((caught.exception.code, caught.exception.field), (code, field))
                    self.assertFalse(token.copies)
                    self.assertEqual(token.used_bytes, 0)
        stopped = its.CancelToken()
        stopped.cancel()
        with self.assertRaises(its.CancelledError):
            model.step(**(args | {"lr": 0}), token=stopped)
        for name, value in model.parameters().items():
            np.testing.assert_array_equal(value, self.weights[name])

    def test_rejected_updates_never_change_parameters(self):
        model = its.DLinear(**self.config, weights=self.weights)
        y = np.zeros((2, 1, 2), np.float32)
        cancelled = its.CancelToken()
        cancelled.cancel()
        for options, exception in (
            ({"token": cancelled}, its.CancelledError),
            ({"token": its.CancelToken(memory_bytes=1)}, its.ResourceError),
            ({"target_valid": np.ones((2, 2, 1), np.bool_)}, its.ShapeError),
            ({"target_valid": np.zeros_like(y, dtype=np.bool_)}, its.IndustryTSError),
            ({"copy": False}, its.IndustryTSError),
        ):
            with self.subTest(options=options), self.assertRaises(exception):
                model.step(self.x, y, channels=self.channels, lr=0.125, **options)
        with self.assertRaises(its.ShapeError):
            model.step(self.x, y[:1], channels=self.channels, lr=0.125)
        with self.assertRaises(its.ShapeError):
            model.predict(self.x.astype(np.float64), channels=self.channels)
        for name, value in model.parameters().items():
            np.testing.assert_array_equal(value, self.weights[name], strict=True)

    def test_named_parameters_and_package_mismatch(self):
        bad = self.weights.copy()
        bad["Linear_Trend.weights"] = bad.pop("Linear_Trend.weight")
        with self.assertRaises(its.ModelError):
            its.DLinear(**self.config, weights=bad)
        model = its.DLinear(**self.config, weights=self.weights)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "forecast"
            model.save_inference(directory)
            for mismatch in ({"channels": self.channels[::-1]}, {"seq_len": 4}):
                with (
                    self.subTest(mismatch=mismatch),
                    self.assertRaises(its.IndustryTSError) as ctx,
                ):
                    its.DLinear.load_inference(directory, **(self.config | mismatch))
                self.assertEqual(ctx.exception.code, "invalid_package")
            with self.assertRaises(its.IndustryTSError):
                model.save_inference(directory)

    def test_sdk_and_wheel_reload_after_producer_exits(self):
        evidence = Path(__file__).resolve().parents[2] / "evidence"
        cases = json.loads((evidence / "references/synthetic.json").read_bytes())[
            "items"
        ][ID]
        rules = json.loads((evidence / "rules/4.0.1-p1-candidate-1.json").read_bytes())[
            "rules"
        ]
        (rule,) = (
            r
            for r in rules
            if r["id"] == ID
            and r["output"] == "prediction"
            and r["unit"] == "synthetic"
            and r["task"] == "forecasting"
            and r["device"] == "cpu"
            and r["precision"] == "float32"
        )
        binary = "dlinear_reference.exe" if os.name == "nt" else "dlinear_reference"
        sdk = [Path(os.environ["ITS_SDK_EXAMPLES"]) / binary]
        python = [sys.executable, "-I", "-B", Path(__file__).resolve()]
        for branch in ("shared_7", "shared_8", "individual_7", "individual_8"):
            case = cases[branch]
            inputs = case["inputs"]
            config = {
                key: inputs["config"][key]
                for key in ("seq_len", "pred_len", "moving_avg")
            }
            config.update(channels=inputs["channels"], individual=inputs["individual"])
            request = {"id": ID, "branch": branch, "inputs": inputs}
            predict = {"config": config, "x": inputs["x"]}
            with self.subTest(branch=branch), tempfile.TemporaryDirectory() as tmp:
                rust_dir, wheel_dir = Path(tmp) / "rust", Path(tmp) / "wheel"
                rust = _run(sdk, "--export", rust_dir, request)["updated_prediction"]
                via_wheel = _run(python, "--predict", rust_dir, predict)
                wheel = _run(python, "--export", wheel_dir, request)
                via_rust = _run(sdk, "--predict", wheel_dir, predict)
                np.testing.assert_array_equal(rust, via_wheel)
                np.testing.assert_array_equal(wheel, via_rust)
                for actual in (via_wheel, via_rust):
                    np.testing.assert_allclose(
                        actual,
                        case["outputs"]["updated_prediction"],
                        atol=rule["atol"],
                        rtol=rule["rtol"],
                    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("--export", "--predict"):
        _python_process(sys.argv[1], Path(sys.argv[2]))
    else:
        unittest.main()
