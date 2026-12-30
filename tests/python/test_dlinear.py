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
