"""只用合成序列检查可分发对照的数值语义。"""

import json
import math
import unittest

from neural import generate


class NeuralReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = generate([float(i) for i in range(64)])

    def test_dlinear_edges_and_shared_gradient(self):
        record = self.records["time_series:forecasting:DLinear"]
        for length in (7, 8):
            for individual in (False, True):
                branch = f"{'individual' if individual else 'shared'}_{length}"
                inputs, outputs = record["inputs"][branch], record["outputs"][branch]
                with self.subTest(branch=branch):
                    # 末两行监督；第一个通道落后一分钟，边界点各重复一次。
                    left = 61 - length
                    self.assertEqual(inputs["target"], [[[61, 62], [62, 63]]])
                    self.assertEqual(outputs["padded"][0][0], [left, left + 1])
                    self.assertEqual(outputs["padded"][0][-1], [60, 61])
                    self.assertAlmostEqual(outputs["trend"][0][0][0], left + 1 / 3, places=5)
                    self.assertAlmostEqual(outputs["residual"][0][-1][1], 1 / 3, places=5)
                    forecast = outputs["prediction"][0]
                    self.assertEqual(outputs["reloaded_prediction"], outputs["updated_prediction"])
                    for t, row in enumerate(forecast):
                        for c, y in enumerate(row):
                            seasonal = outputs["seasonal_projection"][0][t][c]
                            trend = outputs["trend_projection"][0][t][c]
                            self.assertAlmostEqual(y, seasonal + trend, places=5)
                    # 四个目标的均方误差；共享偏置将两个通道梯度相加。
                    errors = [(forecast[0][c] - (61 + c)) / 2 for c in range(2)]
                    for c in range(2 if individual else 1):
                        key = f"Linear_Trend.{c}.bias" if individual else "Linear_Trend.bias"
                        grad = errors[c] if individual else sum(errors)
                        self.assertAlmostEqual(outputs["gradients"][key][0], grad, places=5)
                        expected = inputs["weights"][key][0] - inputs["optimizer"]["lr"] * grad
                        self.assertAlmostEqual(outputs["updated_weights"][key][0], expected, places=6)

    def test_scan_state_skip_and_chunk_gradient(self):
        record = self.records["time_series:forecasting:MambaSimple"]
        inputs, outputs = record["inputs"], record["outputs"]
        whole = outputs["whole"]
        chunks = outputs["chunk_diagnostic"]
        scan = whole["scan_inputs"]
        self.assertEqual(whole["states"], chunks["states"])
        self.assertEqual(whole["state_gradients"], chunks["state_gradients"])
        self.assertEqual(whole["prediction"], chunks["prediction"])
        self.assertEqual(whole["input_gradient"], chunks["input_gradient"])
        self.assertEqual(whole["states"][0][-1], whole["final_state"][0])
        self.assertEqual(inputs["initial_state"], [[[0] * 3] * 2])
        states = whole["states"][0]
        # 零初态和第一处分块边界分别检查输入项和跨块递推项。
        for t in (0, inputs["chunk_lengths"][0]):
            dt = scan["delta"][0][t][0]
            self.assertGreater(dt, 0)
            state = dt * scan["B"][0][t][0] * inputs["x"][0][t][0]
            if t:
                carry = math.exp(dt * scan["A"][0][0]) * states[t - 1][0][0]
                self.assertNotEqual(carry, 0)
                state += carry
            self.assertAlmostEqual(states[t][0][0], state, places=6)
        y = whole["prediction"][0]
        # 跳接系数的导数只取决于损失、输入和输出，不依赖扫描的内部实现。
        d_grad = sum(
            (row[0] - target[0]) * x[0]
            for row, target, x in zip(y, inputs["target"][0], inputs["x"][0], strict=True)
        ) / len(y)
        for result in (whole, chunks):
            # D 与参数共享存储，若更新后才取扫描实参，跳接无法还原。
            self.assertEqual(result["scan_inputs"]["D"], inputs["weights"]["D"])
            for t, row in enumerate(result["prediction"][0]):
                readout = sum(s * c for s, c in zip(
                    result["states"][0][t][0], result["scan_inputs"]["C"][0][t], strict=True
                ))
                skip = inputs["x"][0][t][0] * result["scan_inputs"]["D"][0]
                self.assertAlmostEqual(row[0], readout + skip, places=6)
            self.assertAlmostEqual(result["gradients"]["D"][0], d_grad, places=6)
            expected = inputs["weights"]["D"][0] - inputs["optimizer"]["lr"] * d_grad
            self.assertAlmostEqual(result["updated_weights"]["D"][0], expected, places=6)

    def test_finite_reproducible_json(self):
        serialized = json.dumps(self.records, allow_nan=False)
        self.assertEqual(json.loads(serialized), generate([float(i) for i in range(64)]))


if __name__ == "__main__":
    unittest.main()
