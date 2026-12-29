import json
import unittest

from solver import generate


class FixedPopulationTest(unittest.TestCase):
    def test_reject_degenerate_channel_before_selection(self):
        for values in ([1.0] * 64, [0.0] * 63 + [float("nan")], [1.0, 2.0] * 31):
            with self.subTest(length=len(values)), self.assertRaisesRegex(ValueError, "64"):
                generate(values)

    def test_feasible_front_and_offline_selection(self):
        # 两段均值为 0 和 1，目标尺度为 1 和 2。下标均从 0 开始。
        case = generate([0.0] * 32 + [1.0] * 32)["optimization:solver:NSGA2"]
        json.dumps(case, allow_nan=False)
        inputs, outputs = case["inputs"], case["outputs"]
        self.assertEqual(inputs["X"][2], inputs["X"][4])
        self.assertEqual(outputs["evaluated_rows"], [0, 1, 2, 3, 5, 6, 7, 8])

        # 第 0 行目标最小但违规；第 3 行可行，被第 5 行支配。
        self.assertEqual(outputs["sorted_rows"], [1, 2, 5, 6, 7, 3, 8, 0])
        self.assertEqual(outputs["feasible"], [True] * 6 + [False, False])
        self.assertEqual(outputs["rank"], [0, 0, 0, 0, 0, 1, None, None])
        self.assertEqual(outputs["CV"][:6], [0.0] * 6)
        self.assertAlmostEqual(outputs["CV"][6], 0.25)
        self.assertEqual(outputs["CV"][7], 0.5)

        # 第 5 行两侧跨度为 7/10、12/20，平均 0.65。边界无穷与未排名分开。
        self.assertEqual(outputs["crowding_infinite"], [True, False, False, True, False, True, False, False])
        expected = [None, 0.5, 0.65, None, 0.5, None, None, None]
        for actual, distance in zip(outputs["crowding"], expected, strict=True):
            self.assertAlmostEqual(actual, distance)
        self.assertCountEqual(outputs["survivor_rows"], [1, 5, 6])

        # 均衡点归一化后为 (0.4, 0.4)，能耗最小点为 (0, 1)。
        self.assertEqual(outputs["pareto_rows"], [1, 2, 5, 6, 7])
        self.assertEqual(outputs["selected"]["均衡"], {
            "selected_index": 2, "row": 5, "X": [4.0, 1.0], "F": [4.0, 8.0],
        })
        self.assertEqual(outputs["selected"]["能耗"], {
            "selected_index": 3, "row": 6, "X": [5.0, 1.0], "F": [0.0, 20.0],
        })
