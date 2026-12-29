"""用手算序列核对冻结包，不需要生产数据。"""

import json
import unittest
from math import exp

from preprocessing import generate


class PreprocessingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = [float(i * i) for i in range(64)]
        cls.records = generate(cls.sample)

    def test_moving_average_warmup_weights_and_adjusted_exponential(self):
        result = self.records["direct:preprocess:smooth_moving_average"]["outputs"]
        simple = result["simple"]
        self.assertEqual(simple["missing"]["signal"][:4], [True, True, False, False])
        self.assertEqual(simple["values"]["signal"][:4], [None, None, 5 / 3, 14 / 3])
        weighted = result["weighted"]["values"]["signal"]
        self.assertEqual(weighted[:4], [None, None, 9 / 4, 23 / 4])
        exponential = result["exponential"]["values"]["signal"]
        self.assertEqual(exponential[0], 0.0)
        self.assertAlmostEqual(exponential[1], 2 / 3)
        self.assertAlmostEqual(exponential[2], 18 / 7)

    def test_fixed_then_seasonal_difference_keeps_time_and_counts_lost_rows(self):
        result = self.records["direct:preprocess:series_difference"]["outputs"]
        first = result["first"]["values"]["signal_diff_1"]
        second = result["second"]["values"]["signal_diff_2"]
        seasonal = result["seasonal"]
        self.assertEqual(first[:8], [None, 1, 3, 5, 7, 9, 14, 10])
        self.assertEqual(second[:8], [None, None, 2, 2, 2, 2, 5, -4])
        self.assertEqual(result["period_one"]["values"]["signal_diff_2_seasonal_1"], second)
        self.assertEqual(seasonal["values"]["signal_diff_2_seasonal_4"][:9],
                         [None] * 6 + [3, -6, 3])
        self.assertEqual(seasonal["values"]["DateTime"][6], "2000-01-01T00:06:00+00:00")
        counts = seasonal["info"]["columns"]["signal"]
        self.assertEqual(counts["differenced_length"], 58)
        self.assertEqual(counts["lost_observations"], 6)

    def test_initial_and_long_gaps_and_unselected_column(self):
        result = self.records["direct:preprocess:impute_forward_fill"]["outputs"]
        limited = result["limited"]["values"]
        self.assertEqual(limited["signal"][:7], [None, None, 4, 9, 9, 9, 39])
        self.assertEqual(limited["signal"][18:26], [292, 292] + [None] * 6)
        self.assertEqual(limited["other"][:4], [0, 1, None, 9])
        self.assertEqual(result["unlimited"]["values"]["signal"][18:26], [292] * 8)
        self.assertEqual(result["limited"]["missing"]["signal"][-2:], [False, False])

    def test_time_and_row_interpolation_diverge_at_irregular_sampling(self):
        result = self.records["direct:preprocess:impute_linear"]["outputs"]
        self.assertEqual(result["time"]["values"]["signal"][:7], [None, None, 4, 9, 19, 34, 39])
        self.assertEqual(result["row"]["values"]["signal"][4:6], [19, 29])
        self.assertEqual(result["time"]["missing"]["signal"][-2:], [True, True])
        self.assertEqual(result["time"]["nan_indices"]["signal"], [0, 1, 62, 63])
        self.assertNotIn("signal", result["row"]["nan_indices"])
        spline = self.records["direct:preprocess:impute_spline"]["outputs"]
        self.assertEqual(spline["insufficient"]["values"]["signal"], [None, None, 4, 9, None, None])
        self.assertFalse(any(spline["cubic"]["missing"]["signal"]))
        self.assertEqual(spline["cubic"]["values"]["signal"][6], 39)

    def test_strict_fences_population_scores_and_missing_observations(self):
        iqr = self.records["direct:preprocess:outlier_iqr"]["outputs"]
        zscore = self.records["direct:preprocess:outlier_zscore"]["outputs"]
        # 四分位点 0 和 2，围栏 -3 和 5；仅越界的 -4、6 计异常。
        edges = iqr["edges"]["values"]
        self.assertEqual(edges["signal_outlier_flag"], [True] + [False] * 7 + [True])
        self.assertEqual(edges["signal_outlier_score"], [0.5] + [0.0] * 7 + [0.5])
        self.assertEqual(edges["constant_outlier_flag"], [False] * 9)
        # 8 个有效值，均值 0，总体标准差 1；等于阈值不计异常。
        scores = zscore["edges"]["values"]
        self.assertEqual(scores["boundary_outlier_score"], [2] + [0] * 6 + [2, None])
        self.assertEqual(scores["boundary_outlier_flag"], [False] * 9)
        self.assertEqual(scores["constant_outlier_score"], [0.0] * 9)
        for result in (iqr, zscore):
            flags = result["spikes"]["values"]["signal_outlier_flag"]
            self.assertTrue(flags[0] and flags[32] and flags[-1])
            self.assertFalse(flags[4])

    def test_rolling_alignment_and_missing_windows(self):
        median = self.records["direct:preprocess:smooth_median"]["outputs"]
        self.assertEqual(median["odd"]["values"]["signal"][:4], [None, None, 1, 4])
        self.assertEqual(median["even"]["values"]["signal"][:4], [None, None, None, 2.5])
        self.assertEqual(median["gaps"]["values"]["signal"][6:9], [None, None, 49])
        self.assertEqual(median["centered"]["values"]["signal"][:4], [None, 1, 4, 9])
        quantile = self.records["direct:preprocess:smooth_quantile"]["outputs"]
        self.assertEqual(quantile["linear"]["values"]["signal"][:4], [None, None, None, 0.75])
        self.assertEqual(quantile["centered"]["values"]["signal"][:4], [None, 1, 4, 9])

    def test_offline_smoothing_edges_and_short_segments(self):
        gaussian = self.records["direct:preprocess:smooth_gaussian_kernel"]["outputs"]
        self.assertAlmostEqual(gaussian["three"]["values"]["signal"][0],
                               (exp(-0.5) + 4 * exp(-2)) / (1 + exp(-0.5) + exp(-2)))
        loess = self.records["direct:preprocess:smooth_loess"]["outputs"]
        self.assertAlmostEqual(loess["full"]["values"]["signal"][0], 343 / 855)
        savgol = self.records["direct:preprocess:smooth_savgol"]["outputs"]
        self.assertEqual(savgol["short"]["values"]["signal"], [0, 1, 4, 9])
        self.assertAlmostEqual(savgol["full"]["values"]["signal"][6], 36 + 51 / 35)
        self.assertEqual(savgol["gaps"]["missing"]["signal"][:7], [True] * 6 + [False])
        spline = self.records["direct:preprocess:smooth_spline"]["outputs"]
        self.assertEqual(spline["gaps"]["missing"]["signal"][:7],
                         [True, True, False, False, True, True, False])
        self.assertNotAlmostEqual(spline["gaps"]["values"]["signal"][6], 39)

    def test_future_changes_do_not_rewrite_online_history(self):
        revised = self.sample.copy()
        revised[32] -= 100
        changed = generate(revised)
        causal = {"impute_forward_fill", "series_difference", "smooth_moving_average",
                  "smooth_median", "smooth_quantile"}
        for key, record in self.records.items():
            for branch, before in record["inputs"].items():
                original = record["outputs"][branch]["values"]
                updated = changed[key]["outputs"][branch]["values"]
                with self.subTest(key=key, branch=branch):
                    self.assertEqual(original["other"], before["values"]["other"])
                    self.assertEqual(original["DateTime"], before["values"]["DateTime"])
                    online = key.split(":")[-1] in causal and branch != "centered"
                    self.assertEqual(before["mode"], "online" if online else "offline")
                    if online:
                        for column, values in original.items():
                            self.assertEqual(values[:32], updated[column][:32])
        median = "direct:preprocess:smooth_median"
        self.assertEqual(self.records[median]["outputs"]["centered"]["values"]["signal"][31], 961)
        self.assertEqual(changed[median]["outputs"]["centered"]["values"]["signal"][31], 924)
        json.dumps(self.records, allow_nan=False)
