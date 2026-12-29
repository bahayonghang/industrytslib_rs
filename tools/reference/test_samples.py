import io
import unittest

from samples import first_window


class WindowTests(unittest.TestCase):
    def test_gap_missing_and_duplicate_do_not_join_two_runs(self):
        raw = io.StringIO(
            'DateTime,分解炉出口温度\n'
            '2025-01-01 23:53:00,1\n2025-01-01 23:54:00,2\n'
            '2025-01-01 23:56:00,3\n2025-01-01 23:57:00,NaN\n'
            '2025-01-01 23:58:00,4\n2025-01-01 23:59:00,5\n'
            '2025-01-01 23:59:00,6\n2025-01-02 00:00:00,7\n'
            '2025-01-02 00:01:00,8\n2025-01-02 00:02:00,200\n'
        )
        self.assertEqual(first_window(raw, 3), (8, [6, 7, 8]))

    def test_short_or_constant_input_has_no_valid_window(self):
        for second in ['2', 'NaN']:
            with self.assertRaises(ValueError):
                first_window(io.StringIO('DateTime,分解炉出口温度\n'
                                         f'2025-01-01 00:00:00,2\n2025-01-01 00:01:00,{second}\n'), 2)


class RidgeTests(unittest.TestCase):
    def test_zero_mean_rank_deficient_closed_form(self):
        from ridge import fit
        # X 的两列相同。XᵀX + 2I 的对角为 4，非对角为 2。
        case = fit([[[-1, -1]], [[1, 1]]], [[[99], [1]], [[99], [7]]], 1, 2.0)
        out = case['outputs']
        self.assertEqual(out['labels'], [1, 7])
        for value in out['coefficients']:
            self.assertAlmostEqual(value, 1.0)
        self.assertAlmostEqual(out['intercept'], 4.0)
        for actual, expected in zip(out['prediction'], [2, 6], strict=True):
            self.assertAlmostEqual(actual, expected)

    def test_time_major_features_and_only_last_prediction_steps(self):
        from ridge import fit
        case = fit([[[1, 2], [4, 8]], [[3, 2], [4, 5]]],
                   [[[0, 0], [3, 5], [7, 11]], [[0, 0], [4, 6], [8, 12]]], 2, 1.0)
        self.assertEqual(case['outputs']['design'][0], [1, 2, 4, 8])
        self.assertEqual(case['outputs']['labels'][0], [3, 5, 7, 11])
