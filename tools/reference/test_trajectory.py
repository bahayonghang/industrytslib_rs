"""只用公开合成序列核算离线轨迹；不连接服务或设备。"""

import json
import math
import unittest
from statistics import mean, pstdev
from importlib.util import find_spec

from samples import synthetic


@unittest.skipUnless(find_spec('industrytslib'), '须使用固定的 4.0.1 参考环境')
class TrajectoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from trajectory import generate
        cls.cases = generate(synthetic())

    def test_projection_is_not_the_scored_trajectory(self):
        case = self.cases['direct:trajectory:nurbs']['move_blocking']
        inp, out = case['inputs'], case['outputs']
        self.assertEqual((out['parameter_dim'], out['effective_parameter_dim']), (55, 50))
        self.assertEqual([p[0] for p in out['control_points']], inp['current_point'])
        self.assertNotEqual(inp['theta'], out['repaired_theta'])
        for row in out['weights']:
            self.assertAlmostEqual(math.prod(row), 1.)
            self.assertTrue(all(.5 <= w <= 1.5 for w in row))
        self.assertNotEqual(out['decoded_curve'][1:], out['projected_curve'])
        self.assertNotEqual(out['projected_curve'], out['scored_curve'])
        self.assertEqual(out['block_ranges'], [[i, i + 5] for i in range(0, 30, 5)])
        previous = inp['current_point']
        limited = []
        for i, (start, end) in enumerate(out['block_ranges']):
            means = [sum(col) / 5 for col in zip(*out['projected_curve'][start:end])]
            limits = inp['config']['dispatch_max_block_jump_per_var']
            clipped = [max(x - r, min(x + r, y)) for x, r, y in zip(previous, limits, means, strict=True)]
            if any(abs(x - y) > 1e-10 for x, y in zip(clipped, means)):
                limited.append(i)
            for x, y in zip(clipped, out['blocks'][i], strict=True):
                self.assertAlmostEqual(x, y)
            self.assertEqual(out['scored_curve'][start:end], [out['blocks'][i]] * 5)
            previous = clipped
        self.assertIn(0, limited)
        self.assertIn(1, limited)
        self.assertEqual(out['violations'], [])

    def test_basis_endpoints_and_interior(self):
        fixed = self.cases['direct:trajectory:fixed_basis']
        first_moves = {row['outputs']['scored_curve'][0][-1] for row in fixed.values()}
        self.assertEqual(len(first_moves), 3, '分块不能抹去全部基函数差别')
        for kind in ('bspline', 'polynomial_d4', 'piecewise_linear'):
            out = fixed[kind]['outputs']
            curve = out['decoded_curve']
            self.assertEqual(curve[0], fixed[kind]['inputs']['current_point'])
            self.assertEqual(curve[-1], [p[-1] for p in out['control_points']])
            p = out['control_points'][0]
            self.assertEqual(out['weights'][0], [1.] * len(p))
            if kind == 'polynomial_d4':
                # 第 5 步位于等距插值节点 0 和 1 之间的 2/3 处。
                self.assertEqual(len(p), 5)
                expected = sum(x * math.prod((2 / 3 - j) / (i - j) for j in range(5) if j != i)
                               for i, x in enumerate(p))
            elif kind == 'bspline':
                # 三次开区间首个结点段中点的四项基函数值。
                expected = (12 * p[0] + 57 * p[1] + 25 * p[2] + 2 * p[3]) / 96
            else:
                expected = (p[0] + 5 * p[1]) / 6
            self.assertAlmostEqual(curve[5][0], expected, places=11)

    def test_rescore_after_stepping_and_reject_terminal_drift(self):
        curves = self.cases['direct:trajectory:nurbs']
        regular = curves['move_blocking']['outputs']
        stepped = curves['stepped']['outputs']
        self.assertNotEqual(stepped['dispatched_curve'], stepped['scored_curve'])
        for row, expected in zip(stepped['dispatch_prediction'], regular['prediction'], strict=True):
            for y, other in zip(row, expected, strict=True):
                self.assertAlmostEqual(y, other, places=12)
        self.assertNotEqual(stepped['prediction'], regular['prediction'])
        self.assertEqual(stepped['work']['model_rows'], 300)
        self.assertIn(['rate', 0, 0], stepped['violations'])
        self.assertIn(['rate', 10, 0], stepped['violations'])
        self.assertEqual(stepped['status'], 'no_deployable_candidate')
        self.assertTrue(regular['geometry_feasible'])
        rejected = curves['terminal_drift']['outputs']
        self.assertFalse(rejected['geometry_feasible'])
        self.assertIn('geometry_infeasible', rejected['reasons'])
        self.assertEqual(rejected['status'], 'no_deployable_candidate')
        for first, other in zip(regular['weights'], stepped['weights'], strict=True):
            for w1, w2 in zip(first, other, strict=True):
                self.assertAlmostEqual(w1, w2, places=12)

    def test_rule_profiles_use_independent_response_and_reject_in_place(self):
        history = synthetic()[:48]
        h = (history[-1] - mean(history)) / pstdev(history)
        for kind, expected, status in [('keep_last', [-.5, .25], 'accepted_noop'),
                                       ('rule_smoothing', [-.375, .1875], 'accepted_action')]:
            rules = self.cases[f'direct:search:{kind}']
            out = rules['nominal']['outputs']
            self.assertEqual(out['candidate'], expected)
            self.assertEqual(out['scored_curve'], [expected] * 30)
            self.assertEqual(out['suggestion'], expected)
            self.assertEqual(out['status'], status)
            self.assertEqual(out['work']['evolution_evaluations'], 0)
            self.assertEqual(out['work']['model_rows'], 62)
            self.assertEqual(out['work']['baseline_rows'], 2)
            for t, row in enumerate(out['prediction']):
                for j, y in enumerate(row):
                    self.assertAlmostEqual(y, h / 2 + expected[j])
                    self.assertAlmostEqual(out['f'][t][j][1], (expected[j] - [-.5, .25][j]) ** 2)
                    self.assertAlmostEqual(out['g'][t][j], y - .75)
                    self.assertAlmostEqual(out['h'][t][j], y)
            invalid = rules['outside_bounds']['outputs']
            self.assertEqual(invalid['status'], 'no_deployable_candidate')
            self.assertIsNone(invalid['suggestion'])
            self.assertIsNone(invalid['hold_reason'])
            self.assertIn('amplitude_exceeded', invalid['reasons'])
            self.assertGreater(invalid['scored_curve'][0][1], .5)
            self.assertEqual(invalid['projected_curve'][0][1], .5)
        kept = self.cases['direct:search:keep_last']['nominal']['outputs']
        self.assertEqual(kept['hold_reason'], 'apc_nominal_keep_last')
        self.assertNotEqual(kept['prediction'], out['prediction'])
        self.assertAlmostEqual(out['prediction'][0][0] - kept['prediction'][0][0], .125)
        self.assertAlmostEqual(rules['outside_bounds']['outputs']['candidate'][1], .5125)
        jump = rules['kpi_jump']['outputs']
        self.assertEqual(jump['status'], 'no_deployable_candidate')
        self.assertTrue(jump['feasible'])
        self.assertFalse(jump['acceptable'])
        self.assertEqual(jump['reasons'], ['kpi_physical_invalid'])
        self.assertEqual(jump['kpi_failures'], [['response_0', 0, 'history_tail_jump_exceeded']])
        rate = rules['first_jump']['outputs']
        self.assertEqual(rate['violations'], [['rate', 0, 0]])
        self.assertEqual(rate['status'], 'no_deployable_candidate')

    def test_tracking_keeps_best_iteration_and_checks_hard_budget(self):
        tracking = self.cases['direct:world:virtual_tracking']
        first = tracking['one_step']['outputs']
        self.assertEqual(first['iterations'], [4])
        self.assertAlmostEqual(first['iteration_errors'][0][0][0], .375)
        self.assertAlmostEqual(first['commanded'][0][0], .7215625)
        self.assertAlmostEqual(first['tracking_error'][0][0], .0784375)
        edge = tracking['deadzone_boundary']['outputs']
        self.assertEqual(edge['effective'], [[0.]])
        self.assertGreater(edge['commanded'][0][0], 0.)
        self.assertTrue(edge['hard_threshold_pass'])
        self.assertAlmostEqual(edge['curve_penalty'], .125)
        self.assertAlmostEqual(edge['soft_penalty'], 2 * .125 + .5 - .65 * .125)
        missed = tracking['deadzone_excess']['outputs']
        self.assertFalse(missed['hard_threshold_pass'])
        self.assertAlmostEqual(missed['hard_block_penalty'], 1e-6)
        twin = tracking['two_mv']['outputs']
        self.assertEqual(len(twin['commanded']), 3)
        for mv, cv in zip(twin['effective'], twin['proxy'], strict=True):
            self.assertAlmostEqual(cv[0], .1 + .5 * (mv[0] - .3 + mv[1] - .5))
        reverse = tracking['reversal']['outputs']
        self.assertNotEqual(reverse['commanded'], reverse['effective'])
        self.assertGreater(reverse['hysteresis_flip_ratio'], 0.)
        self.assertFalse(reverse['hard_threshold_pass'])

    def test_replay_has_finite_json_and_units_for_every_id(self):
        from trajectory import OUTPUTS, SYNTHETIC_ONLY
        self.assertEqual(json.loads(json.dumps(self.cases, allow_nan=False)), self.cases)
        def native(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    self.assertIs(type(key), str)
                    native(child)
            elif isinstance(value, list):
                for child in value:
                    native(child)
            else:
                self.assertIn(type(value), (str, bool, int, float, type(None)))
        native(self.cases)
        self.assertEqual(set(self.cases), set(OUTPUTS))
        for name, cases in self.cases.items():
            keys = set().union(*(case['outputs'] for case in cases.values()))
            self.assertEqual(keys, set(OUTPUTS[name]))
        tracking = 'direct:world:virtual_tracking'
        self.assertEqual(SYNTHETIC_ONLY, {tracking: set(self.cases[tracking]) - {'history_target'}})
        inputs = self.cases[tracking]['history_target']['inputs']
        self.assertEqual(inputs['history_samples'], synthetic()[:48])
