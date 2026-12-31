import json
import math
import unittest
from importlib.util import find_spec

from monitoring import OUTPUTS, generate
from samples import synthetic


@unittest.skipUnless(find_spec('industrytslib'), '需要固定的上游 Python 参考环境')
class MonitoringTests(unittest.TestCase):
    def test_offline_consumer_reloads_fitted_parameters_before_scoring(self):
        cases = generate(synthetic())['monitoring']
        out = cases['consumer']['outputs']
        # 训练值相对 2x+1 的误差为 [+1,-1,-1,+1]，与常量列、x 列均正交。
        self.assertEqual(out['parameters'], {'slope': 2., 'bias': 1.})
        self.assertEqual(out['prediction'], [11., 13., 15.])
        self.assertEqual(out['reloaded_prediction'], [11., 13., 15.])
        self.assertEqual(out['error'], [1., -2., 4.])
        self.assertEqual(out['mean_signed_error'], 1.)
        self.assertAlmostEqual(out['test_mae'], 7 / 3)
        self.assertAlmostEqual(out['test_rmse'], math.sqrt(7))
        self.assertEqual(out['registration_results'], ['accepted', 'duplicate_id', 'missing_capability'])
        # 独立消费端必须能仅凭冻结输入重放，输出量纲不能遗漏或引入非有限值。
        decoded = json.loads(json.dumps(cases, allow_nan=False))
        self.assertEqual(decoded, cases)
        self.assertEqual(set(OUTPUTS['monitoring']),
                         set().union(*(case['outputs'] for case in decoded.values())))

    def test_two_sample_ks_crosses_but_does_not_include_threshold(self):
        out = generate(synthetic())['monitoring']['drift']['outputs']
        # 二点分布的经验分布函数仅在 [0,1) 上不同：零的频数相差 1、2、3。
        self.assertEqual(out['ks'], [1 / 8, 2 / 8, 3 / 8])
        self.assertEqual(out['drifted'], [False, False, True])

    def test_signed_contributions_and_delayed_revisions_are_version_scoped(self):
        branch = generate(synthetic())['monitoring']['events']
        out = branch['outputs']
        # 同一时刻与事件在两个版本下分别落在上、下界，不能按事件号独自关联。
        self.assertEqual(out['contributions'], [[4, -1], [2, -2], [6, -1], [1, -2], [2, -2]])
        self.assertEqual(out['prediction'], [10, 4, 12, 3, 7])
        self.assertEqual(out['final_prediction'], out['prediction'])
        self.assertEqual(out['residual'], [[-6, 0], [0, -6], [-8, 2], [1, -7], [-3, -3]])
        self.assertEqual(out['feasible'], [True, True, False, False, True])
        self.assertEqual(out['reason'], ['within_bounds', 'within_bounds', 'above_max', 'below_min',
                                         'within_bounds'])
        self.assertEqual(out['residual_unit'], 'kPa')
        self.assertEqual(out['actions'], ['accepted', 'accepted', 'accepted', 'duplicate',
                                          'revised', 'duplicate', 'stale', 'accepted'])
        self.assertEqual(out['counts'][0], {'v1': 0, 'v2': 0})
        self.assertEqual(out['mae'][0], {})
        self.assertEqual(out['mae'][1], {'v1': 2})
        self.assertEqual(out['mae'][2], {'v1': 2, 'v2': 3})
        # v1 的两个误差原为 2、4，修订后为 2、1；v2 在此期间不变。
        self.assertEqual(out['mae'][3:5], [{'v1': 3, 'v2': 3}] * 2)
        self.assertEqual(out['mae'][5:8], [{'v1': 1.5, 'v2': 3}] * 3)
        self.assertEqual(out['mae'][-1], {'v1': 1.5, 'v2': 2})
        self.assertAlmostEqual(out['rmse'][4]['v1'], math.sqrt(10))
        self.assertAlmostEqual(out['rmse'][-1]['v1'], math.sqrt(2.5))
        self.assertAlmostEqual(out['rmse'][-1]['v2'], math.sqrt(5))
        self.assertEqual(out['counts'][-1], {'v1': 2, 'v2': 2})
        self.assertEqual(out['active_revisions'], [2, 1, 1, 1, None])

    def test_validation_only_selects_ridge_after_refitting_every_fold(self):
        # 交替序列满足 y=2-x。n 为奇数，拟合时 0 比 2 多一次，验证时各占一半。
        cases = generate([0., 2.] * 32)['monitoring']
        base = cases['rolling']['outputs']
        changed = cases['perturbed']['outputs']
        self.assertEqual(base['winner'], 0)
        self.assertEqual(base['fits_used'], 9)
        self.assertEqual(base['validation_rows'], 72)
        for i, n in enumerate((31, 39, 47)):
            self.assertAlmostEqual(base['mean'][i], 1 - 1 / n)
            self.assertAlmostEqual(base['scale'][i], math.sqrt(1 - 1 / n**2))
            self.assertAlmostEqual(base['intercept'][i][0], 1 + 1 / n)
            self.assertAlmostEqual(base['fold_mae'][i][0], 1 / (n + 1))
            self.assertAlmostEqual(base['fold_rmse'][i][0], math.sqrt(1 + 1 / n**2) / (n + 1))
        for key in ('mean', 'scale', 'coefficient', 'intercept', 'fold_mae', 'fold_rmse',
                    'validation_prediction', 'score', 'winner', 'fits_used'):
            self.assertEqual(base[key], changed[key])
        self.assertNotEqual(base['test_mae'], changed['test_mae'])
        self.assertEqual(base['test_prediction'][0], changed['test_prediction'][0])
