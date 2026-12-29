import copy
import unittest

from evidence import ROOT, load
from zdt1 import assess, hypervolume


class EqualBudgetTest(unittest.TestCase):
    def setUp(self):
        self.protocol = load(ROOT / 'evidence/rules/4.0.1-p1-candidate-1.json')['randomized']
        self.runs = {'runs': [dict(seed=s, evaluations=1024, directions=['min', 'min'],
                                   X=[[0.25, 0.0]], F=[[0.25, 0.5]], feasible=[True])
                              for s in self.protocol['seeds']]}

    def test_union_not_sum_and_signed_median(self):
        # 两矩形面积 4 和 3，重叠 2；内点不应多算。
        self.assertEqual(hypervolume([[2, 1], [1, 2], [3, 3]], [3, 4]), 5)
        bad = copy.deepcopy(self.runs)
        for run in bad['runs'][:2]:
            run.update(X=[[1.0, 0.0]], F=[[1.0, 0.0]])
        verdict, errors = assess(self.protocol, self.runs, bad)
        self.assertEqual(verdict, 'passed')
        self.assertEqual(errors['median_delta'], 0)
        bad['runs'][2].update(X=[[1.0, 0.0]], F=[[1.0, 0.0]])
        verdict, errors = assess(self.protocol, self.runs, bad)
        self.assertEqual(verdict, 'failed')
        self.assertLess(errors['median_delta'], -0.01)

    def test_any_invalid_run_overrides_a_good_median(self):
        for patch in (dict(seed=47), dict(evaluations=1023), dict(F=[], X=[], feasible=[]),
                      dict(directions=['max', 'min']), dict(F=[[1.2, 0.0]]), dict(feasible=[False]),
                      dict(X=[[0.0, float('nan')]]), dict(F=[[0.25, 0.0]])):
            bad = copy.deepcopy(self.runs)
            bad['runs'][0].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                assess(self.protocol, self.runs, bad)
        with self.assertRaises(ValueError):
            assess(self.protocol, self.runs, {'runs': self.runs['runs'][:-1]})
