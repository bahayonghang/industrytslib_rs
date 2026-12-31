"""只用合成序列消费集成树参考；不读取外部模型。"""

import importlib.util
import json
import math
import unittest

from samples import synthetic


FORESTS = ('ExtraTrees', 'RandomForest')
BOOSTERS = ('GradientBoosting', 'HistGradientBoosting')
NAMES = FORESTS + BOOSTERS


@unittest.skipUnless(importlib.util.find_spec('industrytslib'), '需要固定的 4.0.1 环境')
class EnsembleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ensemble import generate_synthetic_with_joblibs

        records, cls.joblibs = generate_synthetic_with_joblibs()
        cls.records = json.loads(json.dumps(records, allow_nan=False))

    def case(self, name, branch):
        case = self.records['MLTrainer:regressor:' + name][branch]
        return case['inputs'], case['outputs']

    def test_weighted_split_equality_missing_and_rounds(self):
        import numpy as np

        for name in NAMES:
            with self.subTest(name=name):
                inputs, out = self.case(name, 'weighted')
                x, y = np.asarray(inputs['design'], float)[:, 0], np.asarray(inputs['labels'])
                weights = np.asarray(inputs['sample_weight'])
                hist = name == 'HistGradientBoosting'
                self.assertEqual(out['effective_rounds'], 2 if hist else 3)
                threshold = 347077984.0 if name == 'ExtraTrees' else 2.0
                self.assertEqual(out['threshold'][0][0], threshold)
                probes = np.asarray(inputs['probes'][:3])[:, 0]
                self.assertLess(probes[0], threshold)
                self.assertEqual(probes[1], threshold)
                self.assertGreater(probes[2], threshold)
                self.assertEqual(out['leaf'][0][len(y):len(y)+3], [1, 1, 2])
                if name != 'GradientBoosting':
                    self.assertEqual(out['leaf'][0][-1], 1)
                if name in BOOSTERS:
                    self.assertAlmostEqual(out['initial'], np.average(y, weights=weights))
                    stage = np.full(len(out['prediction']), out['initial'])
                for k in range(out['effective_rounds']):
                    root = out['nodes'][k][0]
                    left = np.where(np.isnan(x), root['missing_left'], x <= out['threshold'][k][0])
                    mass = weights
                    if name == 'RandomForest':
                        rows = np.random.RandomState(out['tree_seed'][k]).choice(
                            len(y), len(y), p=weights / weights.sum())
                        self.assertEqual(out['sample_indices'][k], rows.tolist())
                        mass = np.bincount(rows, minlength=len(y))
                    np.testing.assert_array_equal(out['node_weight'][k],
                                                  [sum(mass), sum(mass[left]), sum(mass[~left])])
                    residual = y if name in FORESTS else y - stage[:len(y)]
                    for index, mask in [(1, left), (2, ~left)]:
                        expected = np.average(residual[mask], weights=mass[mask])
                        if hist:
                            expected *= 0.25  # 直方图树存储的叶值已乘学习率。
                        self.assertAlmostEqual(out['node_value'][k][index], expected, places=6)
                    tree = np.take(out['node_value'][k], out['leaf'][k])
                    np.testing.assert_allclose(out['tree_prediction'][k], tree)
                    if name in BOOSTERS:
                        gradient = residual * weights if hist else residual
                        np.testing.assert_allclose(out['negative_gradient'][k], gradient, atol=1e-6)
                        stage += tree if hist else 0.25 * tree
                    else:
                        stage = np.mean(out['tree_prediction'][:k+1], axis=0)
                    np.testing.assert_allclose(out['staged'][k], stage)
                np.testing.assert_allclose(out['prediction'], stage)
                self.assertEqual(out['prediction'], out['reloaded_prediction'])
                if hist:
                    self.assertEqual(out['bin_thresholds'], [[0.5, 2.0, 3.5]])
                    self.assertEqual(out['bin_indices'][-4:], [[1], [1], [2], [8]])
                    self.assertEqual(len(out['validation_score']), 3)
                    self.assertLess(out['effective_rounds'], inputs['parameters']['ml_params']['max_iter'])

    def test_bootstrap_candidates_and_random_thresholds(self):
        import numpy as np

        for name in FORESTS:
            for seed in (17, 31, 47, 73, 101):
                with self.subTest(name=name, seed=seed):
                    inputs, out = self.case(name, f'seed_{seed}')
                    x = np.asarray(out['design'], np.float32)
                    y = np.asarray(out['labels'])
                    seeds = np.random.RandomState(seed).randint(2**31 - 1, size=3)
                    self.assertEqual(out['tree_seed'], seeds.tolist())
                    for k, state in enumerate(seeds):
                        rng = np.random.RandomState(state)
                        self.assertEqual(out['splitter_seed'][k], rng.randint(2**31 - 1))
                        rows = np.arange(len(y))
                        if name == 'RandomForest':
                            rows = np.random.RandomState(state).randint(len(y), size=len(y))
                        np.testing.assert_array_equal(out['sample_indices'][k], rows)
                        nodes = out['nodes'][k]
                        for i, node in enumerate(nodes):
                            if node['left'] == -1:
                                continue
                            features = out['candidate_features'][k][i]
                            self.assertIn(node['feature'], features)
                            self.assertEqual(len(set(features)), len(features))
                        # 独立穷举根节点的可选切分，用子节点残差平方和验证实际胜者。
                        splits = []
                        for j, feature in enumerate(out['candidate_features'][k][0]):
                            column = x[rows, feature].astype(float)
                            unique = np.unique(column)
                            cuts = (unique[1:] + unique[:-1]) / 2
                            if name == 'ExtraTrees':
                                cuts = [out['candidate_threshold'][k][0][j]]
                            for cut in cuts:
                                left = column <= cut
                                error = sum(len(v) * v.var() for v in (y[rows[left]], y[rows[~left]]))
                                splits.append((error, feature, cut))
                        actual = (nodes[0]['feature'], out['threshold'][k][0])
                        best = min(cost for cost, _, _ in splits)
                        self.assertTrue(any((feature, cut) == actual and abs(cost - best) < 1e-10
                                            for cost, feature, cut in splits))
                    if seed == 17:
                        self.assertEqual(out['candidate_features'][0][0], [1, 0])
                        if name == 'ExtraTrees':
                            column = x[:, 1].astype(float)
                            expected = column.min() + np.ptp(column) * 298735509 / 2147483647
                            self.assertAlmostEqual(out['candidate_threshold'][0][0][0], expected)
                            self.assertNotIn(out['threshold'][0][0], x[:, 0])

    def test_multioutput_category_and_rejection_boundaries(self):
        import numpy as np
        from ensemble import OUTPUTS, SYNTHETIC_ONLY

        for name in NAMES:
            key = 'MLTrainer:regressor:' + name
            branches = self.records[key]
            self.assertEqual(set(OUTPUTS[key]), set().union(*(b['outputs'] for b in branches.values())))
            self.assertEqual(SYNTHETIC_ONLY[key], {k for k, b in branches.items() if 'values' not in b['inputs']})
            inputs, out = self.case(name, 'multioutput')
            if name in FORESTS:
                np.testing.assert_array_equal(out['labels'], np.asarray(inputs['targets'])[:, -2:, 0])
                for k, rows in enumerate(out['sample_indices']):
                    for leaf in set(out['leaf'][k]):
                        members = [row for row in rows if out['leaf'][k][row] == leaf]
                        expected = np.mean(np.asarray(out['labels'])[members], axis=0)
                        np.testing.assert_allclose(out['node_value'][k][leaf], expected)
                np.testing.assert_allclose(out['prediction'], np.mean(out['tree_prediction'], axis=0))
            else:
                self.assertEqual(out['fit_error'], 'ValueError: y should be a 1d array, got an array of shape (8, 2) instead.')
        _, missing = self.case('GradientBoosting', 'missing')
        self.assertEqual(missing['fit_error'], 'ValueError: Input X contains NaN.')
        self.assertEqual(missing['predict_error'], missing['fit_error'])
        _, cat = self.case('HistGradientBoosting', 'categorical')
        self.assertEqual(cat['categories'], [[10, 20, 30, 40]])
        self.assertEqual(cat['bin_indices'][-6:], [[0], [1], [2], [3], [8], [8]])
        self.assertEqual(cat['left_cat_bitsets'][0][0][0], 0b1010)
        self.assertEqual(cat['leaf'][0][-6:], [2, 1, 2, 1, 2, 2])
        self.assertEqual(cat['prediction'][-1], cat['prediction'][-2])
        self.assertGreater(cat['prediction'][-5], cat['prediction'][-6])

    def test_exported_estimators_use_training_transform_and_effective_nodes(self):
        from io import BytesIO

        import joblib
        import numpy as np
        from sklearn import ensemble

        self.assertEqual(set(self.joblibs), {(key, 'seed_17') for key in self.records})
        data = np.asarray(synthetic())
        for name in NAMES:
            inputs, out = self.case(name, 'seed_17')
            raw = self.joblibs['MLTrainer:regressor:' + name, 'seed_17']
            model = joblib.load(BytesIO(raw))
            self.assertIs(type(model), getattr(ensemble, name + 'Regressor'))
            self.assertEqual(model.random_state, inputs['parameters']['ml_params']['random_state'])
            self.assertAlmostEqual(out['mean'], data[:48].mean())
            self.assertAlmostEqual(out['scale'], data[:48].std())
            normalized = (data - out['mean']) / out['scale']
            design = np.lib.stride_tricks.sliding_window_view(normalized, 5)[:, :4]
            np.testing.assert_allclose(model.predict(design), out['prediction'])
            for k, nodes in enumerate(out['nodes']):
                for row, x in enumerate(design):
                    if name != 'HistGradientBoosting':
                        x = x.astype(np.float32).astype(float)
                    node = 0
                    while nodes[node]['left'] != -1:
                        split = nodes[node]
                        side = 'left' if x[split['feature']] <= out['threshold'][k][node] else 'right'
                        node = split[side]
                    self.assertEqual(node, out['leaf'][k][row])
                    self.assertEqual(out['tree_prediction'][k][row], out['node_value'][k][node])

    def test_test_tail_does_not_change_training_or_validation(self):
        from ensemble import generate

        values = synthetic()
        values[56:] = [x + 100 for x in values[56:]]
        changed = generate(values)
        for name in NAMES:
            _, baseline = self.case(name, 'seed_17')
            out = changed['MLTrainer:regressor:' + name]['seed_17']['outputs']
            for key in ('mean', 'scale', 'node_value', 'threshold', 'nodes', 'validation_mae', 'validation_rmse'):
                self.assertEqual(out[key], baseline[key])
            self.assertEqual(out['prediction'][:53], baseline['prediction'][:53])
            self.assertGreater(out['test_mae'], 90)

    def test_boosting_score_history_includes_only_fitted_rounds(self):
        import numpy as np

        for name in BOOSTERS:
            inputs, out = self.case(name, 'weighted')
            y = np.asarray(inputs['labels'])
            stages = np.asarray(out['staged'])
            mse = np.average((stages[:, :len(y)] - y) ** 2, weights=inputs['sample_weight'], axis=1)
            if name == 'GradientBoosting':
                np.testing.assert_allclose(out['train_score'], mse)
                self.assertEqual(out['splitter_seed'], np.random.RandomState(81).randint(2**31 - 1, size=3).tolist())
            else:
                initial = np.average((out['initial'] - y) ** 2, weights=inputs['sample_weight'])
                np.testing.assert_allclose(out['train_score'], -0.5 * np.r_[initial, mse])
                val = np.asarray(inputs['validation_labels'])
                # 验证点 0、4 分别落在阈值两侧；分数含基线轮。
                valid = np.vstack((np.full(2, out['initial']), stages[:, [0, 3]]))
                np.testing.assert_allclose(out['validation_score'], -0.5 * ((valid - val) ** 2).mean(axis=1))
                self.assertEqual(out['bin_seed'], np.random.RandomState(81).randint(2**32 - 1, dtype='u8'))
                self.assertEqual(out['missing_bin'], 8)
                self.assertEqual(out['nodes'][0][0]['bin_threshold'], 1)
                _, disabled = self.case(name, 'seed_17')
                self.assertNotIn('validation_score', disabled)
                self.assertNotIn('train_score', disabled)

    def test_chronological_fit_and_joblib_predictions(self):
        import numpy as np
        from sklearn import ensemble

        data = np.asarray(synthetic())
        normalized = (data - data[:48].mean()) / data[:48].std()
        rows = np.lib.stride_tricks.sliding_window_view(normalized, 5)
        for name in NAMES:
            for seed in (17, 31, 47, 73, 101):
                with self.subTest(name=name, seed=seed):
                    inputs, out = self.case(name, f'seed_{seed}')
                    params = inputs['parameters']['ml_params']
                    self.assertEqual(params['random_state'], seed)
                    self.assertEqual(inputs['values'], data.tolist())
                    np.testing.assert_allclose(out['design'], rows[:44, :4])
                    np.testing.assert_allclose(out['labels'], normalized[4:48])
                    estimator = getattr(ensemble, name + 'Regressor')(**params)
                    estimator.fit(rows[:44, :4], normalized[4:48])
                    expected = estimator.predict(rows[:, :4])
                    np.testing.assert_allclose(out['prediction'], expected)
                    self.assertEqual(out['reloaded_prediction'], out['prediction'])
                    actual = expected[44:] * data[:48].std() + data[:48].mean()
                    np.testing.assert_allclose(out['holdout'], actual)
                    for split, start in [('validation', 0), ('test', 8)]:
                        errors = actual[start:start+8] - data[48+start:56+start]
                        self.assertAlmostEqual(out[split + '_mae'], abs(errors).mean(), places=6)
                        self.assertAlmostEqual(out[split + '_rmse'], math.sqrt((errors**2).mean()), places=6)
