"""仅在固定上游环境执行，公开核验不依赖私库。"""

import importlib.util
import json
import math
import unittest

from samples import synthetic


@unittest.skipUnless(importlib.util.find_spec('industrytslib'), '需要固定的 4.0.1 参考环境')
class RegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import regression
        cls.records, cls.archives = regression.generate_synthetic_with_joblibs()

    def test_minimum_norm_keeps_horizon_and_channel_order(self):
        import numpy as np

        case = self.records['MLTrainer:regressor:LinearRegression']['rank_deficient']
        data, out = case['inputs'], case['outputs']
        raw = np.array(synthetic())
        z = (raw - raw[:48].mean()) / raw[:48].std()
        h = data['history']
        design = np.array(out['design'])
        self.assertEqual(out['rank'], h)
        np.testing.assert_allclose(design[0], np.column_stack((z[:h], 2*z[:h], np.full(h, 7))).ravel())
        np.testing.assert_allclose(out['labels'][0], [z[h], 2*z[h], z[h+1], 2*z[h+1]])
        coefficients = np.array(out['coefficients'])
        np.testing.assert_allclose(coefficients[:, 1::3], 2 * coefficients[:, ::3], atol=1e-12)
        np.testing.assert_allclose(coefficients[:, 2::3], 0, atol=1e-12)
        # 独立地只取每步第一列，普通满秩最小二乘应给出相同原单位预测。
        rows = np.column_stack((np.ones(len(design)), design[:, ::3]))
        weights = np.linalg.lstsq(rows, np.array(out['labels']), rcond=None)[0]
        np.testing.assert_allclose(out['intercept'], weights[0], atol=1e-12)
        pred = np.r_[1, z[56-h:56]] @ weights
        expected = pred * raw[:48].std() + raw[:48].mean() * np.array([1, 2, 1, 2])
        np.testing.assert_allclose(out['test_prediction'][0], expected)

    def test_cv_fold_losses_and_full_training_refit(self):
        import numpy as np

        for name in ('Lasso', 'ElasticNet'):
            cases = self.records['MLTrainer:regressor:' + name]
            for branch in ('default_kfold', 'expanding'):
                with self.subTest(name=name, branch=branch):
                    out = cases[branch]['outputs']
                    folds = out['folds']
                    if branch == 'default_kfold':
                        self.assertEqual(len(folds), 5)
                        self.assertEqual(folds[0]['validation'], list(range(8)))
                        self.assertIn(35, folds[0]['train'])
                    else:
                        self.assertEqual([f['validation'][0] for f in folds], [21, 26, 31])
                        for f in folds:
                            self.assertEqual(f['train'], list(range(f['validation'][0] - 1)))
                    losses = np.asarray(out['mse_path'])
                    ratio, step = np.unravel_index(losses.mean(axis=-1).argmin(), losses.shape[:2])
                    self.assertEqual(out['alpha'], out['alphas'][step])
                    self.assertEqual(out['l1_ratio'], out['ratios'][ratio])
                    # 独立检查重拟合解满足全量训练集 KKT，不能复用最后一折的系数。
                    x, y = np.array(out['design']), np.array(out['labels'])
                    w = np.array(out['coefficients'])
                    residual = x @ w + out['intercept'] - y
                    self.assertAlmostEqual(residual.mean(), 0, places=9)
                    grad = x.T @ residual / len(y) + out['alpha'] * (1-out['l1_ratio']) * w
                    penalty = out['alpha'] * out['l1_ratio']
                    active = w != 0
                    np.testing.assert_allclose(grad[active], -penalty * np.sign(w[active]), atol=1e-7)
                    if branch == 'expanding':
                        self.assertTrue(active.any() and (~active).any())
                        self.assertLessEqual(abs(grad[~active]).max(), penalty + 1e-7)
                    np.testing.assert_allclose(out['coefficient_path'][ratio][step], w, atol=1e-6)
                    # 首个时间折最强惩罚应收缩至纯截距。
                    if branch == 'expanding':
                        f = folds[0]
                        error = y[f['validation']] - y[f['train']].mean()
                        self.assertAlmostEqual(losses[-1, 0, 0], np.mean(error**2))
            self.assertNotEqual(cases['default_kfold']['outputs']['mse_path'],
                                cases['expanding']['outputs']['mse_path'])

    def test_equal_distances_choose_specific_rows_and_ignore_nonzero_neighbors(self):
        import numpy as np

        out = self.records['MLTrainer:regressor:KNeighbors']['ties']['outputs']
        self.assertEqual(out['indices'], [[1, 0, 2], [5, 2, 1], [6, 2, 1]])
        self.assertEqual(out['distances'][0], [0, 0, 1])
        self.assertEqual(out['prediction'][0], [3, 12])
        np.testing.assert_allclose(out['prediction'][2], [(40*6+9*3+5*2)/11, (23*6+4*2)/11])

    def test_rbf_support_vectors_and_epsilon_tube(self):
        import numpy as np

        cases = self.records['MLTrainer:regressor:SVR']
        case = cases['rbf']
        params = case['inputs']['parameters']['ml_params']
        out = case['outputs']
        x, y = np.array(out['design']), np.array(out['labels'])
        gamma = 1 / (x.shape[1] * x.var())
        self.assertAlmostEqual(out['gamma'], gamma)
        sv = x[out['support']]
        np.testing.assert_array_equal(sv, out['support_vectors'])
        kernel = np.exp(-gamma * ((x[:, None] - sv)**2).sum(axis=2))
        dual = np.array(out['dual_coefficients'])[0]
        residual = y - (kernel @ dual + out['intercept'][0])
        self.assertGreater(np.count_nonzero(abs(residual) < params['epsilon'] - 1e-5), 5)
        self.assertGreater(np.count_nonzero(abs(residual) > params['epsilon'] + 1e-5), 5)
        self.assertAlmostEqual(dual.sum(), 0)
        np.testing.assert_allclose(np.maximum(abs(residual) - params['epsilon'], 0),
                                   out['epsilon_loss'], atol=1e-10)
        self.assertEqual(cases['multi_target']['outputs']['error'], 'ValueError')

    def test_pls_medians_center_scale_grid_and_portable_mapping(self):
        import numpy as np

        case = self.records['direct:external:pls']['control_summary']
        data, out = case['inputs'], case['outputs']
        x = np.array(out['summary'], dtype=np.float32)
        x[np.array(data['missing'])] = np.nan
        n = 48 - data['history']
        self.assertTrue(np.isnan(x[:n, -1]).all())
        self.assertEqual(out['medians'][-1], 0)
        np.testing.assert_array_equal(np.nanmedian(x[:n, :-1], axis=0), out['medians'][:-1])
        self.assertTrue(np.any(np.nanmedian(x[:, :-1], axis=0) != out['medians'][:-1]))
        x = np.where(np.isnan(x), np.array(out['medians'], dtype=np.float32), x)
        np.testing.assert_allclose(x[:n].astype(float).mean(axis=0), out['x_mean'], atol=1e-12)
        std = x[:n].astype(float).std(ddof=1, axis=0)
        np.testing.assert_allclose(np.where(std == 0, 1, std), out['x_std'], atol=1e-12)
        self.assertEqual(out['candidates'], [2, 5, 10, 20])
        val = np.array(synthetic()[48:56])
        errors = np.array(out['candidate_validation_prediction']) - val
        scores = np.sqrt((errors**2).mean(axis=1))
        np.testing.assert_allclose(scores, out['candidate_rmse'])
        self.assertGreater(np.ptp(scores), 1e-3)
        self.assertEqual(out['components'], out['candidates'][scores.argmin()])
        np.testing.assert_allclose(out['validation_prediction'], val + errors[scores.argmin()])
        np.testing.assert_allclose(out['portable_prediction'], out['test_prediction'], atol=1e-10, rtol=1e-10)

    def test_exported_joblibs_replay_the_right_model_and_column_layout(self):
        import io

        import joblib
        import numpy as np

        expected = {(name, branch) for name, cases in self.records.items()
                    for branch, case in cases.items() if 'error' not in case['outputs']}
        self.assertEqual(self.archives.keys(), expected)
        for (name, branch), content in self.archives.items():
            with self.subTest(name=name, branch=branch):
                model = joblib.load(io.BytesIO(content))
                case = self.records[name][branch]
                data, out = case['inputs'], case['outputs']
                if name == 'direct:external:pls':
                    x = np.array(out['summary'], dtype=np.float32)
                    x[np.array(data['missing'])] = np.nan
                    np.testing.assert_allclose(model.predict(x[-8:]), out['portable_prediction'], atol=1e-10)
                elif branch == 'ties':
                    np.testing.assert_array_equal(model.predict(data['queries']), out['prediction'])
                else:
                    raw = np.asarray(synthetic())
                    mean = raw[:48].mean() if data['standardize'] else 0.0
                    scale = raw[:48].std() if data['standardize'] else 1.0
                    z = (raw - mean) / scale
                    h = data['history']
                    if data['parameters']['pred_len'] == 2:
                        features = np.column_stack((z, 2*z, np.full(len(z), 7)))
                        rows = np.array([features[i-h:i].ravel() for i in range(56, 63)])
                        prediction = model.predict(rows) * scale + mean * np.array([1, 2, 1, 2])
                    else:
                        rows = np.array([z[i-h:i] for i in range(56, 64)])
                        prediction = model.predict(rows) * scale + mean
                    np.testing.assert_allclose(prediction, out['test_prediction'], atol=1e-10)

    def test_test_segment_cannot_change_training_or_selection(self):
        from regression import SYNTHETIC_ONLY, generate

        changed = generate(synthetic()[:56] + [1000.0 + i for i in range(8)])
        for name, cases in self.records.items():
            for branch, case in cases.items():
                out = case['outputs']
                if branch in SYNTHETIC_ONLY.get(name, ()):
                    self.assertEqual(case, changed[name][branch])
                    continue
                with self.subTest(name=name, branch=branch):
                    other = changed[name][branch]['outputs']
                    for key in ('validation_prediction', 'mean', 'scale', 'coefficients', 'medians',
                                'components', 'candidate_rmse', 'alpha', 'l1_ratio', 'support', 'mse_path'):
                        if key in out:
                            self.assertEqual(out[key], other[key])
                    self.assertNotEqual(out['test_metrics'], other['test_metrics'])

    def test_finite_replay_reloaded_predictions_and_metrics(self):
        from regression import OUTPUTS

        json.dumps(self.records, allow_nan=False)
        self.assertEqual(self.records.keys(), OUTPUTS.keys())
        for name, cases in self.records.items():
            fields = set()
            for branch, case in cases.items():
                out = case['outputs']
                fields.update(out)
                with self.subTest(name=name, branch=branch):
                    if 'error' in out:
                        self.assertEqual(out['error'], 'ValueError')
                    elif 'test_prediction' in out:
                        self.assertEqual(out['test_prediction'], out['reloaded_prediction'])
                        self.assertEqual(out['seed_validation_metrics'], [out['validation_metrics']] * 3)
                        self.assertNotEqual(out['batch_validation_prediction'], out['validation_prediction'])
                        if isinstance(out['test_prediction'][0], float):
                            errors = [p - y for p, y in zip(out['test_prediction'], synthetic()[56:], strict=True)]
                            self.assertAlmostEqual(out['test_metrics']['mae'], sum(map(abs, errors)) / 8)
                            self.assertAlmostEqual(out['test_metrics']['rmse'], math.sqrt(sum(e*e for e in errors) / 8))
                    else:
                        self.assertEqual(out['prediction'], out['reloaded_prediction'])
            self.assertEqual(fields, OUTPUTS[name].keys())
