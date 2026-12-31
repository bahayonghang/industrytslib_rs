"""从合成历史独立复核 #18 的任务分派、递推与训练。"""

import json
import math
import unittest
from importlib.util import find_spec

from samples import synthetic


FORECAST = 'time_series:forecasting:Forecasting_LSTM'
LINEAR = 'time_series:forecasting:Linear'
VANILLA = 'time_series:soft_sensor:VanillaLSTM'
GRU = 'time_series:soft_sensor:GRU'


def _unroll(identity, data, *, train=False, warm=False):
    """逐门独立核算；GRU 的隐侧候选偏置也受重置门控制。"""
    import torch

    cfg = data['config']
    w = {name: torch.tensor(value) for name, value in data['weights'].items()}
    x = torch.tensor(data['x'])
    if identity == FORECAST:
        x = x.transpose(1, 2)
    gru = identity == GRU
    prefix = 'gru.' if gru else 'lstm.'
    state = data['warm_state' if warm else 'initial_state']
    h, c = [], []
    n = 0
    masks = data['dropout_masks'] if train else {}
    for layer in range(cfg.get('num_layers', cfg.get('e_layers'))):
        parts = []
        for reverse in range(2 if cfg.get('bidirectional') else 1):
            suffix = f'_l{layer}' + ('_reverse' if reverse else '')
            hidden = torch.tensor(state['hidden'][n])
            if not gru:
                cell = torch.tensor(state['cell'][n])
            steps = []
            for row in (x.flip(1) if reverse else x).unbind(1):
                a = row @ w[prefix + 'weight_ih' + suffix].T + w[prefix + 'bias_ih' + suffix]
                b = hidden @ w[prefix + 'weight_hh' + suffix].T + w[prefix + 'bias_hh' + suffix]
                if gru:
                    ir, iz, inn = a.chunk(3, -1)
                    hr, hz, hn = b.chunk(3, -1)
                    reset, update = (ir + hr).sigmoid(), (iz + hz).sigmoid()
                    candidate = (inn + reset * hn).tanh()
                    hidden = (1 - update) * candidate + update * hidden
                else:
                    i, f, g, o = (a + b).chunk(4, -1)
                    cell = f.sigmoid() * cell + i.sigmoid() * g.tanh()
                    hidden = o.sigmoid() * cell.tanh()
                steps.append(hidden)
            parts.append(torch.stack(steps[::-1] if reverse else steps, 1))
            h.append(hidden)
            if not gru:
                c.append(cell)
            n += 1
        x = torch.cat(parts, -1)
        if layer == 0 and 'interlayer' in masks:
            x = x * torch.tensor(masks['interlayer']) / 0.75
    result = {'sequence': x, 'hidden': torch.stack(h)}
    if c:
        result['cell'] = torch.stack(c)
    if not warm:
        if identity == FORECAST:
            result['prediction'] = x.transpose(1, 2)
        else:
            if 'readout' in masks:
                x = x * torch.tensor(masks['readout']) / 0.75
            head = 'fc.' if gru else 'head.'
            result['prediction'] = x[:, -1] @ w[head + 'weight'].T + w[head + 'bias']
    return result


@unittest.skipUnless(find_spec('industrytslib'), '需要固定的 4.0.1 环境')
class RecurrentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from recurrent import generate

        cls.cases = generate(synthetic())

    def test_task_dispatch_and_projection(self):
        import torch
        from recurrent import TASKS

        for identity in (FORECAST, LINEAR):
            cases = self.cases[identity]
            self.assertEqual(set(TASKS[identity].values()), {
                'long_term_forecast', 'short_term_forecast', 'classification', 'imputation', 'anomaly_detection',
            })
            for branch, case in cases.items():
                self.assertEqual(TASKS[identity][branch], case['inputs']['config']['task_name'])
            for task in ('classification', 'imputation', 'anomaly_detection', 'long_term_forecast'):
                with self.subTest(identity=identity, task=task):
                    data = cases[task]['inputs']
                    result = cases[task]['outputs']
                    x, weights = torch.tensor(data['x']), data['weights']
                    if task == 'imputation':
                        mask = torch.tensor(data['mask'])
                        x = x.masked_fill(~mask, 0)
                        self.assertEqual(result['prediction'], result['opposite_mask_prediction'])
                    if identity == LINEAR:
                        z = x.transpose(1, 2) @ torch.tensor(weights['Linear.weight']).T
                        encoded = (z + torch.tensor(weights['Linear.bias'])).transpose(1, 2)
                    else:
                        encoded = _unroll(identity, dict(data, x=x.tolist()))['prediction']
                    expected = encoded
                    if task == 'classification':
                        expected = encoded.flatten(1) @ torch.tensor(weights['projection.weight']).T
                        expected += torch.tensor(weights['projection.bias'])
                        self.assertEqual(result['classes'], expected.argmax(1).tolist())
                    torch.testing.assert_close(torch.tensor(result['prediction']), expected)
                    self.assertEqual(result['prediction'], result['restored_output'])

    def test_finite_reproducible_contract(self):
        from recurrent import generate, OUTPUTS

        self.assertEqual(json.loads(json.dumps(self.cases, allow_nan=False)), generate(synthetic()))
        for identity, branches in self.cases.items():
            self.assertEqual(set(OUTPUTS[identity]), {k for b in branches.values() for k in b['outputs']})

    def test_training_checkpoints_and_holdout(self):
        import torch
        from recurrent import generate

        original = synthetic()
        changed = generate(original[:56] + [100.0] * 8)
        for identity in (FORECAST, LINEAR, VANILLA, GRU):
            for seed in (401, 402, 403):
                with self.subTest(identity=identity, seed=seed):
                    branch = f'train_{seed}'
                    case = self.cases[identity][branch]
                    data, out = case['inputs'], case['outputs']
                    perturbed = changed[identity][branch]['outputs']
                    self.assertEqual(out['epoch_weights'], perturbed['epoch_weights'])
                    self.assertEqual(out['validation_rmse'], perturbed['validation_rmse'])
                    self.assertEqual(out['selected_epoch'], 1 + out['validation_rmse'].index(min(out['validation_rmse'])))
                    self.assertEqual(out['test_prediction'], out['reloaded_prediction'])
                    self.assertNotEqual(out['test_rmse'], perturbed['test_rmse'])
                    self.assertEqual(out['incompatible_checkpoint'], 'RuntimeError')
                    self.assertEqual(data['target_starts']['test'], list(range(56, 63)))
                    error = [a - b for a, b in zip(out['test_prediction'], original[56:63], strict=True)]
                    self.assertAlmostEqual(out['test_rmse'], math.sqrt(sum(e * e for e in error) / 7))
                    self.assertAlmostEqual(out['test_mae'], sum(map(abs, error)) / 7)
                    y = torch.tensor(out['first_prediction'])
                    target = torch.tensor(out['first_target'])
                    torch.testing.assert_close((y - target).square().mean(), torch.tensor(out['batch_losses'][0]))
                    for name, weight in data['weights'].items():
                        grad = torch.tensor(out['gradients'][name])
                        expected = torch.tensor(weight) - data['optimizer']['lr'] * grad
                        torch.testing.assert_close(expected, torch.tensor(out['updated_weights'][name]))
                    if identity == LINEAR:
                        self.assertEqual(data['weights']['Linear.weight'], [[torch.tensor(0.2).item()] * 5] * 2)
                        expected = (y - target).sum((0, 2)) * (2 / y.numel())
                        torch.testing.assert_close(expected, torch.tensor(out['gradients']['Linear.bias']))
                    else:
                        replay = dict(data, x=out['first_x'], dropout_masks=data['dropout_masks'][0])
                        torch.testing.assert_close(y, _unroll(identity, replay, train=True)['prediction'])

    def test_gates_states_and_dropout(self):
        import torch

        for identity in (FORECAST, VANILLA, GRU):
            for branch in ('layer', 'stacked', 'bidirectional') if identity == GRU else ('layer', 'stacked'):
                with self.subTest(identity=identity, branch=branch):
                    case = self.cases[identity][branch]
                    data, outputs = case['inputs'], case['outputs']
                    masks = data['dropout_masks']
                    self.assertEqual('interlayer' in masks, branch != 'layer')
                    self.assertEqual('readout' in masks, identity == GRU)
                    for mask in masks.values():
                        self.assertEqual(set(torch.tensor(mask).flatten().tolist()), {False, True})
                    for mode in ('eval', 'train', 'warm'):
                        expected = _unroll(identity, data, train=mode == 'train', warm=mode == 'warm')
                        for key, tensor in expected.items():
                            torch.testing.assert_close(tensor, torch.tensor(outputs[f'{mode}_{key}']),
                                                       atol=2e-7, rtol=2e-6)
                    self.assertNotEqual(outputs['warm_sequence'], outputs['eval_sequence'])
                    self.assertEqual(outputs['train_prediction'] == outputs['eval_prediction'], not masks)

    def test_task_guard_and_variable_order(self):
        import torch

        forecast = self.cases[FORECAST]['axis']
        self.assertEqual(forecast['inputs']['name'], 'Forecasting_LSTM')
        self.assertEqual(forecast['outputs']['implementation'], 'LSTM')
        sensor = self.cases[VANILLA]['axis']
        self.assertEqual(sensor['inputs']['name'], 'LSTM')
        self.assertEqual(sensor['outputs']['implementation'], 'VanillaLSTM')
        self.assertEqual(sensor['outputs']['wrong_call_error'], 'TypeError')
        for identity in (FORECAST, LINEAR, VANILLA, GRU):
            with self.subTest(identity=identity):
                case = self.cases[identity]['axis']
                x, y = case['inputs'], case['outputs']
                self.assertEqual(y['resolved_id'], identity)
                self.assertFalse(y['wrong_task_allowed'])
                self.assertEqual(x['x'], forecast['inputs']['x'])
                self.assertEqual(torch.tensor(x['x']).shape, (2, 5, 3))
                expected = torch.tensor(y['prediction'])
                torch.testing.assert_close(expected, torch.tensor(y['single_predictions']))
                self.assertFalse(torch.allclose(expected, torch.tensor(y['time_permuted_prediction'])))
                permuted = torch.tensor(y['permuted_prediction'])
                if identity in (FORECAST, LINEAR):
                    self.assertEqual(expected.shape, (2, 2, 3))
                    aligned = expected[:, :, x['permutation']]
                    if identity == FORECAST:
                        self.assertFalse(torch.allclose(aligned, permuted))
                    else:
                        torch.testing.assert_close(aligned, permuted)
                        weights = x['weights']
                        projected = torch.tensor(x['x']).transpose(1, 2) @ torch.tensor(weights['Linear.weight']).T
                        projected += torch.tensor(weights['Linear.bias'])
                        torch.testing.assert_close(expected, projected.transpose(1, 2))
                else:
                    self.assertEqual(expected.shape, (2, 1))
                    self.assertFalse(torch.allclose(expected, permuted))


if __name__ == '__main__':
    unittest.main()
