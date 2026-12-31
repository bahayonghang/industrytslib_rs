"""仅合成样本，独立核对三种注意力模型的对照。"""

import importlib.util
import json
import math
from io import BytesIO
import unittest

import samples


@unittest.skipUnless(importlib.util.find_spec('industrytslib'), '需要固定的 4.0.1 参考环境')
class AttentionReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import attention

        cls.records = attention.generate(samples.synthetic())

    def test_future_isolation_at_trainer_boundary(self):
        for name in ('Transformer', 'iTransformer', 'PatchTST'):
            with self.subTest(model=name):
                branch = self.records['time_series:forecasting:' + name]['long_401']
                x, y = branch['inputs'], branch['outputs']
                self.assertEqual(y['baseline'], y['changed_future'])
                self.assertNotEqual(y['baseline'], y['swapped_channels'])
                self.assertEqual(y['decoder_input'][0][:3], x['probe']['y'][0][:3])
                self.assertEqual(y['decoder_input'][0][3:], [[0.0, 0.0]] * 4)
                if name == 'Transformer':
                    self.assertNotEqual(y['baseline'], y['changed_prefix'])
                    self.assertNotEqual(y['baseline'], y['unsafe_decoder'])
                else:
                    self.assertEqual(y['baseline'], y['changed_prefix'])
                    self.assertEqual(y['baseline'], y['unsafe_decoder'])
                if name == 'PatchTST':
                    self.assertEqual(y['baseline'], y['changed_marks'])
                else:
                    self.assertNotEqual(y['baseline'], y['changed_marks'])

    def test_training_and_reload_are_independent_by_task(self):
        from attention import OUTPUTS, TASKS

        self.assertEqual(json.loads(json.dumps(self.records, allow_nan=False)), self.records)
        for identity, branches in self.records.items():
            self.assertEqual(set(branches), set(TASKS[identity]))
            self.assertEqual(set(OUTPUTS[identity]), set().union(*(b['outputs'] for b in branches.values())))
            for task in ('long_term_forecast', 'short_term_forecast', 'classification',
                         'imputation', 'anomaly_detection'):
                cases = [b for k, b in branches.items() if TASKS[identity][k] == task]
                self.assertEqual({b['inputs']['seed'] for b in cases}, {401, 402, 403})
                for case in cases:
                    x, y = case['inputs'], case['outputs']
                    with self.subTest(model=identity, task=task, seed=x['seed']):
                        self.assertEqual(y['test_prediction'], y['reloaded_prediction'])
                        self.assertEqual(y['best_epoch'], y['validation_loss'].index(min(y['validation_loss'])) + 1)
                        self.assertEqual(len(y['batch_losses']), 2)
                        self.assertEqual(len(y['batch_losses'][0]), math.ceil(len(x['train']) / x['batch_size']))
                        self.assertNotEqual(y['epoch_weights'], y['updated_weights'])
                        self.assertNotEqual(y['updated_weights'], x['weights'])
                        self.assertEqual(set(y['gradients']) | set(y['unused']), set(x['weights']))
                        for key in ('encoder.attn_layers.0', 'encoder.attn_layers.1'):
                            grad = y['layer_gradients'][key]
                            self.assertGreater(max(abs(v) for row in grad for t in row for v in t), 0)
                        for key in y['gradients']:
                            if key.endswith('.bias'):
                                initial = x['weights'][key][0]
                                expected = initial - x['lr'] * y['gradients'][key][0]
                                self.assertAlmostEqual(y['updated_weights'][key][0], expected, places=6)
                        if task.endswith('forecast'):
                            raw = samples.synthetic()[56:]
                            predicted = [row[-1] for seq in y['test_raw'] for row in seq]
                            errors = [a - b for a, b in zip(predicted, raw, strict=True)]
                            self.assertAlmostEqual(y['metrics']['mae'], sum(map(abs, errors)) / 8, places=5)
                            self.assertAlmostEqual(y['metrics']['rmse'], math.sqrt(sum(e*e for e in errors) / 8), places=5)
                        if task == 'classification':
                            self.assertEqual(sum(map(sum, y['confusion'])), len(x['test']))
                        if task == 'imputation':
                            errors = [abs(p - t) for seq, window in zip(y['test_raw'], x['test'], strict=True)
                                      for row, target, visible in zip(seq, window['raw'], window['mask'], strict=True)
                                      for p, t, valid in zip(row, target, visible, strict=True) if not valid]
                            self.assertAlmostEqual(y['metrics']['mae'], sum(errors) / len(errors), places=5)
                        if task == 'anomaly_detection':
                            self.assertEqual(y['alarms'], [s > y['threshold'] for s in y['scores']])
                            self.assertEqual(y['metrics']['recall'], sum(y['alarms'][4:6]) / 2)
                        if identity.endswith(':PatchTST'):
                            self.assertEqual(y['epoch_buffers']['encoder.norm.1.num_batches_tracked'],
                                             len(y['batch_losses'][0]))
                        if identity.endswith(':iTransformer') and task == 'short_term_forecast':
                            self.assertEqual(sorted(y['unused']), ['output_proj.bias', 'output_proj.weight'])
                        if task == 'long_term_forecast':
                            self.assertTrue(any('0' in m['bits'] and '1' in m['bits'] for m in x['dropout_masks']))
                            self.assertEqual(y['layer_gradients'].keys(), y['layers'].keys())

    def test_decoder_causal_attention_is_not_a_raw_input_guard(self):
        out = self.records['time_series:forecasting:Transformer']['long_401']['outputs']
        for i in range(2):
            name = f'decoder.layers.{i}'
            for head in out['attention_probabilities'][name + '.self_attention'][0]:
                for t, row in enumerate(head):
                    self.assertAlmostEqual(sum(row), 1, places=6)
                    self.assertTrue(all(p > 0 for p in row[:t + 1]))
                    self.assertEqual(row[t + 1:], [0] * (6 - t))
                    self.assertEqual(out['causal_mask'][0][0][t], [j > t for j in range(7)])
            self.assertTrue(all(v > 0 for v in out['attention_probabilities'][name + '.cross_attention'][0][0][0]))
            self.assertGreater(max(abs(v) for seq in out['layer_gradients'][name] for row in seq for v in row), 0)
        self.assertEqual(out['baseline'][0][:-1], out['last_decoder_mark'][0][:-1])
        self.assertNotEqual(out['baseline'][0][-1], out['last_decoder_mark'][0][-1])
        self.assertNotEqual(out['baseline'][0][0], out['last_decoder_value'][0][0])
        self.assertEqual(out['baseline'][0], out['full_decoder'][0][-4:])

    def test_normalization_token_order_and_channel_independence(self):
        for name in ('iTransformer', 'PatchTST'):
            branch = self.records['time_series:forecasting:' + name]['long_401']
            x, y = branch['inputs']['probe'], branch['outputs']
            for c in range(2):
                column = [row[c] for row in x['x'][0]]
                mean = sum(column) / 8
                scale = math.sqrt(sum((v - mean)**2 for v in column) / 8 + 1e-5)
                normalized = [(v - mean) / scale for v in column]
                for t, expected in enumerate(normalized):
                    self.assertAlmostEqual(y['normalized'][0][t][c], expected, places=5)
                for t, row in enumerate(y['baseline'][0]):
                    self.assertAlmostEqual(row[c], y['projected'][0][t][c] * scale + mean, places=5)
                    self.assertAlmostEqual(row[c], y['swapped_channels'][0][t][1-c], places=5)
            before = [r[1] for r in y['baseline'][0]]
            after = [r[1] for r in y['changed_channel'][0]]
            if name == 'iTransformer':
                self.assertNotEqual(before, after)
                self.assertNotEqual(y['baseline'], y['without_marks'])
                self.assertEqual(y['tokens'][0][:2], [list(col) for col in zip(*y['normalized'][0])])
                self.assertEqual(y['tokens'][0][2:], [list(col) for col in zip(*x['xm'][0])])
                self.assertEqual(len(y['projected'][0][0]), 7)
            else:
                self.assertEqual(before, after)
                self.assertEqual(y['baseline'], y['without_marks'])

    def test_patch_tail_stride_and_variable_history(self):
        y = self.records['time_series:forecasting:PatchTST']['long_401']['outputs']
        col = [r[0] for r in y['normalized'][0]]
        self.assertEqual(y['patches'][0], [col[:4], col[3:7], col[6:] + [col[-1]] * 2])
        self.assertEqual(y['short_patches'][0][-1], [y['short_patches'][0][-1][0]] * 4)
        self.assertEqual(y['stride_patches'][0], [col[:4], col[4:], [col[-1]] * 4])
        for key in ('changed_tail', 'zero_padding', 'short_history', 'changed_stride'):
            self.assertEqual(len(y[key][0]), 4)
            self.assertNotEqual(y['baseline'], y[key])
        self.assertEqual(y['incompatible_length'], 'head_width_mismatch')

    def test_input_gradients_and_original_weight_format(self):
        import torch
        from attention import legacy_checkpoint

        for identity, branches in self.records.items():
            for key in ('long_401', 'short_401', 'anomaly_401', 'classification_401', 'imputation_401'):
                x, y = branches[key]['inputs'], branches[key]['outputs']
                checkpoint = torch.load(BytesIO(legacy_checkpoint(x)), weights_only=True)
                self.assertEqual(set(checkpoint), x['weights'].keys() | x['buffers'].keys() | x['positions'].keys())
                for name, values in x['weights'].items():
                    self.assertEqual(checkpoint[name].tolist(), values)
                broken = ((identity.endswith(':PatchTST') and key != 'imputation_401') or
                          (identity.endswith(':iTransformer') and key == 'anomaly_401'))
                if broken:
                    self.assertEqual(y['input_backward'], {'leaf': 'inplace_version', 'nonleaf': 'inplace_version'})
                    gradient = y['diagnostic_input_gradient']
                else:
                    self.assertEqual(y['input_backward'], {'leaf': 'ok'})
                    gradient = y['input_gradient']
                self.assertGreater(max(abs(v) for seq in gradient for row in seq for v in row), 0)

    def test_masks_are_applied_at_the_correct_stage(self):
        for identity, branches in self.records.items():
            for key, consumer in (('classification_401', ':Transformer'), ('imputation_401', ':PatchTST')):
                y = branches[key]['outputs']
                self.assertEqual(y['masked_baseline'], y['hidden_changed'])
                self.assertNotEqual(y['masked_baseline'], y['exposed_hidden'])
                if identity.endswith(consumer):
                    self.assertNotEqual(y['masked_baseline'], y['all_visible_mask'])
                else:
                    self.assertEqual(y['masked_baseline'], y['all_visible_mask'])
            self.assertEqual(branches['long_401']['outputs']['unsupported_task'], 'ValueError')

    def test_test_fold_cannot_select_epoch_or_change_previous_predictions(self):
        from attention import generate

        values = samples.synthetic()
        values[-1] += 100
        changed = generate(values)
        for identity, branches in self.records.items():
            for branch in ('long_401', 'short_401'):
                a = branches[branch]
                b = changed[identity][branch]
                self.assertEqual(a['inputs']['dropout_masks'], b['inputs']['dropout_masks'])
                for key in ('mean', 'scale', 'validation_loss', 'best_epoch', 'test_prediction'):
                    self.assertEqual(a['outputs'][key], b['outputs'][key])
                self.assertGreater(b['outputs']['metrics']['mae'], a['outputs']['metrics']['mae'])
