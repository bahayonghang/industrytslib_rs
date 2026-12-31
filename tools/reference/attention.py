"""三种 4.0.1 注意力骨干的 CPU 参考。模块导入不要求私库。"""

from types import SimpleNamespace


_NAMES = ('Transformer', 'iTransformer', 'PatchTST')
_PREFIX = 'time_series:forecasting:'
_SEEDS = (401, 402, 403)
_TASKS = {'long': 'long_term_forecast', 'short': 'short_term_forecast', 'classification': 'classification',
          'imputation': 'imputation', 'anomaly': 'anomaly_detection'}
TASKS = {_PREFIX + name: {f'{branch}_{seed}': task for branch, task in _TASKS.items()
                         for seed in _SEEDS} for name in _NAMES}
_COMMON = {
    'baseline': 'tensor', 'decoder_input': 'normalized', 'changed_future': 'tensor',
    'changed_prefix': 'tensor', 'changed_marks': 'tensor', 'swapped_channels': 'tensor',
    'unsafe_decoder': 'tensor', 'mean': 'sample', 'scale': 'sample', 'batch_losses': 'loss',
    'validation_loss': 'loss', 'best_epoch': 'exact', 'first_prediction': 'tensor',
    'gradients': 'gradient', 'unused': 'exact', 'layers': 'tensor', 'layer_gradients': 'gradient',
    'updated_weights': 'tensor', 'epoch_weights': 'tensor', 'updated_buffers': 'tensor',
    'epoch_buffers': 'tensor', 'test_prediction': 'tensor', 'reloaded_prediction': 'tensor',
    'test_raw': 'sample', 'metrics': 'metric', 'classes': 'exact', 'confusion': 'exact',
    'delay': 'exact', 'alarms': 'exact', 'scores': 'score', 'train_scores': 'score', 'threshold': 'threshold',
    'attention_probabilities': 'tensor', 'changed_channel': 'tensor',
    'input_backward': 'exact', 'input_gradient': 'gradient',
    'masked_baseline': 'tensor', 'hidden_changed': 'tensor', 'exposed_hidden': 'tensor',
    'all_visible_mask': 'tensor', 'unsupported_task': 'exact',
}
_ENCODER = {'normalized': 'normalized', 'projected': 'tensor', 'without_marks': 'tensor',
            'diagnostic_input_gradient': 'gradient'}
OUTPUTS = {
    _PREFIX + 'Transformer': dict(_COMMON, full_decoder='tensor', causal_mask='exact',
                                  last_decoder_mark='tensor', last_decoder_value='tensor'),
    _PREFIX + 'iTransformer': dict(_COMMON, **_ENCODER, tokens='tensor'),
    _PREFIX + 'PatchTST': dict(_COMMON, **_ENCODER, patches='normalized', short_patches='normalized',
                               stride_patches='normalized', changed_stride='tensor', short_history='tensor',
                               changed_tail='tensor', zero_padding='tensor', incompatible_length='exact'),
}


def _model(name, config, kwargs):
    from industrytslib.models.time_series import build_time_series_model, ModelRegistry

    if kwargs:
        # PatchTST 的非默认分块参数不是 configs 字段。
        return ModelRegistry.get(name)(SimpleNamespace(**config), **kwargs)
    return build_time_series_model(name, config)


def _trainer(name, config, model):
    import torch
    from industrytslib.core.model_trainers.prediction_trainers.time_series_trainer import (
        TimeSeriesSequenceTrainer,
    )

    # 沿用上游 test_msar 的批处理入口，不初始化项目目录、日志或数据库。
    cls = TimeSeriesSequenceTrainer
    trainer = cls.__new__(cls)
    trainer.algorithm_name = name
    trainer.model_parameter = config
    trainer.device = torch.device('cpu')
    trainer.model = model
    trainer.criterion = torch.nn.MSELoss()
    trainer.moe_model_name_list = cls._MOE_MODELS
    trainer.atten_output_model_name_list = cls._ATTENTION_OUTPUT_MODELS
    trainer.exog_future_model_name_list = cls._EXOG_FUTURE_MODELS
    trainer.aux_target_model_name_list = cls._AUX_TARGET_MODELS
    trainer.seer_model_name_list = cls._SEER_MODELS
    return trainer


def _kwargs(name, task):
    if name != 'PatchTST' or task == 'short_term_forecast':
        return {}
    if task == 'classification':
        return {'patch_len': 3, 'stride': 2}
    return {'patch_len': 4, 'stride': 3}


def legacy_checkpoint(inputs):
    """返回首批训练前的原格式内存权重，供独立转换核对。"""
    import torch
    from attention_train import checkpoint

    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        model = _model(inputs['model'], inputs['config'], inputs['kwargs'])
        original = model.state_dict()
        weights = inputs['weights'] | inputs['buffers']
        for key, spec in inputs['positions'].items():
            table = original[key]
            if list(table.shape) != spec['shape'] or table[:, :inputs['config']['seq_len']].tolist() != spec['prefix']:
                raise ValueError(f'{key} 的原始位置编码不匹配')
        state = {k: torch.tensor(v, dtype=original[k].dtype) for k, v in weights.items()}
        state.update({k: original[k] for k in inputs['positions']})
        model.load_state_dict(state, strict=True)
        return checkpoint(model).getvalue()


def _case(name, task, seed, config, dataset):
    import torch
    from attention_train import train
    from attention_probes import input_backward, mask_probe, probe, unsupported_task

    data, folds, mean, scale = dataset
    kwargs = _kwargs(name, task)
    torch.random.default_generator.manual_seed(seed)

    def build():
        return _model(name, config, kwargs)

    model = build()
    trainer = _trainer(name, config, model)
    inputs = dict(data, model=name, config=config, kwargs=kwargs, seed=seed, dtype='float32', device='cpu',
                  loss={'classification': 'cross_entropy', 'imputation': 'missing_mse'}.get(task, 'mse'))
    outputs = {}
    if seed == 401:
        batch = tuple(t[:2] for t in folds['train'])
        if task == 'long_term_forecast':
            inputs['probe'], outputs = probe(trainer, tuple(t[:1] for t in batch))
            inputs['invalid_task'] = 'unsupported'
            outputs['unsupported_task'] = unsupported_task(model, inputs, batch[0])
        elif task in ('classification', 'imputation'):
            inputs['mask_probe'] = {'train_indices': [0, 1], 'hidden_fill': 3.0}
            outputs.update(mask_probe(model, batch, inputs['mask_probe']['hidden_fill']))
        inputs['backward_probe'] = {'mode': 'eval', 'train_indices': [0, 1], 'objective': inputs['loss']}
        outputs.update(input_backward(trainer, batch))
    torch.random.default_generator.manual_seed(seed)
    outputs.update(train(trainer, build, inputs, folds, mean, scale))
    return {'inputs': inputs, 'outputs': outputs}


def generate(values):
    import torch
    from attention_data import config_for, windows

    if torch.get_default_dtype() != torch.float32:
        raise ValueError('4.0.1 参考要求默认精度为 float32')
    records = {identity: {} for identity in TASKS}
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        for branch, task in _TASKS.items():
            config = config_for(task)
            dataset = windows(values, config)
            for name in _NAMES:
                for seed in _SEEDS:
                    records[_PREFIX + name][f'{branch}_{seed}'] = _case(name, task, seed, config, dataset)
    return records
