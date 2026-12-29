"""核对已发布规则。刻度为试验报告分辨率，不代表传感器标称精度。"""

from evidence import ROOT, _approved_at, digest, inventory, load

VERSION = '4.0.1-p1-candidate-1'
# 维护者按此摘要批准了指定版本，不能通过一起改写表内摘要和冻结清单扩大范围。
APPROVAL = {'reviewer': 'bahayonghang', 'date': '2026-12-29T10:14:15.551Z',
            'sha256': '0ead2e808f030abf27960bd1e105a93abac39817c056de7643a05c8115898148'}


def candidate(frozen_at):
    from freeze import DL, NSGA, RIDGE, SCAN

    rows, bindings = [], {}

    def add(name, output, unit, precision, resolution, atol, rtol):
        rows.append(dict(id=name, task=name.split(':')[1], output=output, unit=unit, device='cpu',
                         precision=precision, near_zero=10 * resolution, resolution=resolution,
                         atol=atol, rtol=rtol))

    def bind(name, paths, output='exact', unit=None):
        fields = bindings.setdefault(name, {})
        for path in paths.split():
            if path in fields:
                raise ValueError(f'重复输出：{name}/{path}')
            fields[path] = {'output': output, 'unit': unit}

    for name, entry in inventory().items():
        if entry['阶段'] != 'P1' or entry['范围'] != '直达':
            continue
        for unit in ('degC', 'synthetic'):
            add(name, 'values', unit, 'float64', 1e-6, 1e-8, 1e-9)
        bind(name, 'columns dtypes missing nan_indices values.DateTime values.other')
        bind(name, 'values.signal', 'values', '$sample')
        if name.endswith(':series_difference'):
            bind(name, 'info')
            for suffix in ('1', '2', '2_seasonal_1', '2_seasonal_4'):
                bind(name, 'values.signal_diff_' + suffix, 'values', '$sample')
        if name.startswith('direct:preprocess:outlier_'):
            add(name, 'score', 'dimensionless', 'float64', 1e-8, 1e-10, 1e-9)
            bind(name, 'values.boundary values.constant')
            for col in ('signal', 'boundary', 'constant'):
                bind(name, f'values.{col}_outlier_flag')
                bind(name, f'values.{col}_outlier_score', 'score', 'dimensionless')
    bind(RIDGE, 'design labels joblib_sha256')
    for output in ('coefficients', 'intercept', 'prediction'):
        add(RIDGE, output, 'standardized', 'float64', 1e-8, 1e-10, 1e-8)
        bind(RIDGE, output, output, 'standardized')
    bind(RIDGE, 'holdout_first_channel', 'holdout_first_channel', '$sample')
    for unit in ('degC', 'synthetic'):
        add(RIDGE, 'holdout_first_channel', unit, 'float64', 1e-6, 1e-8, 1e-9)
        for output in ('prediction', 'decomposition', 'projection'):
            add(DL, output, unit, 'float32', 1e-3, 1e-4, 2e-5)
        add(DL, 'loss', unit + '^2', 'float32', 1e-3, 1e-4, 5e-5)
    bind(DL, 'prediction updated_prediction reloaded_prediction', 'prediction', '$sample')
    bind(DL, 'padded trend residual', 'decomposition', '$sample')
    bind(DL, 'trend_projection seasonal_projection', 'projection', '$sample')
    bind(DL, 'loss', 'loss', '$sample^2')
    for output in ('states', 'prediction', 'loss'):
        add(SCAN, output, 'normalized', 'float32', 1e-5, 1e-6, 2e-5)
    bind(SCAN, 'states block_initial_states final_state scan_inputs', 'states', 'normalized')
    bind(SCAN, 'prediction', 'prediction', 'normalized')
    bind(SCAN, 'loss', 'loss', 'normalized')
    bind(SCAN, 'state_gradients scan_gradients', 'gradient', 'tensor')
    for name in (DL, SCAN):
        bind(name, 'gradients input_gradient', 'gradient', 'tensor')
        bind(name, 'updated_weights', 'updated', 'tensor')
        for output in ('gradient', 'updated'):
            add(name, output, 'tensor', 'float32', 1e-5, 1e-6, 5e-5)
    bind(NSGA, 'crowding_infinite evaluated_rows feasible pareto_rows rank sorted_rows survivor_rows')
    for output in ('CV', 'crowding', 'F', 'X'):
        add(NSGA, output, 'fixture', 'float64', 1e-9, 1e-12, 1e-10)
        bind(NSGA, output, output, 'fixture')
    for mode in ('均衡', '能耗'):
        for field in ('row', 'selected_index'):
            bind(NSGA, f'selected.{mode}.{field}')
        for field in ('X', 'F'):
            bind(NSGA, f'selected.{mode}.{field}', field, 'fixture')
    return {
        'version': VERSION, 'frozen_at': frozen_at, 'approval': None, 'rules': rows,
        'bindings': bindings, 'sample_units': {'synthetic': 'synthetic', 'yangquan': 'degC'},
        'exact': ['shape', 'axis_order', 'column_order', 'mask', 'time', 'row_id', 'discrete', 'eligibility'],
        'randomized': {
            'id': NSGA, 'task': 'solver', 'scope': 'synthetic_zdt1_2d', 'precision': 'float64',
            'device': 'cpu', 'seeds': [17, 31, 47, 73, 101], 'evaluations_per_seed': 1024,
            'population': 32, 'bounds': [[0, 1], [0, 1]], 'objectives': ['min', 'min'],
            'normalization': 'none', 'reference_point': [1.1, 11.0], 'metric': 'hypervolume',
            'direction': 'maximize', 'statistic': 'median(candidate - reference)',
            'max_absolute_degradation': 0.01,
            'reject_any': ['missing_seed', 'budget_mismatch', 'empty_front', 'nonfinite',
                           'infeasible', 'objective_direction_mismatch', 'outside_reference_point'],
        },
    }


if __name__ == '__main__':
    book = load(ROOT / 'evidence/rules' / f'{VERSION}.json')
    if not _approved_at(book) or digest(candidate(book['frozen_at'])) != digest(dict(book, approval=None)):
        raise ValueError('输出绑定与已发布的规则不同')
    print(VERSION, book['approval']['sha256'])
