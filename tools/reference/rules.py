"""生成待维护者核准的规则。分辨率是数值报告的最小刻度，不是传感器标称精度。"""

from evidence import ROOT, inventory, save

VERSION = '4.0.1-p1-candidate-1'


def candidate():
    from freeze import DL, NSGA, RIDGE, SCAN

    rows = []

    def add(name, output, unit, precision, resolution, atol, rtol):
        rows.append(dict(id=name, task=name.split(':')[1], output=output, unit=unit, device='cpu',
                         precision=precision, near_zero=10 * resolution, resolution=resolution,
                         atol=atol, rtol=rtol))

    for name, entry in inventory().items():
        if entry['阶段'] != 'P1' or entry['范围'] != '直达':
            continue
        for unit in ('degC', 'synthetic'):
            add(name, 'values', unit, 'float64', 1e-6, 1e-8, 1e-9)
        if name.startswith('direct:preprocess:outlier_'):
            add(name, 'score', 'dimensionless', 'float64', 1e-8, 1e-10, 1e-9)
    for output in ('coefficients', 'intercept', 'prediction'):
        add(RIDGE, output, 'standardized', 'float64', 1e-8, 1e-10, 1e-8)
    for unit in ('degC', 'synthetic'):
        add(RIDGE, 'holdout_first_channel', unit, 'float64', 1e-6, 1e-8, 1e-9)
        for output in ('prediction', 'decomposition', 'projection'):
            add(DL, output, unit, 'float32', 1e-3, 1e-4, 2e-5)
        add(DL, 'loss', unit + '^2', 'float32', 1e-3, 1e-4, 5e-5)
    for output in ('states', 'prediction', 'loss'):
        add(SCAN, output, 'normalized', 'float32', 1e-5, 1e-6, 2e-5)
    for name in (DL, SCAN):
        for output in ('gradient', 'updated'):
            add(name, output, 'tensor', 'float32', 1e-5, 1e-6, 5e-5)
    for output in ('CV', 'crowding', 'F', 'X'):
        add(NSGA, output, 'fixture', 'float64', 1e-9, 1e-12, 1e-10)
    return {
        'version': VERSION, 'approval': None, 'rules': rows,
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
    save(ROOT / 'evidence/rules' / f'{VERSION}.json', candidate())
