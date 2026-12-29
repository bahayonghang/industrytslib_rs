"""固定上游二维 ZDT1 末代前沿；公开复核仅依赖标准库。"""

import argparse
import math
from pathlib import Path
from statistics import median

from evidence import ROOT, digest, load, save, verify_freeze


def hypervolume(front, point):
    """两目标均最小化，横向扫过每个不重叠的新增矩形。"""
    right, top = point
    area = 0.0
    for x, y in sorted(front):
        if y < top:
            area += (right - x) * (top - y)
            top = y
    return area


def _scores(protocol, result, objective_rule):
    scores = {}
    for run in result['runs']:
        seed = run['seed']
        if type(seed) is not int or seed in scores or seed not in protocol['seeds']:
            raise ValueError('种子不符或重复')
        if (type(run['evaluations']) is not int or run['evaluations'] != protocol['evaluations_per_seed']
                or run['directions'] != protocol['objectives']):
            raise ValueError('评价预算或目标方向不符')
        front = run['F']
        if not front or len(front) > protocol['population']:
            raise ValueError('缺少末代前沿或行数超过种群容量')
        for x, f, ok in zip(run['X'], front, run['feasible'], strict=True):
            if (ok is not True or len(x) != 2 or len(f) != 2
                    or not all(type(v) is float and math.isfinite(v) for v in (*x, *f))
                    or any(not lo <= v <= hi for v, (lo, hi) in zip(x, protocol['bounds'], strict=True))
                    or any(v > p for v, p in zip(f, protocol['reference_point'], strict=True))):
                raise ValueError('不可行、越界或非有限的解')
            g = 1 + 9 * x[1]
            for actual, expected in zip(f, (x[0], g * (1 - math.sqrt(x[0] / g))), strict=True):
                if abs(actual - expected) > objective_rule['atol'] + objective_rule['rtol'] * abs(expected):
                    raise ValueError('解与原方向目标不对应')
        ordered = sorted(front)
        if any(a != b and (a[0] == b[0] or a[1] <= b[1]) for a, b in zip(ordered, ordered[1:])):
            raise ValueError('末代解集中含被支配行')
        scores[seed] = hypervolume(front, protocol['reference_point'])
    if scores.keys() != set(protocol['seeds']):
        raise ValueError('未返回所有预登记种子')
    return scores


def assess(protocol, reference, actual, book=None):
    if book is None:
        book = load(ROOT / 'evidence/rules/4.0.1-p1-candidate-1.json')
    if protocol != book['randomized']:
        raise ValueError('不符合预登记随机协议')
    rule, = [r for r in book['rules'] if r['id'] == protocol['id'] and r['output'] == 'F'
             and r['device'] == protocol['device'] and r['precision'] == protocol['precision']]
    baseline = _scores(protocol, reference, rule)
    candidate = _scores(protocol, actual, rule)
    results = [dict(seed=s, reference_hv=baseline[s], actual_hv=candidate[s],
                    delta=candidate[s] - baseline[s]) for s in protocol['seeds']]
    delta = median(r['delta'] for r in results)
    status = 'passed' if delta >= -protocol['max_absolute_degradation'] else 'failed'
    return status, {'median_delta': delta, 'by_seed': results}


def capture(protocol):
    from industrytslib.models.optmodels.opt_algorithms import AlgorithmConfig, AlgorithmRegistry
    from pymoo.problems import get_problem

    runs = []
    for seed in protocol['seeds']:
        problem = get_problem('zdt1', n_var=2)
        config = AlgorithmConfig(pop_size=protocol['population'], seed=seed)
        solver = AlgorithmRegistry.get('NSGA2', n_obj=problem.n_obj, n_var=problem.n_var, config=config)
        solver.setup(problem, termination=('n_eval', protocol['evaluations_per_seed']), seed=seed)
        result = solver.run()
        runs.append(dict(seed=seed, evaluations=int(solver.evaluator.n_eval), directions=['min', 'min'],
                         X=result.X.tolist(), F=result.F.tolist(), feasible=result.opt.get('FEAS')[:, 0].tolist()))
    return {'runs': runs}


if __name__ == '__main__':
    from freeze import environment
    from rules import VERSION

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify_freeze(ROOT / 'evidence')
    book = load(ROOT / 'evidence/rules' / f'{VERSION}.json')
    protocol = book['randomized']
    env = environment()
    sample = {'inputs': protocol, 'outputs': capture(protocol)}
    pack = {'environment': env, 'source': 'synthetic_zdt1_2d',
            'items': {protocol['id']: {protocol['scope']: sample}}}
    report = _scores(protocol, sample['outputs'], next(row for row in book['rules']
                     if row['id'] == protocol['id'] and row['output'] == 'F'))
    save(args.output, pack)
    print(digest(pack), report)
