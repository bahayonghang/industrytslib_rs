"""sklearn 1.9.1 不保留落选特征。按本票深度优先、无剪枝的随机合同还原抽签，不重训树。"""


_MAX = 2**31 - 1


def contract(name):
    rng = dict(engine='numpy.RandomState/MT19937', seed='ml_params.random_state')
    if name == 'HistGradientBoosting':
        rng.update(binning='randint(0,4294967295,uint64)', feature_fraction=1.0)
    else:
        rng.update(splitter='xorshift32(13,17,5)&0x7fffffff',
                   features='depth_first_fisher_yates_modulo', feature_dtype='float32')
        if name == 'GradientBoosting':
            rng.update(splitter_seed='shared_randint(0,2147483647)')
        else:
            rng.update(tree_seed='randint(0,2147483647)', splitter_seed='tree_randint(0,2147483647)')
            if name == 'RandomForest':
                rng.update(bootstrap='restart_tree_randint_or_weighted_choice_with_replacement')
            else:
                rng.update(threshold='min+(max-min)*draw/2147483647', missing='draw%2')
    return rng


def _draws(seed):
    from sklearn.utils._random import _our_rand_r_py

    # sklearn 的 Python 观察口只返回低 31 位，下一次调用需传入完整的 32 位状态。
    state = seed or 1
    while True:
        yield _our_rand_r_py(state)
        state ^= (state << 13) & 0xffffffff
        state ^= state >> 17
        state ^= (state << 5) & 0xffffffff


def _candidates(estimator, design, rows, seed):
    import numpy as np

    tree = estimator.tree_
    random_split = estimator.splitter == 'random'
    stream = _draws(seed)
    features = list(range(tree.n_features))
    sampled = [[] for _ in range(tree.node_count)]
    thresholds = [[] for _ in range(tree.node_count)]

    def walk(node, members, depth, known):
        if depth >= estimator.max_depth or len(members) < 2 or tree.impurity[node] <= np.finfo(float).eps:
            return
        # 兄弟节点共用置换后的特征表；父节点已经识别的常量留在表头。
        saved = features[:known]
        end, constants, skipped, visited = len(features), known, 0, 0
        while end > constants and (visited < estimator.max_features_ or not sampled[node]):
            visited += 1
            pos = skipped + next(stream) % (end - constants + known - skipped)
            if pos < known:
                features[pos], features[skipped] = features[skipped], features[pos]
                skipped += 1
                continue
            pos += constants - known
            feature = features[pos]
            column = design[members, feature]
            finite = column[~np.isnan(column)]
            missing = len(finite) != len(column)
            if not len(finite) or (not missing and finite.max() <= finite.min() + np.float32(1e-7)):
                features[pos], features[constants] = features[constants], feature
                constants += 1
                continue
            sampled[node].append(feature)
            end -= 1
            features[pos], features[end] = features[end], feature
            if random_split:
                low, high = float(finite.min()), float(finite.max())
                cut = low + (high - low) * next(stream) / _MAX
                thresholds[node].append(low if cut == high else cut)
                if missing:
                    next(stream)
        features[:known] = saved
        if tree.children_left[node] == -1:
            return
        # 只以真树的胜者、切点和路由划定下一个子集；随机合同不吻合时不生成参考。
        winner = sampled[node].index(tree.feature[node])
        if random_split and thresholds[node][winner] != tree.threshold[node]:
            raise ValueError('随机抽签与 ExtraTrees 实际切点不一致')
        values = design[members, tree.feature[node]]
        left = np.where(np.isnan(values), bool(tree.missing_go_to_left[node]),
                        values.astype(float) <= tree.threshold[node])
        walk(tree.children_left[node], members[left], depth + 1, constants)
        walk(tree.children_right[node], members[~left], depth + 1, constants)

    walk(0, np.unique(rows), 0, 0)
    return sampled, thresholds


def record(out, name, model, design, n_train):
    import numpy as np

    x = np.asarray(design[:n_train], dtype=np.float32)
    if name == 'GradientBoosting':
        estimators = model.estimators_[:, 0]
        seeds = np.random.RandomState(model.random_state).randint(_MAX, size=len(estimators)).tolist()
        samples = [np.arange(n_train)] * len(estimators)
    else:
        estimators = model.estimators_
        seeds = [int(np.random.RandomState(seed).randint(_MAX)) for seed in out['tree_seed']]
        samples = out['sample_indices']
    out.update(splitter_seed=seeds, candidate_features=[])
    if name == 'ExtraTrees':
        out['candidate_threshold'] = []
    for estimator, rows, seed in zip(estimators, samples, seeds, strict=True):
        sampled, cuts = _candidates(estimator, x, rows, seed)
        out['candidate_features'].append(sampled)
        if name == 'ExtraTrees':
            out['candidate_threshold'].append(cuts)
