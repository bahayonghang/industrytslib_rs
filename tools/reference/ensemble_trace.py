"""从刚复载的 sklearn 估计器取得实际节点、叶索引、轮次和训练轨迹。"""

import math

from ensemble_draws import record


def units(name):
    fields = dict(nodes='exact', threshold='threshold', node_value='normalized', node_weight='coefficient',
                  leaf='exact', tree_prediction='normalized', staged='trajectory', effective_rounds='exact')
    if name in ('ExtraTrees', 'RandomForest'):
        fields.update(tree_seed='exact', sample_indices='exact')
    else:
        fields.update(initial='normalized', negative_gradient='gradient', train_score='loss', fit_error='exact')
    if name == 'GradientBoosting':
        fields.update(predict_error='exact')
    if name == 'HistGradientBoosting':
        fields.update(bin_thresholds='threshold', bin_indices='exact', missing_bin='exact',
                      validation_score='loss', bin_seed='exact', categories='exact', left_cat_bitsets='exact')
    else:
        fields.update(splitter_seed='exact', candidate_features='exact')
    if name == 'ExtraTrees':
        fields.update(candidate_threshold='threshold')
    return fields


def _append(out, nodes, thresholds, values, mass, leaves, predicted):
    # 缺失专用分裂在 sklearn 中以 +inf 表示；用显式标志区分它和叶子。
    cuts = []
    for node, threshold in zip(nodes, thresholds, strict=True):
        node['missing_only'] = bool(threshold == math.inf)
        cuts.append(None if node['left'] == -1 or node['missing_only'] else float(threshold))
    out['nodes'].append(nodes)
    out['threshold'].append(cuts)
    out['node_value'].append(values.tolist())
    out['node_weight'].append(mass.tolist())
    out['leaf'].append(leaves.tolist())
    out['tree_prediction'].append(predicted.tolist())


def _classic(out, estimator, design):
    tree = estimator.tree_
    nodes = [dict(feature=int(tree.feature[i]), left=int(tree.children_left[i]),
                  right=int(tree.children_right[i]), count=int(tree.n_node_samples[i]),
                  missing_left=bool(tree.missing_go_to_left[i])) for i in range(tree.node_count)]
    values = tree.value[:, :, 0]
    _append(out, nodes, tree.threshold, values[:, 0] if tree.n_outputs == 1 else values,
            tree.weighted_n_node_samples, estimator.apply(design), estimator.predict(design))


def _histogram(out, model, design, n_train, weights):
    import numpy as np
    from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor

    mapper = model._bin_mapper
    x = model._preprocess_X(design, reset=False)
    bits, features = mapper.make_known_categories_bitsets()
    out.update(bin_thresholds=[v.tolist() for v in mapper.bin_thresholds_],
               bin_indices=mapper.transform(x).tolist(), missing_bin=int(mapper.missing_values_bin_idx_),
               bin_seed=int(model._random_seed))
    if model.do_early_stopping_:
        out['validation_score'] = model.validation_score_.tolist()
    if model.is_categorical_ is not None:
        levels = model._preprocessor.named_transformers_['encoder'].categories_
        out.update(categories=[v[~np.isnan(v)].tolist() for v in levels], left_cat_bitsets=[])
    for (predictor,) in model._predictors:
        raw = predictor.nodes
        nodes = [dict(feature=-2 if r['is_leaf'] else int(r['feature_idx']),
                      left=-1 if r['is_leaf'] else int(r['left']),
                      right=-1 if r['is_leaf'] else int(r['right']), count=int(r['count']),
                      missing_left=bool(r['missing_go_to_left']), bin_threshold=int(r['bin_threshold']))
                 for r in raw]
        if model.is_categorical_ is not None:
            out['left_cat_bitsets'].append(predictor.raw_left_cat_bitsets.tolist())
            for node, r in zip(nodes, raw, strict=True):
                if r['is_categorical']:
                    node['bitset_idx'] = int(r['bitset_idx'])
        # Hist 没有 apply；保留原分支与位图，只替换副本的叶输出为节点号，仍走原生预测内核。
        tagged = raw.copy()
        tagged['value'] = np.arange(len(raw))
        indexer = TreePredictor(tagged, predictor.binned_left_cat_bitsets, predictor.raw_left_cat_bitsets)
        leaves = indexer.predict(x, bits, features, 1).astype(np.intp)
        mass = np.bincount(leaves[:n_train], weights=weights, minlength=len(raw)).astype(float, copy=False)
        for i in range(len(raw) - 1, -1, -1):
            if not raw['is_leaf'][i]:
                mass[i] = mass[raw['left'][i]] + mass[raw['right'][i]]
        _append(out, nodes, raw['num_threshold'], raw['value'], mass, leaves, predictor.predict(x, bits, features, 1))


def trace(name, model, design, labels, weights):
    import numpy as np

    out = dict(nodes=[], threshold=[], node_value=[], node_weight=[], leaf=[], tree_prediction=[])
    if name in ('ExtraTrees', 'RandomForest'):
        for estimator in model.estimators_:
            _classic(out, estimator, design)
        out.update(tree_seed=[int(tree.random_state) for tree in model.estimators_],
                   sample_indices=[indices.tolist() for indices in model.estimators_samples_],
                   effective_rounds=len(model.estimators_))
        record(out, name, model, design, len(labels))
        total = np.zeros_like(out['tree_prediction'][0])
        out['staged'] = []
        for count, prediction in enumerate(out['tree_prediction'], 1):
            total += prediction
            out['staged'].append((total / count).tolist())
        return out

    hist = name == 'HistGradientBoosting'
    if hist:
        _histogram(out, model, design, len(labels), weights)
        out.update(initial=model._baseline_prediction.item(), effective_rounds=int(model.n_iter_))
    else:
        for (estimator,) in model.estimators_:
            _classic(out, estimator, design)
        out.update(initial=model.init_.constant_.item(), effective_rounds=int(model.n_estimators_))
        record(out, name, model, design, len(labels))
    if not hist or model.do_early_stopping_:
        out['train_score'] = model.train_score_.tolist()
    out.update(negative_gradient=[], staged=[])
    previous = np.full(len(labels), out['initial'])
    gradient = np.empty(len(labels), dtype=np.float32 if hist else np.float64)
    for prediction in model.staged_predict(design):
        # 普通提升把权重交给回归树；直方图提升在 f32 梯度、Hessian 中计权。
        model._loss.gradient(y_true=labels, raw_prediction=previous, sample_weight=weights if hist else None,
                             gradient_out=gradient, n_threads=1)
        out['negative_gradient'].append((-gradient).tolist())
        out['staged'].append(prediction.tolist())
        previous = prediction[:len(labels)]
    return out
