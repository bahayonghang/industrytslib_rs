"""只用已安装包的公开导入检查数据集、模型工厂及预测类型。"""

from collections import UserList
from typing import Any, assert_type

import numpy as np
from industrytslib_rs import (
    CancelToken,
    Dataset,
    DatasetBatch,
    DLinear,
    IndustryTSError,
    Ridge,
    capabilities,
    cpu8,
    cpu9,
    opt,
    run,
    run_attention,
    run_conv,
    run_ensemble,
    run_frequency,
    run_fusion,
    run_future_cv,
    run_future_cv_world,
    run_graph_lf_world,
    run_mamba,
    run_monitoring,
    run_multiscale_mamba,
    run_pg_moead,
    run_recurrent,
    run_regression,
    run_trajectory,
)
from numpy.typing import NDArray


def consume(
    values: NDArray[np.float64],
    valid: NDArray[np.bool_],
    time: NDArray[np.int64],
    weights: dict[str, NDArray[np.float32]],
) -> None:
    assert_type(capabilities()["devices"], list[str])
    token = CancelToken()
    assert_type(run("project.toml", token=token)["outputs"], dict[str, Any])
    spec = opt.ProblemSpec(variables=[opt.Real(-1.0, 1.0)], directions=["min"], n_ineq=0, n_eq=0)
    with opt.NSGA2(population_size=4).start(spec, budget=8, seed=7) as session:
        if (candidates := session.ask()) is not None:
            points = candidates.x
            assert isinstance(points, np.ndarray)
            try:
                session.tell(opt.EvaluationBatch(ids=candidates.ids, F=points ** 2))
            except IndustryTSError as exc:
                assert_type(exc.batch_id, int | None)
                assert_type(exc.stage, str | None)
                assert_type(exc.stats, opt.Stats | None)
                if exc.stats is not None:
                    assert_type(exc.stats.actual_rows, int)
                raise
    data = Dataset.from_numpy(
        values, valid=valid, time=time, columns=["x"], step_ms=1000, token=token,
        features=("x",), targets=["x"], history=3, horizon=1,
        train_end=8000, validation_end=12000,
    )
    batch = assert_type(next(data.train.batches(2)), DatasetBatch)
    for cost in token.copies.values():
        assert_type(cost["bytes"], int)
    ridge = Ridge.fit(
        batch.inputs, batch.labels, columns=data.features, target_columns=data.targets,
        pred_len=1, mean=[0.0], scale=[1.0], fit_range=(0, 8),
    )
    assert_type(ridge.predict(batch.inputs, columns=UserList(data.features)), NDArray[np.float64])
    model = DLinear(
        seq_len=3, pred_len=1, moving_avg=3, individual=False,
        channels=("x",), weights=weights,
    )
    x = batch.inputs.astype(np.float32)
    step = model.step(x, batch.labels.astype(np.float32), channels=data.features, lr=0.001)
    assert_type(step["prediction"], NDArray[np.float32])
    assert_type(model.predict(x, channels=("x",)), NDArray[np.float32])
    assert_type(run_recurrent({}, token=token), dict[str, Any])
    assert_type(run_attention("{}", token=token), dict[str, Any])
    assert_type(run_trajectory({}, token=token), dict[str, Any])
    assert_type(run_regression("{}", token=token), dict[str, Any])
    assert_type(run_ensemble({}, token=token), dict[str, Any])
    assert_type(run_monitoring("{}", token=token), dict[str, Any])
    assert_type(run_conv({}, token=token), dict[str, Any])
    assert_type(run_future_cv("{}", token=token), dict[str, Any])
    assert_type(run_pg_moead({}, token=token), dict[str, Any])
    assert_type(run_frequency({}, token=token), dict[str, Any])
    assert_type(run_frequency("{}", token=token), dict[str, Any])
    assert_type(run_fusion({}, token=token), dict[str, Any])
    assert_type(run_fusion("{}", token=token), dict[str, Any])
    assert_type(run_mamba({}, token=token), dict[str, Any])
    assert_type(run_mamba("{}", token=token), dict[str, Any])
    assert_type(run_multiscale_mamba({}, token=token), dict[str, Any])
    assert_type(run_multiscale_mamba("{}", token=token), dict[str, Any])
    assert_type(run_graph_lf_world({}, token=token), dict[str, Any])
    assert_type(run_graph_lf_world("{}", token=token), dict[str, Any])
    assert_type(cpu8.run_graph_lf_world({}, token=token), dict[str, Any])
    assert_type(cpu8.run_graph_lf_world("{}", token=token), dict[str, Any])
    assert_type(run_future_cv_world({}, token=token), dict[str, Any])
    assert_type(run_future_cv_world("{}", token=token), dict[str, Any])
    assert_type(cpu9.run_future_cv_world({}, token=token), dict[str, Any])
    assert_type(cpu9.run_future_cv_world("{}", token=token), dict[str, Any])
