"""采集 NSGA-II 固定初代的排序和离线选解，不执行后代搜索。"""


def generate(values: list[float]) -> dict[str, dict]:
    import numpy as np

    samples = np.asarray(values, dtype=float)
    if samples.shape != (64,) or not np.isfinite(samples).all() or samples.min() == samples.max():
        raise ValueError("NSGA-II 参考需要连续 64 分钟、有限且非常量的单通道序列")

    from industrytslib.models.optmodels.opt_algorithms import AlgorithmConfig, AlgorithmRegistry
    from industrytslib.models.optmodels.utils import solution_selection
    from pymoo.core.population import Population
    from pymoo.core.problem import Problem

    # 八段均值作为第二个变量，两半段的平均绝对值决定两个目标的量纲。
    # 评价表是固定的数学问题，不是对现场工况的业务预测。
    slots = [0, 1, 2, 3, 2, 4, 5, 6, 7]
    with np.errstate(over="raise", invalid="raise"):
        means = samples.reshape(8, 8).mean(axis=1)
        scales = 1 + np.abs(samples.reshape(2, 32)).mean(axis=1)
        x = np.column_stack((slots, means[slots]))
        f = np.array([[0, 0], [10, 0], [1, 7], [6, 7], [4, 4], [0, 10], [8, 1], [0, 1]])[slots] * scales
    g = np.array([0.5, -1, -1, 0, 0, -1, -1, 0])[slots, None]
    h = np.array([0, 0, -0.0001, 0, 0.0001, 0, 0, -0.2501])[slots, None]

    seed, survivor_count = 1, 3
    modes = ["均衡", "能耗"]
    problem = Problem(n_var=2, n_obj=2, n_ieq_constr=1, n_eq_constr=1)
    config = AlgorithmConfig(pop_size=len(x), seed=seed)
    solver = AlgorithmRegistry.get("NSGA2", n_obj=problem.n_obj, n_var=problem.n_var, config=config)
    # 只替换随机采样输入，让工厂原有的初始化、去重和生存算子处理固定种群。
    solver.initialization.sampling = Population.new("X", x, "row", np.arange(len(x)))
    solver.setup(problem, termination=("n_gen", 1), seed=seed)
    initial = solver.ask()
    rows = initial.get("row")
    initial.set("F", f[rows], "G", g[rows], "H", h[rows])
    solver.tell(infills=initial)
    result = solver.result()
    pop = result.pop
    ranks = pop.get("rank")
    distances = pop.get("crowding")
    infinite = [d is not None and bool(np.isposinf(d)) for d in distances]
    pareto_rows = result.opt.get("row")
    selected = {}
    for mode in modes:
        choice = solution_selection(selection_type=mode, solution=result)
        # 选解入口只返回 X；要求它唯一命中前沿的一行，不能默认取第一行。
        (index,) = np.flatnonzero(np.all(result.X == choice, axis=1)).tolist()
        selected[mode] = {
            "selected_index": index,
            "row": int(pareto_rows[index]),
            "X": choice.tolist(),
            "F": result.F[index].tolist(),
        }

    outputs = {
        "evaluated_rows": rows.tolist(),
        "sorted_rows": pop.get("row").tolist(),
        "feasible": [bool(p.FEAS[0]) for p in pop],
        "CV": [float(p.CV[0]) for p in pop],
        "rank": [None if rank is None else int(rank) for rank in ranks],
        "crowding": [None if d is None or inf else float(d) for d, inf in zip(distances, infinite)],
        "crowding_infinite": infinite,
        "pareto_rows": pareto_rows.tolist(),
        "X": result.X.tolist(),
        "F": result.F.tolist(),
        "selected": selected,
    }
    # 另验容量不足时的拥挤截断，不覆盖完整初代的排序记录。
    survivors = solver.survival.do(problem, pop, n_survive=survivor_count, random_state=solver.random_state)
    outputs["survivor_rows"] = survivors.get("row").tolist()
    inputs = {
        "values": values,
        "config": config.model_dump(exclude_unset=True),
        "generations": 1,
        "survivor_count": survivor_count,
        "selection_types": modes,
        "directions": ["min", "min"],
        "X": x.tolist(),
        "F": f.tolist(),
        "G": g.tolist(),
        "H": h.tolist(),
        "tol_g": pop[0].config["cv_ieq"]["eps"],
        "tol_h": pop[0].config["cv_eq"]["eps"],
    }
    return {"optimization:solver:NSGA2": {"inputs": inputs, "outputs": outputs}}
