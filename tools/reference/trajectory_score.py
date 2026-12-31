"""用独立标定的 Ridge 逐步评价动作，历史预测包不参与候选评价。"""

import logging

import numpy as np
from industrytslib.core.decision_agents.decision_agents_seq.world_model.configuration import WorldModelConfigurationMixin
from industrytslib.core.decision_agents.decision_agents_seq.world_model.gates import WorldModelGateMixin
from industrytslib.core.decision_agents.decision_agents_seq.world_model.reachability import predicted_mv_rate_cost
from industrytslib.core.decision_agents.decision_agents_seq.world_model.rollout import (
    WorldModelRolloutEvaluation, WorldModelRolloutRequest,
)
from industrytslib.core.decision_agents.decision_agents_seq.world_model.runtime import OfflineWorldModelRuntime
from industrytslib.core.decision_agents.decision_agents_seq.world_model.search import WorldModelSearchMixin
from industrytslib.core.model_trainers.prediction_trainers.ml_trainer import MLTrainer
from sklearn.preprocessing import StandardScaler


class CalibratedResponse:
    def __init__(self, values):
        self.inputs = {
            'history_samples': values[:48], 'fit_range': [0, 48], 'history_index': 47,
            'features': ['history', 'candidate:action'], 'design': [[1., 0.], [0., 1.]],
            'labels': [1., 2.], 'ml_params': {'alpha': 1., 'fit_intercept': False, 'solver': 'svd'},
            'limit': .75, 'aim': 0., 'tolerance': 1., 'constraint_role': 'calibration_diagnostic',
        }
        history = np.asarray(self.inputs['history_samples'], dtype=float).reshape(-1, 1)
        self.history = StandardScaler().fit_transform(history)[-1, 0].item()
        # 只需注册工厂，不能在影子评价中启动工程日志与训练追踪。
        trainer = object.__new__(MLTrainer)
        trainer.logger_ml = logging.getLogger(__name__)
        trainer.algorithm_name = 'Ridge'
        trainer.model_parameter = {'pred_len': 1, 'ml_params': self.inputs['ml_params']}
        trainer.build_model()
        self.model = trainer.ml_model.fit(self.inputs['design'], self.inputs['labels'])

    def score(self, curve, current):
        # 每个 (时间, 通道) 对应一行 [h,x]；从同一批预测计算两目标和两类残差。
        design = np.empty((curve.size, 2), dtype=float)
        design[:, 0] = self.history
        design[:, 1] = curve.reshape(-1)
        prediction = self.model.predict(design).reshape(curve.shape)
        np.testing.assert_allclose(prediction, self.history / 2 + design[:, 1].reshape(curve.shape),
                                   rtol=1e-12, atol=1e-12)
        g = prediction - self.inputs['limit']
        h = prediction - self.inputs['aim']
        cv = np.maximum(g, 0.) + np.maximum(np.abs(h) - self.inputs['tolerance'], 0.)
        return {
            'history': self.history, 'coefficients': self.model.coef_.tolist(),
            'prediction': prediction.tolist(),
            'f': np.stack((prediction, np.square(curve - current)), axis=-1).tolist(),
            'g': g.tolist(), 'h': h.tolist(), 'cv': cv.tolist(),
            'work': {'model_calls': 1, 'model_rows': len(design), 'candidate_events': 1},
        }


class _RidgeRollout:
    """沿用原版候选展开及 KPI 门；只把曲线推演器接到独立标定包。"""

    evaluate_candidate = OfflineWorldModelRuntime.evaluate_candidate

    def __init__(self, response, horizon):
        self.response = response
        self.pred_len = horizon

    def evaluate_reference_curve(self, reference_curve, request):
        self.curve = reference_curve.astype(float)
        self.score = self.response.score(self.curve, request.current_point)
        prediction = np.asarray(self.score['prediction'])
        rows = [
            {'metric': f'response_{j}', 'step': i, 'predicted_value': value}
            for i, row in enumerate(self.score['prediction']) for j, value in enumerate(row)
        ]
        # 此处仅为 #16 的数学组合：y、约束超额、移动平方代价分别取均值。
        # 速率项用真实预测相对当前预测的增量；逐点动作越限在最终复核中单列。
        anchor = list(request.metadata['kpi_history_tail_by_metric'].values())
        deltas = np.diff(prediction, axis=0, prepend=[anchor])
        rate_cost = predicted_mv_rate_cost(step_deltas=deltas, rate_limits=request.metadata['rate_limits'])
        evaluation = WorldModelRolloutEvaluation(
            tracking_cost=prediction.mean(), quality_risk=np.mean(self.score['cv']),
            smoothness_cost=np.square(self.curve - request.current_point).mean(), reachability_cost=rate_cost,
            metadata={'kpi_curve_rows': rows, 'decision_horizon': self.pred_len},
        )
        return OfflineWorldModelRuntime._finalize_kpi_physical_evaluation(evaluation, request)


class RuleDecision(WorldModelConfigurationMixin, WorldModelGateMixin, WorldModelSearchMixin):
    def evaluate(self, response, profile, bounds, rates, kpi, history_band, horizon):
        self.pred_len = self.decision_horizon = horizon
        self._offline_world_model_runtime = runtime = _RidgeRollout(response, horizon)
        current = bounds['current_point']
        baseline = response.score(current[None, :], current)
        request = WorldModelRolloutRequest(**bounds, metadata={
            'decision_horizon': horizon, 'kpi_physical_validity': kpi, 'rate_limits': rates,
            'kpi_history_tail_by_metric': dict(zip(kpi['metrics'], baseline['prediction'][0], strict=True)),
        })
        summary = self._run_rule_profile(
            **bounds, rollout_request=request, profile=profile, history_band_per_var=np.asarray(history_band),
        )
        self._apply_profile_archive_masks(summary=summary, profile=profile)
        work = runtime.score['work']
        work['baseline_rows'] = baseline['work']['model_rows']
        work['model_rows'] += work['baseline_rows']
        work['model_calls'] += baseline['work']['model_calls']
        work['evolution_evaluations'] = summary.search_details['actual_evaluation_count']
        work['generations'] = summary.search_details['generation_count']
        return summary, runtime.curve, runtime.score, baseline['prediction'][0]
