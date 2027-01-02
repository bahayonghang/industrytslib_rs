//! `FutureCVPaperAlignedWorldModel` / `ConcatFusion` / `OracleZeroed` 训练与参考运行器（#26，4.0.1-cpu-9，方案 A）。

use candle_core::{DType, Device, Tensor, Var};
use its_core::RunContext;
use its_models::future_cv_world::paper_aligned::{
    FusionStage, FutureCVPaperAlignedConfig, FutureCVPaperAlignedWorldModel,
    FutureCVPaperAlignedWorldModelConcatFusion, FutureCVPaperAlignedWorldModelOracleZeroed,
    PaperAlignedOutput,
};
use its_models::future_cv_world::shared::SequenceMixerType;
use its_models::future_cv_world::{
    FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID, FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
    FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID, FutureCvInitSpec, FutureCvWorldError,
    FutureCvWorldErrorKind, FutureCvWorldModel, NamedTensors, PINNED_MAMBA_SSM_REV,
    fcao_alias_from_main, wrap_leaf_vars,
};
use serde_json::{Map, Value, json};

use crate::future_cv_world::{
    FcvNamedAdam, build_fcv_windows, check_indices, check_lightweight_moe, check_mamba_scan_chunk,
    collect_key_weights, fcv_c_err, make_quality_targets, max_abs_diff, parse_init_spec,
    slice_batch_2d, slice_batch_3d, snapshot_params, tensor_max_abs,
};
use crate::mamba::{
    mae_rmse_f64, make_norm_series, mse_loss, parse_f32_tensor, parse_f64_vec, parse_usize_vec,
    require_f64, require_obj_field, require_str, require_u64, require_usize, tensor_all_finite,
    tensor_to_json, tensors_bit_equal,
};

const PA_ID: &str = FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID;
const CF_ID: &str = FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID;
const OZ_ID: &str = FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID;

fn abs_sum_f64(t: &Tensor, origin: &str, field: &str) -> Result<f64, FutureCvWorldError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|v| v.flatten_all())
        .and_then(|v| v.to_vec1::<f32>())
        .map_err(|e| fcv_c_err(origin, field, e))?;
    Ok(vals.into_iter().map(|v| (v as f64).abs()).sum())
}

fn min_abs_f32(t: &Tensor, origin: &str, field: &str) -> Result<f32, FutureCvWorldError> {
    let vals = t
        .detach()
        .contiguous()
        .and_then(|v| v.flatten_all())
        .and_then(|v| v.to_vec1::<f32>())
        .map_err(|e| fcv_c_err(origin, field, e))?;
    Ok(vals.into_iter().map(f32::abs).fold(f32::INFINITY, f32::min))
}

fn parse_pa_cfg(
    inputs: &Value,
    key: &str,
    origin: &str,
) -> Result<FutureCVPaperAlignedConfig, FutureCvWorldError> {
    let raw = require_obj_field(inputs, key, origin).map_err(FutureCvWorldError::from)?;
    FutureCVPaperAlignedConfig::from_json_checked(raw, origin)
}

fn expect_invalid_cfg(
    base_raw: &Value,
    patch_key: &str,
    patch_val: Value,
    expected_tag: &str,
    origin: &str,
) -> Result<String, FutureCvWorldError> {
    let mut patched = base_raw.clone();
    let Some(obj) = patched.as_object_mut() else {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "config",
            origin,
            "基础配置须为 JSON 对象",
        ));
    };
    obj.insert(patch_key.to_owned(), patch_val);
    match FutureCVPaperAlignedConfig::from_json_checked(&patched, origin) {
        Ok(_) => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::Core,
            patch_key,
            origin,
            "非法配置未被拦截",
        )),
        Err(e) if e.kind == FutureCvWorldErrorKind::InvalidConfig && e.reason == expected_tag => {
            Ok(e.reason)
        }
        Err(_) => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::Core,
            patch_key,
            origin,
            "非法配置错误码与预期不符",
        )),
    }
}

struct ContractTensors {
    xh: Tensor,
    qc: Tensor,
    qc_pt: Tensor,
    fcv: Tensor,
    fcv_pt: Tensor,
    yb: Tensor,
    yh: Tensor,
    yh_pt: Tensor,
    c_xh: Tensor,
    c_qc: Tensor,
    c_fcv: Tensor,
    c_yb: Tensor,
}

fn parse_contract_tensors(
    inputs: &Value,
    origin: &str,
) -> Result<ContractTensors, FutureCvWorldError> {
    let get_t = |k: &str| -> Result<Tensor, FutureCvWorldError> {
        let v = require_obj_field(inputs, k, origin).map_err(FutureCvWorldError::from)?;
        parse_f32_tensor(v, k, origin).map_err(FutureCvWorldError::from)
    };
    Ok(ContractTensors {
        xh: get_t("x_hist")?,
        qc: get_t("quality_ctx")?,
        qc_pt: get_t("quality_ctx_perturbed")?,
        fcv: get_t("future_cv")?,
        fcv_pt: get_t("future_cv_perturbed")?,
        yb: get_t("y_baseline")?,
        yh: get_t("y_history")?,
        yh_pt: get_t("y_history_perturbed")?,
        c_xh: get_t("const_x_hist")?,
        c_qc: get_t("const_quality_ctx")?,
        c_fcv: get_t("const_future_cv")?,
        c_yb: get_t("const_y_baseline")?,
    })
}

// ---------------------------------------------------------------------------
// 通用训练运行器（覆盖 PaperAligned / ConcatFusion / OracleZeroed）
// ---------------------------------------------------------------------------

enum PaFamilyModel {
    PaperAligned(FutureCVPaperAlignedWorldModel),
    ConcatFusion(FutureCVPaperAlignedWorldModelConcatFusion),
    OracleZeroed(FutureCVPaperAlignedWorldModelOracleZeroed),
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum PaFamilyKind {
    PaperAligned,
    ConcatFusion,
    OracleZeroed,
}

impl PaFamilyKind {
    fn id(self) -> &'static str {
        match self {
            Self::PaperAligned => PA_ID,
            Self::ConcatFusion => CF_ID,
            Self::OracleZeroed => OZ_ID,
        }
    }

    fn key_weights(self, mixer_type: SequenceMixerType) -> [&'static str; 4] {
        let fusion_key = match self {
            Self::PaperAligned | Self::OracleZeroed => "fusion_attn.out_proj.weight",
            Self::ConcatFusion => "fusion_concat_proj.0.weight",
        };
        let mixer_key = match mixer_type {
            SequenceMixerType::Mamba | SequenceMixerType::Auto => {
                "blocks.0.mixer.mamba.in_proj.weight"
            }
            SequenceMixerType::Gru => "blocks.0.mixer.gru.weight_ih_l0",
            SequenceMixerType::Ffn => "blocks.0.mixer.ffn.0.weight",
        };
        ["hist_proj.weight", fusion_key, mixer_key, "head.4.weight"]
    }

    fn init_model(
        self,
        cfg: FutureCVPaperAlignedConfig,
        spec: &FutureCvInitSpec,
        seed: u64,
    ) -> Result<PaFamilyModel, FutureCvWorldError> {
        match self {
            Self::PaperAligned => Ok(PaFamilyModel::PaperAligned(
                FutureCVPaperAlignedWorldModel::init(cfg, spec, seed)?,
            )),
            Self::ConcatFusion => Ok(PaFamilyModel::ConcatFusion(
                FutureCVPaperAlignedWorldModelConcatFusion::init(cfg, spec, seed)?,
            )),
            Self::OracleZeroed => Ok(PaFamilyModel::OracleZeroed(
                FutureCVPaperAlignedWorldModelOracleZeroed::init(cfg, spec, seed)?,
            )),
        }
    }

    fn load_model(
        self,
        cfg: FutureCVPaperAlignedConfig,
        params: &NamedTensors,
        buffers: Option<&NamedTensors>,
    ) -> Result<PaFamilyModel, FutureCvWorldError> {
        match self {
            Self::PaperAligned => Ok(PaFamilyModel::PaperAligned(
                FutureCVPaperAlignedWorldModel::from_named_and_buffers(cfg, params, buffers)?,
            )),
            Self::ConcatFusion => Ok(PaFamilyModel::ConcatFusion(
                FutureCVPaperAlignedWorldModelConcatFusion::from_named_and_buffers(
                    cfg, params, buffers,
                )?,
            )),
            Self::OracleZeroed => Ok(PaFamilyModel::OracleZeroed(
                FutureCVPaperAlignedWorldModelOracleZeroed::from_named_and_buffers(
                    cfg, params, buffers,
                )?,
            )),
        }
    }
}

impl PaFamilyModel {
    fn weights_sha256(&self) -> Result<String, FutureCvWorldError> {
        match self {
            Self::PaperAligned(m) => m.weights_sha256(),
            Self::ConcatFusion(m) => m.weights_sha256(),
            Self::OracleZeroed(m) => m.weights_sha256(),
        }
    }

    fn named_parameters(&self) -> NamedTensors {
        match self {
            Self::PaperAligned(m) => m.named_parameters(),
            Self::ConcatFusion(m) => m.named_parameters(),
            Self::OracleZeroed(m) => m.named_parameters(),
        }
    }

    fn f32_buffers(&self) -> Result<NamedTensors, FutureCvWorldError> {
        match self {
            Self::PaperAligned(m) => m.f32_buffers(),
            Self::ConcatFusion(m) => m.f32_buffers(),
            Self::OracleZeroed(m) => m.f32_buffers(),
        }
    }

    fn rebind_vars(&mut self, vars: &NamedTensors) -> Result<(), FutureCvWorldError> {
        match self {
            Self::PaperAligned(m) => m.rebind_vars(vars),
            Self::ConcatFusion(m) => m.rebind_vars(vars),
            Self::OracleZeroed(m) => m.rebind_vars(vars),
        }
    }

    fn uses_mamba(&self) -> bool {
        match self {
            Self::PaperAligned(m) => m.uses_mamba(),
            Self::ConcatFusion(m) => m.inner.uses_mamba(),
            Self::OracleZeroed(m) => m.inner.uses_mamba(),
        }
    }

    fn sequence_mixer_type(&self) -> SequenceMixerType {
        match self {
            Self::PaperAligned(m) => m.options.sequence_mixer_type,
            Self::ConcatFusion(m) => m.inner.options.sequence_mixer_type,
            Self::OracleZeroed(m) => m.inner.options.sequence_mixer_type,
        }
    }

    fn forward(
        &self,
        x_hist: &Tensor,
        quality_ctx: &Tensor,
        future_cv: &Tensor,
        y_baseline: Option<&Tensor>,
        y_history: Option<&Tensor>,
    ) -> Result<PaperAlignedOutput, FutureCvWorldError> {
        match self {
            Self::PaperAligned(m) => {
                m.forward(x_hist, quality_ctx, future_cv, y_baseline, y_history)
            }
            Self::ConcatFusion(m) => {
                m.forward(x_hist, quality_ctx, future_cv, y_baseline, y_history)
            }
            Self::OracleZeroed(m) => {
                m.forward(x_hist, quality_ctx, future_cv, y_baseline, y_history)
            }
        }
    }
}

fn run_family_train(
    kind: PaFamilyKind,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, FutureCvWorldError> {
    let origin = kind.id();
    ctx.check().map_err(FutureCvWorldError::from)?;

    let cfg = parse_pa_cfg(inputs, "config", origin)?;
    let values = parse_f64_vec(inputs, "values", origin).map_err(FutureCvWorldError::from)?;
    let seq_len = require_usize(inputs, "seq_len", origin).map_err(FutureCvWorldError::from)?;
    let label_len = require_usize(inputs, "label_len", origin).map_err(FutureCvWorldError::from)?;
    let train_end = require_usize(inputs, "train_end", origin).map_err(FutureCvWorldError::from)?;
    let train_idx =
        parse_usize_vec(inputs, "train_idx", origin).map_err(FutureCvWorldError::from)?;
    let val_idx = parse_usize_vec(inputs, "val_idx", origin).map_err(FutureCvWorldError::from)?;
    let test_idx = parse_usize_vec(inputs, "test_idx", origin).map_err(FutureCvWorldError::from)?;
    let batch_size =
        require_usize(inputs, "batch_size", origin).map_err(FutureCvWorldError::from)?;
    let epochs = require_usize(inputs, "epochs", origin).map_err(FutureCvWorldError::from)?;
    let lr = require_f64(inputs, "lr", origin).map_err(FutureCvWorldError::from)?;
    let adam_eps = require_f64(inputs, "adam_eps", origin).map_err(FutureCvWorldError::from)?;
    let optimizer_name =
        require_str(inputs, "optimizer", origin).map_err(FutureCvWorldError::from)?;
    if optimizer_name != "adam" {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "optimizer",
            origin,
            "当前训练运行器仅支持 adam 优化器",
        ));
    }
    if batch_size == 0 || epochs == 0 {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "budget",
            origin,
            "batch_size 与 epochs 须为正整数",
        ));
    }
    let train_loss_mode =
        require_str(inputs, "train_loss_mode", origin).map_err(FutureCvWorldError::from)?;
    if !matches!(
        train_loss_mode,
        "main_only" | "main_only_fcao_alias" | "main_plus_quality"
    ) {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidConfig,
            "train_loss_mode",
            origin,
            "不支持的训练损失模式",
        ));
    }
    let quality_target_mode =
        require_str(inputs, "quality_target_mode", origin).map_err(FutureCvWorldError::from)?;
    let init_seed = require_u64(inputs, "init_seed", origin).map_err(FutureCvWorldError::from)?;
    let init_spec = parse_init_spec(inputs, origin)?;
    let window_seed_offset =
        require_f64(inputs, "window_seed_offset", origin).map_err(FutureCvWorldError::from)?;
    let missing_key =
        require_str(inputs, "missing_key", origin).map_err(FutureCvWorldError::from)?;

    let (mean, scale, norm) =
        make_norm_series(&values, train_end, origin).map_err(FutureCvWorldError::from)?;
    let wins = build_fcv_windows(
        &norm,
        seq_len,
        cfg.pred_len,
        label_len,
        cfg.n_hist_features,
        cfg.n_future_cv_features,
        cfg.n_quality_features,
        cfg.c_out,
        window_seed_offset,
        origin,
    )?;
    let y_quals = make_quality_targets(&wins.y_mains, quality_target_mode, cfg.pred_len, origin)?;
    let win_count = wins.x_hists.len();
    check_indices(&train_idx, win_count, "train_idx", origin)?;
    check_indices(&val_idx, win_count, "val_idx", origin)?;
    check_indices(&test_idx, win_count, "test_idx", origin)?;

    let mut model = kind.init_model(cfg.clone(), &init_spec, init_seed)?;
    let init_sha = model.weights_sha256()?;
    let bufs = model.f32_buffers()?;
    let mut params = snapshot_params(&model.named_parameters(), origin)?;
    let mut opt = FcvNamedAdam::with_eps(&params, lr, adam_eps, origin)?;

    let mut batch_losses = Vec::new();
    let mut batch_main_losses = Vec::new();
    let mut batch_qual_losses = Vec::new();

    let mut first_md: Option<Value> = None;
    let mut first_qp: Option<Value> = None;
    let mut input_grad: Option<Value> = None;
    let mut fcv_grad: Option<Value> = None;
    let mut fcv_grad_is_none = false;
    let mut first_grad_l2: Option<Map<String, Value>> = None;
    let mut first_updated_l2: Option<Map<String, Value>> = None;
    let mut key_w: Option<Map<String, Value>> = None;

    let mut best_rmse = f64::INFINITY;
    let mut best_epoch: usize = 0;
    let mut best_params: Option<NamedTensors> = None;

    let mut val_main_maes = Vec::with_capacity(epochs);
    let mut val_main_rmses = Vec::with_capacity(epochs);
    let mut val_qual_maes = Vec::with_capacity(epochs);
    let mut val_qual_rmses = Vec::with_capacity(epochs);
    let mut val_total_rmses = Vec::with_capacity(epochs);

    for epoch in 0..epochs {
        ctx.check().map_err(FutureCvWorldError::from)?;
        for chunk in train_idx.chunks(batch_size) {
            ctx.check().map_err(FutureCvWorldError::from)?;
            let bxh = slice_batch_3d(
                &wins.x_hists,
                chunk,
                seq_len,
                cfg.n_hist_features,
                "x_hist",
                origin,
            )?;
            let bq = slice_batch_2d(&wins.q_ctxs, chunk, cfg.n_quality_features, "q_ctx", origin)?;
            let bfcv = slice_batch_3d(
                &wins.f_cvs,
                chunk,
                cfg.pred_len,
                cfg.n_future_cv_features,
                "future_cv",
                origin,
            )?;
            let byb = slice_batch_3d(
                &wins.y_bases,
                chunk,
                cfg.pred_len,
                cfg.c_out,
                "y_baseline",
                origin,
            )?;
            let byh = slice_batch_3d(
                &wins.y_hists,
                chunk,
                label_len,
                cfg.c_out,
                "y_history",
                origin,
            )?;
            let bym = slice_batch_3d(
                &wins.y_mains,
                chunk,
                cfg.pred_len,
                cfg.c_out,
                "y_main",
                origin,
            )?;
            let byq = slice_batch_3d(&y_quals, chunk, cfg.pred_len, 1, "y_qual", origin)?;

            let vars = wrap_leaf_vars(&params, origin)?;
            model.rebind_vars(&vars)?;

            let is_first = first_md.is_none();
            let (out, xh_var_opt, fcv_var_opt) = if is_first {
                let xh_v = Var::from_tensor(&bxh).map_err(|e| fcv_c_err(origin, "bxh_var", e))?;
                let fcv_v =
                    Var::from_tensor(&bfcv).map_err(|e| fcv_c_err(origin, "bfcv_var", e))?;
                let o = model.forward(
                    xh_v.as_tensor(),
                    &bq,
                    fcv_v.as_tensor(),
                    Some(&byb),
                    Some(&byh),
                )?;
                (o, Some(xh_v), Some(fcv_v))
            } else {
                let o = model.forward(&bxh, &bq, &bfcv, Some(&byb), Some(&byh))?;
                (o, None, None)
            };

            let lm = mse_loss(&out.y_main, &bym, origin).map_err(FutureCvWorldError::from)?;
            let lq = mse_loss(&out.y_fcao, &byq, origin).map_err(FutureCvWorldError::from)?;
            let loss = match train_loss_mode {
                "main_plus_quality" => lm.add(&lq).map_err(|e| fcv_c_err(origin, "loss_add", e))?,
                "main_only" | "main_only_fcao_alias" => lm.clone(),
                _ => {
                    return Err(FutureCvWorldError::new(
                        FutureCvWorldErrorKind::InvalidConfig,
                        "train_loss_mode",
                        origin,
                        "不支持的训练损失模式",
                    ));
                }
            };
            let grads = loss
                .backward()
                .map_err(|e| fcv_c_err(origin, "backward", e))?;

            let lm_v = lm
                .to_scalar::<f32>()
                .map_err(|e| fcv_c_err(origin, "lm", e))? as f64;
            let lq_v = lq
                .to_scalar::<f32>()
                .map_err(|e| fcv_c_err(origin, "lq", e))? as f64;
            let l_v = loss
                .to_scalar::<f32>()
                .map_err(|e| fcv_c_err(origin, "loss", e))? as f64;
            batch_main_losses.push(lm_v);
            batch_qual_losses.push(lq_v);
            batch_losses.push(l_v);

            if is_first {
                first_md = Some(
                    tensor_to_json(&out.y_main, origin, "first_main_pred")
                        .map_err(FutureCvWorldError::from)?,
                );
                first_qp = Some(
                    tensor_to_json(&out.y_fcao, origin, "first_quality_pred")
                        .map_err(FutureCvWorldError::from)?,
                );
                let xh_v = xh_var_opt.ok_or_else(|| {
                    FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Core,
                        "input_gradient",
                        origin,
                        "首步缺少输入叶子变量",
                    )
                })?;
                let fcv_v = fcv_var_opt.ok_or_else(|| {
                    FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Core,
                        "future_cv_input_gradient",
                        origin,
                        "首步缺少候选输入叶子变量",
                    )
                })?;
                let ig = grads.get(xh_v.as_tensor()).ok_or_else(|| {
                    FutureCvWorldError::new(
                        FutureCvWorldErrorKind::Tensor,
                        "input_gradient",
                        origin,
                        "首步 x_hist 输入梯度缺失",
                    )
                })?;
                input_grad = Some(
                    tensor_to_json(ig, origin, "input_gradient")
                        .map_err(FutureCvWorldError::from)?,
                );
                match grads.get(fcv_v.as_tensor()) {
                    None => {
                        fcv_grad_is_none = true;
                        let zeros = Tensor::zeros_like(&bfcv)
                            .map_err(|e| fcv_c_err(origin, "fcv_zero_grad", e))?;
                        fcv_grad = Some(
                            tensor_to_json(&zeros, origin, "future_cv_input_gradient")
                                .map_err(FutureCvWorldError::from)?,
                        );
                    }
                    Some(g) => {
                        fcv_grad_is_none = false;
                        fcv_grad = Some(
                            tensor_to_json(g, origin, "future_cv_input_gradient")
                                .map_err(FutureCvWorldError::from)?,
                        );
                    }
                }
                first_grad_l2 = Some(opt.grad_l2_map(&vars, &grads, origin)?);
                let next_params = opt.step_named(&vars, &grads, origin)?;
                first_updated_l2 = Some(opt.param_l2_map(&next_params, origin)?);
                let kw_names = kind.key_weights(model.sequence_mixer_type());
                key_w = Some(collect_key_weights(&next_params, &kw_names, origin)?);
                params = next_params;
            } else {
                params = opt.step_named(&vars, &grads, origin)?;
            }
        }

        // 验证评估
        ctx.check().map_err(FutureCvWorldError::from)?;
        model.rebind_vars(&params)?;
        let vxh = slice_batch_3d(
            &wins.x_hists,
            &val_idx,
            seq_len,
            cfg.n_hist_features,
            "vxh",
            origin,
        )?;
        let vq = slice_batch_2d(&wins.q_ctxs, &val_idx, cfg.n_quality_features, "vq", origin)?;
        let vfcv = slice_batch_3d(
            &wins.f_cvs,
            &val_idx,
            cfg.pred_len,
            cfg.n_future_cv_features,
            "vfcv",
            origin,
        )?;
        let vyb = slice_batch_3d(
            &wins.y_bases,
            &val_idx,
            cfg.pred_len,
            cfg.c_out,
            "vyb",
            origin,
        )?;
        let vyh = slice_batch_3d(&wins.y_hists, &val_idx, label_len, cfg.c_out, "vyh", origin)?;
        let vym = slice_batch_3d(
            &wins.y_mains,
            &val_idx,
            cfg.pred_len,
            cfg.c_out,
            "vym",
            origin,
        )?
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(origin, "vym_scale", e))?;
        let vyq = slice_batch_3d(&y_quals, &val_idx, cfg.pred_len, 1, "vyq", origin)?
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(origin, "vyq_scale", e))?;
        let vout = model.forward(&vxh, &vq, &vfcv, Some(&vyb), Some(&vyh))?;
        let vmp = vout
            .y_main
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(origin, "vmp_scale", e))?;
        let vqp = vout
            .y_fcao
            .affine(scale, mean)
            .map_err(|e| fcv_c_err(origin, "vqp_scale", e))?;
        let (mm, mr) = mae_rmse_f64(&vmp, &vym, origin).map_err(FutureCvWorldError::from)?;
        let (qm, qr) = mae_rmse_f64(&vqp, &vyq, origin).map_err(FutureCvWorldError::from)?;
        let tot_r = mr + qr;
        val_main_maes.push(mm);
        val_main_rmses.push(mr);
        val_qual_maes.push(qm);
        val_qual_rmses.push(qr);
        val_total_rmses.push(tot_r);
        if tot_r < best_rmse {
            best_rmse = tot_r;
            best_epoch = epoch + 1;
            best_params = Some(snapshot_params(&params, origin)?);
        }
    }

    let best = best_params.ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Core,
            "best_state",
            origin,
            "训练未产生有效最佳检查点",
        )
    })?;
    model.rebind_vars(&best)?;

    let txh = slice_batch_3d(
        &wins.x_hists,
        &test_idx,
        seq_len,
        cfg.n_hist_features,
        "txh",
        origin,
    )?;
    let tq = slice_batch_2d(
        &wins.q_ctxs,
        &test_idx,
        cfg.n_quality_features,
        "tq",
        origin,
    )?;
    let tfcv = slice_batch_3d(
        &wins.f_cvs,
        &test_idx,
        cfg.pred_len,
        cfg.n_future_cv_features,
        "tfcv",
        origin,
    )?;
    let tyb = slice_batch_3d(
        &wins.y_bases,
        &test_idx,
        cfg.pred_len,
        cfg.c_out,
        "tyb",
        origin,
    )?;
    let tyh = slice_batch_3d(
        &wins.y_hists,
        &test_idx,
        label_len,
        cfg.c_out,
        "tyh",
        origin,
    )?;
    let tym = slice_batch_3d(
        &wins.y_mains,
        &test_idx,
        cfg.pred_len,
        cfg.c_out,
        "tym",
        origin,
    )?
    .affine(scale, mean)
    .map_err(|e| fcv_c_err(origin, "tym_scale", e))?;
    let tyq = slice_batch_3d(&y_quals, &test_idx, cfg.pred_len, 1, "tyq", origin)?
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(origin, "tyq_scale", e))?;

    let tout = model.forward(&txh, &tq, &tfcv, Some(&tyb), Some(&tyh))?;
    let tmp = tout
        .y_main
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(origin, "tmp_scale", e))?;
    let tqp = tout
        .y_fcao
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(origin, "tqp_scale", e))?;
    let (tmm, tmr) = mae_rmse_f64(&tmp, &tym, origin).map_err(FutureCvWorldError::from)?;
    let (tqm, tqr) = mae_rmse_f64(&tqp, &tyq, origin).map_err(FutureCvWorldError::from)?;

    let reloaded = kind.load_model(cfg.clone(), &best, Some(&bufs))?;
    let rout = reloaded.forward(&txh, &tq, &tfcv, Some(&tyb), Some(&tyh))?;
    let rmp = rout
        .y_main
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(origin, "rmp_scale", e))?;
    let rqp = rout
        .y_fcao
        .affine(scale, mean)
        .map_err(|e| fcv_c_err(origin, "rqp_scale", e))?;

    let uses_mamba = model.uses_mamba();
    let train_compute_layer = if uses_mamba {
        "mamba_ssm_cpu_ref"
    } else {
        "native_pytorch_cpu"
    };

    let mut bad_state = best.clone();
    if bad_state.remove(missing_key).is_none() {
        return Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "missing_key",
            origin,
            "missing_key 不存在于模型参数字典",
        ));
    }
    let miss_err = match kind.load_model(cfg, &bad_state, Some(&bufs)) {
        Ok(_) => "accepted",
        Err(e) if e.kind == FutureCvWorldErrorKind::IncompatibleCheckpoint => "missing_key",
        Err(_) => "error",
    };

    Ok(json!({
        "mean": mean,
        "scale": scale,
        "initial_weights_sha256": init_sha,
        "train_compute_layer": train_compute_layer,
        "train_mamba_ssm_used": uses_mamba,
        "batch_losses": batch_losses,
        "batch_main_losses": batch_main_losses,
        "batch_quality_losses": batch_qual_losses,
        "first_main_pred": first_md.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "first_main_pred", origin, "缺少首步主预测"))?,
        "first_quality_pred": first_qp.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "first_quality_pred", origin, "缺少首步质量预测"))?,
        "input_gradient": input_grad.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "input_gradient", origin, "缺少首步输入梯度"))?,
        "future_cv_input_gradient": fcv_grad.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "future_cv_input_gradient", origin, "缺少首步候选梯度"))?,
        "future_cv_grad_is_none": fcv_grad_is_none,
        "first_grad_l2": Value::Object(first_grad_l2.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "first_grad_l2", origin, "缺少首步梯度范数"))?),
        "first_updated_l2": Value::Object(first_updated_l2.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "first_updated_l2", origin, "缺少首步更新范数"))?),
        "key_updated_weights": Value::Object(key_w.ok_or_else(|| FutureCvWorldError::new(FutureCvWorldErrorKind::Core, "key_updated_weights", origin, "缺少关键更新权重"))?),
        "selected_epoch": best_epoch,
        "val_main_maes": val_main_maes,
        "val_main_rmses": val_main_rmses,
        "val_quality_maes": val_qual_maes,
        "val_quality_rmses": val_qual_rmses,
        "val_total_rmses": val_total_rmses,
        "test_main_pred": tensor_to_json(&tmp, origin, "test_main_pred").map_err(FutureCvWorldError::from)?,
        "test_quality_pred": tensor_to_json(&tqp, origin, "test_quality_pred").map_err(FutureCvWorldError::from)?,
        "test_main_mae": tmm,
        "test_main_rmse": tmr,
        "test_quality_mae": tqm,
        "test_quality_rmse": tqr,
        "reloaded_test_main_pred": tensor_to_json(&rmp, origin, "reloaded_test_main_pred").map_err(FutureCvWorldError::from)?,
        "reloaded_test_quality_pred": tensor_to_json(&rqp, origin, "reloaded_test_quality_pred").map_err(FutureCvWorldError::from)?,
        "missing_key_error": miss_err,
    }))
}

// ---------------------------------------------------------------------------
// 1. FutureCVPaperAlignedWorldModel 运行器
// ---------------------------------------------------------------------------

fn run_paper_aligned_contract(
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    let origin = PA_ID;
    let base_raw = require_obj_field(inputs, "config", origin).map_err(FutureCvWorldError::from)?;
    let base_cfg = parse_pa_cfg(inputs, "config", origin)?;
    let cfg_gru = parse_pa_cfg(inputs, "config_gru", origin)?;
    let cfg_ffn = parse_pa_cfg(inputs, "config_ffn", origin)?;
    let cfg_hyb = parse_pa_cfg(inputs, "config_hybrid", origin)?;
    let cfg_nocv = parse_pa_cfg(inputs, "config_no_cv_branch", origin)?;
    let cfg_noq = parse_pa_cfg(inputs, "config_no_quality_ctx", origin)?;
    let cfg_nodwt = parse_pa_cfg(inputs, "config_no_dwt_gp", origin)?;
    let cfg_noar = parse_pa_cfg(inputs, "config_no_attn_res", origin)?;
    let cfg_nomoe = parse_pa_cfg(inputs, "config_no_moe", origin)?;
    let cfg_th = parse_pa_cfg(inputs, "config_target_hist", origin)?;
    let cfg_sc = parse_pa_cfg(inputs, "config_shortcut", origin)?;
    let cfg_sc_zm = parse_pa_cfg(inputs, "config_shortcut_zero_match", origin)?;
    let cfg_sc_zd = parse_pa_cfg(inputs, "config_shortcut_zero_default", origin)?;
    let cfg_pre = parse_pa_cfg(inputs, "config_pretrain", origin)?;

    let seed = require_u64(inputs, "init_seed", origin).map_err(FutureCvWorldError::from)?;
    let spec = parse_init_spec(inputs, origin)?;
    let t = parse_contract_tensors(inputs, origin)?;

    let m = FutureCVPaperAlignedWorldModel::init(base_cfg.clone(), &spec, seed)?;
    let m_gru = FutureCVPaperAlignedWorldModel::init(cfg_gru, &spec, seed)?;
    let m_ffn = FutureCVPaperAlignedWorldModel::init(cfg_ffn, &spec, seed)?;
    let m_hyb = FutureCVPaperAlignedWorldModel::init(cfg_hyb, &spec, seed)?;
    let m_nocv = FutureCVPaperAlignedWorldModel::init(cfg_nocv, &spec, seed)?;
    let m_noq = FutureCVPaperAlignedWorldModel::init(cfg_noq, &spec, seed)?;
    let m_nodwt = FutureCVPaperAlignedWorldModel::init(cfg_nodwt, &spec, seed)?;
    let m_noar = FutureCVPaperAlignedWorldModel::init(cfg_noar, &spec, seed)?;
    let m_nomoe = FutureCVPaperAlignedWorldModel::init(cfg_nomoe, &spec, seed)?;
    let m_th = FutureCVPaperAlignedWorldModel::init(cfg_th, &spec, seed)?;
    let m_sc = FutureCVPaperAlignedWorldModel::init(cfg_sc, &spec, seed)?;
    let m_pre = FutureCVPaperAlignedWorldModel::init(cfg_pre, &spec, seed)?;

    let out = m.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let out_h = m.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh_pt))?;
    let out_nb = m.forward(&t.xh, &t.qc, &t.fcv, None, Some(&t.yh))?;
    let out_pt = m.forward(&t.xh, &t.qc, &t.fcv_pt, Some(&t.yb), Some(&t.yh))?;
    let gru_out = m_gru.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let ffn_out = m_ffn.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let hyb_out = m_hyb.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let nocv_out = m_nocv.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let nocv_out_pt = m_nocv.forward(&t.xh, &t.qc, &t.fcv_pt, Some(&t.yb), Some(&t.yh))?;
    let noq_out = m_noq.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let noq_out_pt = m_noq.forward(&t.xh, &t.qc_pt, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let nodwt_out = m_nodwt.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let noar_out = m_noar.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let nomoe_out = m_nomoe.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let th_out = m_th.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let th_out_pt = m_th.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh_pt))?;
    let sc_out = m_sc.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let sc_delta = sc_out
        .world_model_shortcut_delta_output
        .as_ref()
        .ok_or_else(|| {
            FutureCvWorldError::new(
                FutureCvWorldErrorKind::Core,
                "shortcut_delta_aux",
                origin,
                "缺少 residual_shortcut 辅助输出",
            )
        })?;
    let _pre_out = m_pre.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let c_out = m.forward(&t.c_xh, &t.c_qc, &t.c_fcv, Some(&t.c_yb), None)?;

    let alias_expected = fcao_alias_from_main(&out.y_main, origin)?;
    let alias_exact = tensors_bit_equal(&out.y_fcao, &alias_expected, origin, "fcao_alias")
        .map_err(FutureCvWorldError::from)?;
    let hidden_inv = max_abs_diff(&out.y_main, &out_h.y_main, origin, "hidden_inv_m")? == 0.0
        && max_abs_diff(&out.y_fcao, &out_h.y_fcao, origin, "hidden_inv_f")? == 0.0;
    let pert_diff = max_abs_diff(&out.y_main, &out_pt.y_main, origin, "pert_diff")?;
    let cv_sens = pert_diff > 1e-4;
    let nocv_inv = max_abs_diff(&nocv_out.y_main, &nocv_out_pt.y_main, origin, "nocv_inv")? == 0.0;
    let noq_inv = max_abs_diff(&noq_out.y_main, &noq_out_pt.y_main, origin, "noq_inv")? == 0.0;
    let th_diff = max_abs_diff(&th_out.y_main, &th_out_pt.y_main, origin, "th_diff")?;
    let th_sens = th_diff > 5e-5;

    let m_sc_zm =
        FutureCVPaperAlignedWorldModel::init_with_residual_policy(cfg_sc_zm, &spec, seed)?;
    let m_sc_zd =
        FutureCVPaperAlignedWorldModel::init_with_residual_policy(cfg_sc_zd, &spec, seed)?;
    let zm_out = m_sc_zm.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let zd_out = m_sc_zd.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let zm_eq_base = max_abs_diff(&zm_out.y_main, &t.yb, origin, "zm_eq_base")? == 0.0;
    let zd_diff_base = max_abs_diff(&zd_out.y_main, &t.yb, origin, "zd_diff_base")? > 1e-4;

    // 反向可达性校验
    let mut m_bwd = FutureCVPaperAlignedWorldModel::init(base_cfg, &spec, seed)?;
    let bwd_vars = wrap_leaf_vars(&m_bwd.named_parameters(), origin)?;
    m_bwd.rebind_vars(&bwd_vars)?;
    let xh_r = Var::from_tensor(&t.xh).map_err(|e| fcv_c_err(origin, "xh_r", e))?;
    let fcv_r = Var::from_tensor(&t.fcv).map_err(|e| fcv_c_err(origin, "fcv_r", e))?;
    let b_out = m_bwd.forward(
        xh_r.as_tensor(),
        &t.qc,
        fcv_r.as_tensor(),
        Some(&t.yb),
        Some(&t.yh),
    )?;
    let grads = b_out
        .y_main
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| fcv_c_err(origin, "bwd", e))?;
    let bwd_ok = match (grads.get(xh_r.as_tensor()), grads.get(fcv_r.as_tensor())) {
        (Some(gx), Some(gf)) => {
            tensor_all_finite(gx, origin, "gx").map_err(FutureCvWorldError::from)?
                && abs_sum_f64(gx, origin, "gx")? > 0.0
                && tensor_all_finite(gf, origin, "gf").map_err(FutureCvWorldError::from)?
                && abs_sum_f64(gf, origin, "gf")? > 0.0
        }
        _ => false,
    };

    let err_mm = expect_invalid_cfg(
        base_raw,
        "main_output_mode",
        json!("residual"),
        "invalid_main_output_mode",
        origin,
    )?;
    let err_bl = expect_invalid_cfg(
        base_raw,
        "hybrid_direct_residual_blend",
        json!(1.2),
        "invalid_hybrid_direct_residual_blend",
        origin,
    )?;
    let err_th = expect_invalid_cfg(
        base_raw,
        "target_history_encoder_type",
        json!("bad"),
        "invalid_target_history_encoder_type",
        origin,
    )?;
    let err_rhi = expect_invalid_cfg(
        base_raw,
        "residual_head_init",
        json!("bad"),
        "invalid_residual_head_init",
        origin,
    )?;
    let err_rsi = expect_invalid_cfg(
        base_raw,
        "residual_shortcut_init",
        json!("bad"),
        "invalid_residual_shortcut_init",
        origin,
    )?;
    let err_sm = expect_invalid_cfg(
        base_raw,
        "world_model_mixer_safe_mode",
        json!("bad"),
        "invalid_safe_mode",
        origin,
    )?;
    let err_seq = expect_invalid_cfg(
        base_raw,
        "sequence_mixer_type",
        json!("bad"),
        "invalid_sequence_mixer_type",
        origin,
    )?;
    let err_fut = expect_invalid_cfg(
        base_raw,
        "future_mixer_type",
        json!("bad"),
        "invalid_future_mixer_type",
        origin,
    )?;
    let err_ab = expect_invalid_cfg(
        base_raw,
        "attention_backend",
        json!("bad"),
        "invalid_attention_backend",
        origin,
    )?;

    let bad_yb = Tensor::zeros((2, 3, 3), DType::F32, &Device::Cpu)
        .map_err(|e| fcv_c_err(origin, "bad_yb", e))?;
    let err_bs = match m.forward(&t.xh, &t.qc, &t.fcv, Some(&bad_yb), None) {
        Err(e)
            if e.kind == FutureCvWorldErrorKind::InvalidInput
                && e.reason == "baseline_shape_mismatch" =>
        {
            e.reason
        }
        _ => {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::Core,
                "y_baseline",
                origin,
                "基线形状不匹配未被按预期拦截",
            ));
        }
    };

    let const_all_finite = tensor_all_finite(&c_out.y_main, origin, "c_ym")
        .map_err(FutureCvWorldError::from)?
        && tensor_all_finite(&c_out.y_fcao, origin, "c_yf").map_err(FutureCvWorldError::from)?;
    let respond_eligible = cv_sens && m.can_respond();
    let non_responsive_rejected = m_nocv.require_respond().is_err();

    let mut out_map = Map::new();
    out_map.insert("compute_layer".into(), json!("mamba_ssm_cpu_ref"));
    out_map.insert("mamba_ssm_used".into(), json!(true));
    out_map.insert("pinned_mamba_ssm_rev".into(), json!(PINNED_MAMBA_SSM_REV));
    out_map.insert("gru_compute_layer".into(), json!("native_pytorch_cpu"));
    out_map.insert("gru_mamba_ssm_used".into(), json!(false));
    out_map.insert("cuda_fast_path_used".into(), json!(false));
    out_map.insert("backward_reachable".into(), json!(bwd_ok));
    out_map.insert("const_all_finite".into(), json!(const_all_finite));
    out_map.insert("quality_axis".into(), json!("fcao_alias_last_channel"));
    out_map.insert("fcao_alias_exact".into(), json!(alias_exact));
    out_map.insert("pretrain_returns_single".into(), json!(false));
    out_map.insert("hidden_future_invariant".into(), json!(hidden_inv));
    out_map.insert("future_cv_sensitive".into(), json!(cv_sens));
    out_map.insert("respond_eligible".into(), json!(respond_eligible));
    out_map.insert(
        "non_responsive_rejected".into(),
        json!(non_responsive_rejected),
    );
    for (k, tensor) in [
        ("mamba_y_main", &out.y_main),
        ("mamba_y_fcao", &out.y_fcao),
        ("gru_y_main", &gru_out.y_main),
        ("gru_y_fcao", &gru_out.y_fcao),
        ("ffn_y_main", &ffn_out.y_main),
        ("ffn_y_fcao", &ffn_out.y_fcao),
        ("hybrid_y_main", &hyb_out.y_main),
        ("no_baseline_y_main", &out_nb.y_main),
        ("perturbed_y_main", &out_pt.y_main),
        ("no_cv_branch_y_main", &nocv_out.y_main),
        ("no_quality_ctx_y_main", &noq_out.y_main),
        ("no_dwt_gp_y_main", &nodwt_out.y_main),
        ("no_attn_res_y_main", &noar_out.y_main),
        ("no_moe_y_main", &nomoe_out.y_main),
        ("target_hist_y_main", &th_out.y_main),
        ("target_hist_perturbed_y_main", &th_out_pt.y_main),
        ("shortcut_y_main", &sc_out.y_main),
        ("shortcut_delta_aux", sc_delta),
        ("const_y_main", &c_out.y_main),
        ("const_y_fcao", &c_out.y_fcao),
    ] {
        out_map.insert(
            k.into(),
            tensor_to_json(tensor, origin, k).map_err(FutureCvWorldError::from)?,
        );
    }
    out_map.insert("future_cv_pert_max_diff".into(), json!(pert_diff));
    out_map.insert("no_cv_branch_future_invariant".into(), json!(nocv_inv));
    out_map.insert("no_quality_ctx_invariant".into(), json!(noq_inv));
    out_map.insert("target_hist_sensitive".into(), json!(th_sens));
    out_map.insert(
        "zero_head_match_shortcut_equals_baseline".into(),
        json!(zm_eq_base),
    );
    out_map.insert(
        "zero_head_default_shortcut_differs_baseline".into(),
        json!(zd_diff_base),
    );
    out_map.insert("invalid_main_mode_error".into(), json!(err_mm));
    out_map.insert("invalid_hybrid_blend_error".into(), json!(err_bl));
    out_map.insert("invalid_target_hist_error".into(), json!(err_th));
    out_map.insert("invalid_residual_head_init_error".into(), json!(err_rhi));
    out_map.insert(
        "invalid_residual_shortcut_init_error".into(),
        json!(err_rsi),
    );
    out_map.insert("invalid_safe_mode_error".into(), json!(err_sm));
    out_map.insert("invalid_seq_mixer_error".into(), json!(err_seq));
    out_map.insert("invalid_future_mixer_error".into(), json!(err_fut));
    out_map.insert("invalid_attn_backend_error".into(), json!(err_ab));
    out_map.insert("bad_baseline_shape_error".into(), json!(err_bs));
    Ok(Value::Object(out_map))
}

fn run_paper_aligned_mixer_and_moe(
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    let origin = PA_ID;
    let base_cfg = parse_pa_cfg(inputs, "config", origin)?;
    let cfg_gru = parse_pa_cfg(inputs, "config_gru", origin)?;
    let cfg_ffn = parse_pa_cfg(inputs, "config_ffn", origin)?;
    let seed = require_u64(inputs, "init_seed", origin).map_err(FutureCvWorldError::from)?;
    let spec = parse_init_spec(inputs, origin)?;
    let split_at = require_usize(inputs, "split_at", origin).map_err(FutureCvWorldError::from)?;
    let scan_t = parse_f32_tensor(
        require_obj_field(inputs, "x", origin).map_err(FutureCvWorldError::from)?,
        "x",
        origin,
    )
    .map_err(FutureCvWorldError::from)?;
    let xh = parse_f32_tensor(
        require_obj_field(inputs, "x_hist", origin).map_err(FutureCvWorldError::from)?,
        "x_hist",
        origin,
    )
    .map_err(FutureCvWorldError::from)?;
    let qc = parse_f32_tensor(
        require_obj_field(inputs, "quality_ctx", origin).map_err(FutureCvWorldError::from)?,
        "quality_ctx",
        origin,
    )
    .map_err(FutureCvWorldError::from)?;

    let m = FutureCVPaperAlignedWorldModel::init(base_cfg, &spec, seed)?;
    let m_gru = FutureCVPaperAlignedWorldModel::init(cfg_gru, &spec, seed)?;
    let m_ffn = FutureCVPaperAlignedWorldModel::init(cfg_ffn, &spec, seed)?;

    let b0 = m.blocks.first().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Core,
            "blocks.0",
            origin,
            "模型缺少第 0 层骨干块",
        )
    })?;
    let b1 = m.blocks.get(1).ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Core,
            "blocks.1",
            origin,
            "模型缺少第 1 层骨干块",
        )
    })?;
    let mamba = b0.mixer.mamba.as_ref().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Core,
            "blocks.0.mixer.mamba",
            origin,
            "模型第 0 层混合器未启用 Mamba",
        )
    })?;

    let mut out = check_mamba_scan_chunk(mamba, &scan_t, split_at, origin)?;
    let moe_res = check_lightweight_moe(&b0.moe, &scan_t, origin)?;
    out.extend(moe_res);

    let xh_t = xh
        .permute((0, 2, 1))
        .and_then(|v| v.contiguous())
        .map_err(|e| fcv_c_err(origin, "xh_t", e))?;
    let (h_low, h_high) = m.hist_dwt.forward(&xh_t, origin)?;
    let dwt_shapes = json!([h_low.dims(), h_high.dims()]);
    let dyn_adj = m.build_dynamic_adjacency(&qc, origin)?;
    let scaled_scan = scan_t
        .affine(0.5, 0.1)
        .map_err(|e| fcv_c_err(origin, "ar_scaled", e))?;
    let ar_sources =
        Tensor::stack(&[&scan_t, &scaled_scan], 0).map_err(|e| fcv_c_err(origin, "ar_src", e))?;
    let ar_out = b1.attn_res.forward(&ar_sources, origin, "attn_res")?;

    let mx_mamba = b0.mixer.forward(&scan_t, origin, "mx_mamba")?;
    let b0_gru = m_gru.blocks.first().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Core,
            "gru.blocks.0",
            origin,
            "GRU 模型缺少第 0 层骨干块",
        )
    })?;
    let b0_ffn = m_ffn.blocks.first().ok_or_else(|| {
        FutureCvWorldError::new(
            FutureCvWorldErrorKind::Core,
            "ffn.blocks.0",
            origin,
            "FFN 模型缺少第 0 层骨干块",
        )
    })?;
    let mx_gru = b0_gru.mixer.forward(&scan_t, origin, "mx_gru")?;
    let mx_ffn = b0_ffn.mixer.forward(&scan_t, origin, "mx_ffn")?;
    let mamba_vs_gru_diff = max_abs_diff(&mx_mamba, &mx_gru, origin, "mamba_vs_gru_diff")?;

    out.insert("dwt_shapes".into(), dwt_shapes);
    out.insert(
        "dynamic_adj".into(),
        tensor_to_json(&dyn_adj, origin, "dynamic_adj").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "attn_res_out".into(),
        tensor_to_json(&ar_out, origin, "attn_res_out").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "mixer_mamba_out".into(),
        tensor_to_json(&mx_mamba, origin, "mixer_mamba_out").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "mixer_gru_out".into(),
        tensor_to_json(&mx_gru, origin, "mixer_gru_out").map_err(FutureCvWorldError::from)?,
    );
    out.insert(
        "mixer_ffn_out".into(),
        tensor_to_json(&mx_ffn, origin, "mixer_ffn_out").map_err(FutureCvWorldError::from)?,
    );
    out.insert("mamba_vs_gru_diff".into(), json!(mamba_vs_gru_diff));
    Ok(Value::Object(out))
}

pub fn run_paper_aligned_case(
    branch: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, FutureCvWorldError> {
    match branch {
        "contract" => run_paper_aligned_contract(inputs, ctx),
        "mixer_and_moe" => run_paper_aligned_mixer_and_moe(inputs, ctx),
        "train_401" | "train_402" | "train_403" => {
            run_family_train(PaFamilyKind::PaperAligned, inputs, ctx)
        }
        _ => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "branch",
            PA_ID,
            "不支持的 FutureCVPaperAlignedWorldModel 参考分支",
        )),
    }
}

// ---------------------------------------------------------------------------
// 2. FutureCVPaperAlignedWorldModelConcatFusion 运行器
// ---------------------------------------------------------------------------

fn run_concat_fusion_contract(
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    let origin = CF_ID;
    let base_cfg = parse_pa_cfg(inputs, "config", origin)?;
    let cfg_gru = parse_pa_cfg(inputs, "config_gru", origin)?;
    let cfg_hyb = parse_pa_cfg(inputs, "config_hybrid", origin)?;
    let cfg_pre = parse_pa_cfg(inputs, "config_pretrain", origin)?;
    let seed = require_u64(inputs, "init_seed", origin).map_err(FutureCvWorldError::from)?;
    let spec = parse_init_spec(inputs, origin)?;
    let t = parse_contract_tensors(inputs, origin)?;

    let m = FutureCVPaperAlignedWorldModelConcatFusion::init(base_cfg.clone(), &spec, seed)?;
    let m_gru = FutureCVPaperAlignedWorldModelConcatFusion::init(cfg_gru, &spec, seed)?;
    let m_hyb = FutureCVPaperAlignedWorldModelConcatFusion::init(cfg_hyb, &spec, seed)?;
    let m_pre = FutureCVPaperAlignedWorldModelConcatFusion::init(cfg_pre, &spec, seed)?;

    let mut cfg_nocv = base_cfg.clone();
    cfg_nocv.enable_future_cv_branch = false;
    let m_nocv = FutureCVPaperAlignedWorldModelConcatFusion::init(cfg_nocv, &spec, seed)?;

    let has_fusion_attn = m.has_fusion_attn();
    let removed_from_sd = !m
        .named_parameters()
        .keys()
        .any(|k| k.starts_with("fusion_attn."));
    let has_concat_proj = m.has_fusion_concat_proj();

    let adj = m.inner.build_dynamic_adjacency(&t.qc, origin)?;
    let z_hist = m.inner.encode_history(&t.xh, &adj, origin)?;
    let z_cv = m.inner.encode_future_cv(&t.fcv, origin)?;
    let fused = m.inner.fuse(&z_cv, &z_hist, origin)?;

    // 独立逐公式验证逐时间步 concat 融合完全一致
    let (batch, horizon, d_model) = z_cv.dims3().map_err(|e| fcv_c_err(origin, "z_cv", e))?;
    let expected_fused = match &m.inner.fusion {
        FusionStage::ConcatProj { fc0, fc3 } => {
            let pooled = z_hist
                .mean_keepdim(1)
                .and_then(|v| v.broadcast_as((batch, horizon, d_model)))
                .and_then(|v| v.contiguous())
                .map_err(|e| fcv_c_err(origin, "expected_pool", e))?;
            let cat = Tensor::cat(&[&z_cv, &pooled], 2)
                .map_err(|e| fcv_c_err(origin, "expected_cat", e))?;
            let h = fc0
                .forward(&cat, origin, "exp_fc0")?
                .gelu_erf()
                .map_err(|e| fcv_c_err(origin, "exp_gelu", e))?;
            let p = fc3.forward(&h, origin, "exp_fc3")?;
            let s = z_cv.add(&p).map_err(|e| fcv_c_err(origin, "exp_add", e))?;
            m.inner.fusion_ln.forward(&s, origin, "exp_ln")?
        }
        FusionStage::CrossAttn(_) => {
            return Err(FutureCvWorldError::new(
                FutureCvWorldErrorKind::Core,
                "fusion",
                origin,
                "ConcatFusion 不应包含 fusion_attn",
            ));
        }
    };
    let stepwise_exact = max_abs_diff(&fused, &expected_fused, origin, "stepwise_fuse")? == 0.0;

    let out = m.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let out_h = m.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh_pt))?;
    let out_nb = m.forward(&t.xh, &t.qc, &t.fcv, None, Some(&t.yh))?;
    let out_pt = m.forward(&t.xh, &t.qc, &t.fcv_pt, Some(&t.yb), Some(&t.yh))?;
    let gru_out = m_gru.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let hyb_out = m_hyb.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let _pre_out = m_pre.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let c_out = m.forward(&t.c_xh, &t.c_qc, &t.c_fcv, Some(&t.c_yb), None)?;

    let alias_expected = fcao_alias_from_main(&out.y_main, origin)?;
    let alias_exact = tensors_bit_equal(&out.y_fcao, &alias_expected, origin, "fcao_alias")
        .map_err(FutureCvWorldError::from)?;
    let hidden_inv = max_abs_diff(&out.y_main, &out_h.y_main, origin, "hidden_inv_m")? == 0.0
        && max_abs_diff(&out.y_fcao, &out_h.y_fcao, origin, "hidden_inv_f")? == 0.0;
    let pert_diff = max_abs_diff(&out.y_main, &out_pt.y_main, origin, "pert_diff")?;
    let cv_sens = pert_diff > 1e-4;

    let mut m_bwd = FutureCVPaperAlignedWorldModelConcatFusion::init(base_cfg, &spec, seed)?;
    let bwd_vars = wrap_leaf_vars(&m_bwd.named_parameters(), origin)?;
    m_bwd.rebind_vars(&bwd_vars)?;
    let xh_r = Var::from_tensor(&t.xh).map_err(|e| fcv_c_err(origin, "xh_r", e))?;
    let fcv_r = Var::from_tensor(&t.fcv).map_err(|e| fcv_c_err(origin, "fcv_r", e))?;
    let b_out = m_bwd.forward(
        xh_r.as_tensor(),
        &t.qc,
        fcv_r.as_tensor(),
        Some(&t.yb),
        Some(&t.yh),
    )?;
    let grads = b_out
        .y_main
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| fcv_c_err(origin, "bwd", e))?;
    let bwd_ok = match (grads.get(xh_r.as_tensor()), grads.get(fcv_r.as_tensor())) {
        (Some(gx), Some(gf)) => {
            tensor_all_finite(gx, origin, "gx").map_err(FutureCvWorldError::from)?
                && abs_sum_f64(gx, origin, "gx")? > 0.0
                && tensor_all_finite(gf, origin, "gf").map_err(FutureCvWorldError::from)?
                && abs_sum_f64(gf, origin, "gf")? > 0.0
        }
        _ => false,
    };

    let const_all_finite = tensor_all_finite(&c_out.y_main, origin, "c_ym")
        .map_err(FutureCvWorldError::from)?
        && tensor_all_finite(&c_out.y_fcao, origin, "c_yf").map_err(FutureCvWorldError::from)?;

    Ok(json!({
        "compute_layer": "mamba_ssm_cpu_ref",
        "mamba_ssm_used": true,
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "gru_compute_layer": "native_pytorch_cpu",
        "gru_mamba_ssm_used": false,
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "const_all_finite": const_all_finite,
        "quality_axis": "fcao_alias_last_channel",
        "fcao_alias_exact": alias_exact,
        "pretrain_returns_single": false,
        "hidden_future_invariant": hidden_inv,
        "future_cv_sensitive": cv_sens,
        "respond_eligible": cv_sens && m.can_respond(),
        "non_responsive_rejected": m_nocv.require_respond().is_err(),
        "has_fusion_attn": has_fusion_attn,
        "fusion_attn_removed_from_state_dict": removed_from_sd,
        "has_fusion_concat_proj": has_concat_proj,
        "stepwise_concat_fuse_exact": stepwise_exact,
        "fused_repr": tensor_to_json(&fused, origin, "fused_repr").map_err(FutureCvWorldError::from)?,
        "mamba_y_main": tensor_to_json(&out.y_main, origin, "mamba_y_main").map_err(FutureCvWorldError::from)?,
        "mamba_y_fcao": tensor_to_json(&out.y_fcao, origin, "mamba_y_fcao").map_err(FutureCvWorldError::from)?,
        "gru_y_main": tensor_to_json(&gru_out.y_main, origin, "gru_y_main").map_err(FutureCvWorldError::from)?,
        "gru_y_fcao": tensor_to_json(&gru_out.y_fcao, origin, "gru_y_fcao").map_err(FutureCvWorldError::from)?,
        "hybrid_y_main": tensor_to_json(&hyb_out.y_main, origin, "hybrid_y_main").map_err(FutureCvWorldError::from)?,
        "no_baseline_y_main": tensor_to_json(&out_nb.y_main, origin, "no_baseline_y_main").map_err(FutureCvWorldError::from)?,
        "perturbed_y_main": tensor_to_json(&out_pt.y_main, origin, "perturbed_y_main").map_err(FutureCvWorldError::from)?,
        "future_cv_pert_max_diff": pert_diff,
        "const_y_main": tensor_to_json(&c_out.y_main, origin, "const_y_main").map_err(FutureCvWorldError::from)?,
        "const_y_fcao": tensor_to_json(&c_out.y_fcao, origin, "const_y_fcao").map_err(FutureCvWorldError::from)?,
    }))
}

pub fn run_concat_fusion_case(
    branch: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, FutureCvWorldError> {
    match branch {
        "contract" => run_concat_fusion_contract(inputs, ctx),
        "train_401" | "train_402" | "train_403" => {
            run_family_train(PaFamilyKind::ConcatFusion, inputs, ctx)
        }
        _ => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "branch",
            CF_ID,
            "不支持的 FutureCVPaperAlignedWorldModelConcatFusion 参考分支",
        )),
    }
}

// ---------------------------------------------------------------------------
// 3. FutureCVPaperAlignedWorldModelOracleZeroed 运行器（负对照）
// ---------------------------------------------------------------------------

fn run_oracle_zeroed_contract(
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, FutureCvWorldError> {
    ctx.check().map_err(FutureCvWorldError::from)?;
    let origin = OZ_ID;
    let base_cfg = parse_pa_cfg(inputs, "config", origin)?;
    let cfg_gru = parse_pa_cfg(inputs, "config_gru", origin)?;
    let cfg_hyb = parse_pa_cfg(inputs, "config_hybrid", origin)?;
    let cfg_sc = parse_pa_cfg(inputs, "config_shortcut", origin)?;
    let cfg_pre = parse_pa_cfg(inputs, "config_pretrain", origin)?;
    let seed = require_u64(inputs, "init_seed", origin).map_err(FutureCvWorldError::from)?;
    let spec = parse_init_spec(inputs, origin)?;
    let t = parse_contract_tensors(inputs, origin)?;

    let (batch, seq_len, _) = t.xh.dims3().map_err(|e| fcv_c_err(origin, "x_hist", e))?;
    let horizon = t
        .fcv
        .dim(1)
        .map_err(|e| fcv_c_err(origin, "future_cv", e))?;
    let n_cv = base_cfg.n_future_cv_features;
    let last_cv =
        t.xh.narrow(1, seq_len - 1, 1)
            .and_then(|v| v.narrow(2, 0, n_cv))
            .and_then(|v| v.broadcast_as((batch, horizon, n_cv)))
            .and_then(|v| v.contiguous())
            .map_err(|e| fcv_c_err(origin, "last_cv", e))?;
    let last_cv_nonzero = min_abs_f32(&last_cv, origin, "last_cv")? > 0.05;

    let m = FutureCVPaperAlignedWorldModelOracleZeroed::init(base_cfg.clone(), &spec, seed)?;
    let m_parent = FutureCVPaperAlignedWorldModel::init(base_cfg.clone(), &spec, seed)?;
    let m_gru = FutureCVPaperAlignedWorldModelOracleZeroed::init(cfg_gru, &spec, seed)?;
    let m_hyb = FutureCVPaperAlignedWorldModelOracleZeroed::init(cfg_hyb, &spec, seed)?;
    let m_sc = FutureCVPaperAlignedWorldModelOracleZeroed::init(cfg_sc.clone(), &spec, seed)?;
    let m_parent_sc = FutureCVPaperAlignedWorldModel::init(cfg_sc, &spec, seed)?;
    let m_pre = FutureCVPaperAlignedWorldModelOracleZeroed::init(cfg_pre, &spec, seed)?;

    let out = m.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let out_h = m.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh_pt))?;
    let out_nb = m.forward(&t.xh, &t.qc, &t.fcv, None, Some(&t.yh))?;
    let out_pt = m.forward(&t.xh, &t.qc, &t.fcv_pt, Some(&t.yb), Some(&t.yh))?;
    let parent_last = m_parent.forward(&t.xh, &t.qc, &last_cv, Some(&t.yb), Some(&t.yh))?;

    let sc_oz = m_sc.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let sc_parent_last = m_parent_sc.forward(&t.xh, &t.qc, &last_cv, Some(&t.yb), Some(&t.yh))?;
    let zeros_fcv = Tensor::zeros_like(&t.fcv).map_err(|e| fcv_c_err(origin, "zeros_fcv", e))?;
    let sc_parent_zeros =
        m_parent_sc.forward(&t.xh, &t.qc, &zeros_fcv, Some(&t.yb), Some(&t.yh))?;

    let gru_out = m_gru.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let hyb_out = m_hyb.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let _pre_out = m_pre.forward(&t.xh, &t.qc, &t.fcv, Some(&t.yb), Some(&t.yh))?;
    let c_out = m.forward(&t.c_xh, &t.c_qc, &t.c_fcv, Some(&t.c_yb), None)?;

    let alias_expected = fcao_alias_from_main(&out.y_main, origin)?;
    let alias_exact = tensors_bit_equal(&out.y_fcao, &alias_expected, origin, "fcao_alias")
        .map_err(FutureCvWorldError::from)?;
    let hidden_inv = max_abs_diff(&out.y_main, &out_h.y_main, origin, "hidden_inv_m")? == 0.0
        && max_abs_diff(&out.y_fcao, &out_h.y_fcao, origin, "hidden_inv_f")? == 0.0;
    let pert_diff = max_abs_diff(&out.y_main, &out_pt.y_main, origin, "pert_diff")?;
    let cv_sens = pert_diff > 1e-6;
    let matches_parent_last =
        max_abs_diff(&out.y_main, &parent_last.y_main, origin, "match_parent_m")? == 0.0
            && max_abs_diff(&out.y_fcao, &parent_last.y_fcao, origin, "match_parent_f")? == 0.0;
    let sc_matches_last = max_abs_diff(
        &sc_oz.y_main,
        &sc_parent_last.y_main,
        origin,
        "sc_match_last",
    )? == 0.0;
    let sc_vs_zeros_diff = max_abs_diff(
        &sc_oz.y_main,
        &sc_parent_zeros.y_main,
        origin,
        "sc_vs_zeros_diff",
    )?;
    let sc_differs_zeros = sc_vs_zeros_diff > 1e-4;

    // 反向可达：x_hist / quality_ctx 有梯度，future_cv 无梯度（grad is None）
    let mut m_bwd = FutureCVPaperAlignedWorldModelOracleZeroed::init(base_cfg, &spec, seed)?;
    let bwd_vars = wrap_leaf_vars(&m_bwd.named_parameters(), origin)?;
    m_bwd.rebind_vars(&bwd_vars)?;
    let xh_r = Var::from_tensor(&t.xh).map_err(|e| fcv_c_err(origin, "xh_r", e))?;
    let qc_r = Var::from_tensor(&t.qc).map_err(|e| fcv_c_err(origin, "qc_r", e))?;
    let fcv_r = Var::from_tensor(&t.fcv).map_err(|e| fcv_c_err(origin, "fcv_r", e))?;
    let b_out = m_bwd.forward(
        xh_r.as_tensor(),
        qc_r.as_tensor(),
        fcv_r.as_tensor(),
        Some(&t.yb),
        Some(&t.yh),
    )?;
    let grads = b_out
        .y_main
        .sum_all()
        .and_then(|s| s.backward())
        .map_err(|e| fcv_c_err(origin, "bwd", e))?;
    let fcv_grad_none = grads.get(fcv_r.as_tensor()).is_none();
    let bwd_ok = match (grads.get(xh_r.as_tensor()), grads.get(qc_r.as_tensor())) {
        (Some(gx), Some(gq)) => {
            tensor_all_finite(gx, origin, "gx").map_err(FutureCvWorldError::from)?
                && abs_sum_f64(gx, origin, "gx")? > 0.0
                && tensor_all_finite(gq, origin, "gq").map_err(FutureCvWorldError::from)?
                && abs_sum_f64(gq, origin, "gq")? > 0.0
        }
        _ => false,
    };

    let const_all_finite = tensor_all_finite(&c_out.y_main, origin, "c_ym")
        .map_err(FutureCvWorldError::from)?
        && tensor_all_finite(&c_out.y_fcao, origin, "c_yf").map_err(FutureCvWorldError::from)?;
    let _ = tensor_max_abs(&out.y_main, origin, "y_main_check")?;

    Ok(json!({
        "compute_layer": "mamba_ssm_cpu_ref",
        "mamba_ssm_used": true,
        "pinned_mamba_ssm_rev": PINNED_MAMBA_SSM_REV,
        "gru_compute_layer": "native_pytorch_cpu",
        "gru_mamba_ssm_used": false,
        "cuda_fast_path_used": false,
        "backward_reachable": bwd_ok,
        "const_all_finite": const_all_finite,
        "quality_axis": "fcao_alias_last_channel",
        "fcao_alias_exact": alias_exact,
        "pretrain_returns_single": false,
        "hidden_future_invariant": hidden_inv,
        "last_cv_nonzero": last_cv_nonzero,
        "matches_parent_with_last_cv": matches_parent_last,
        "shortcut_matches_parent_with_last_cv": sc_matches_last,
        "shortcut_differs_from_all_zeros_cv": sc_differs_zeros,
        "shortcut_vs_all_zeros_diff": sc_vs_zeros_diff,
        "future_cv_grad_is_none": fcv_grad_none,
        "future_cv_sensitive": cv_sens,
        "respond_eligible": m.can_respond(),
        "non_responsive_rejected": m.require_respond().is_err(),
        "mamba_y_main": tensor_to_json(&out.y_main, origin, "mamba_y_main").map_err(FutureCvWorldError::from)?,
        "mamba_y_fcao": tensor_to_json(&out.y_fcao, origin, "mamba_y_fcao").map_err(FutureCvWorldError::from)?,
        "gru_y_main": tensor_to_json(&gru_out.y_main, origin, "gru_y_main").map_err(FutureCvWorldError::from)?,
        "gru_y_fcao": tensor_to_json(&gru_out.y_fcao, origin, "gru_y_fcao").map_err(FutureCvWorldError::from)?,
        "hybrid_y_main": tensor_to_json(&hyb_out.y_main, origin, "hybrid_y_main").map_err(FutureCvWorldError::from)?,
        "no_baseline_y_main": tensor_to_json(&out_nb.y_main, origin, "no_baseline_y_main").map_err(FutureCvWorldError::from)?,
        "perturbed_y_main": tensor_to_json(&out_pt.y_main, origin, "perturbed_y_main").map_err(FutureCvWorldError::from)?,
        "future_cv_pert_max_diff": pert_diff,
        "const_y_main": tensor_to_json(&c_out.y_main, origin, "const_y_main").map_err(FutureCvWorldError::from)?,
        "const_y_fcao": tensor_to_json(&c_out.y_fcao, origin, "const_y_fcao").map_err(FutureCvWorldError::from)?,
    }))
}

pub fn run_oracle_zeroed_case(
    branch: &str,
    inputs: &Value,
    ctx: &RunContext,
) -> Result<Value, FutureCvWorldError> {
    match branch {
        "contract" => run_oracle_zeroed_contract(inputs, ctx),
        "train_401" | "train_402" | "train_403" => {
            run_family_train(PaFamilyKind::OracleZeroed, inputs, ctx)
        }
        _ => Err(FutureCvWorldError::new(
            FutureCvWorldErrorKind::InvalidInput,
            "branch",
            OZ_ID,
            "不支持的 FutureCVPaperAlignedWorldModelOracleZeroed 参考分支",
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use its_core::RunContext;
    use its_models::future_cv::FutureCvErrorKind;
    use its_models::future_cv_world::paper_aligned::{
        FutureCVPaperAlignedConfig, FutureCVPaperAlignedWorldModelOracleZeroed,
    };
    use its_models::future_cv_world::{
        FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID, FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
        FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID, FutureCvInitSpec, FutureCvWorldErrorKind,
    };
    use serde_json::{Value, json};

    use super::{run_concat_fusion_case, run_oracle_zeroed_case, run_paper_aligned_case};

    fn compare_numeric(path: &str, expected: &Value, actual: &Value, atol: f64, rtol: f64) {
        match (expected, actual) {
            (Value::Number(e), Value::Number(a)) => {
                let ev = e.as_f64().expect("expected 须为有限 f64");
                let av = a.as_f64().expect("actual 须为有限 f64");
                assert!(av.is_finite(), "{path}: actual 非有限值");
                let diff = (av - ev).abs();
                let limit = atol + rtol * ev.abs();
                assert!(
                    diff <= limit,
                    "{path}: 超出容差 diff={diff:.6e} > limit={limit:.6e} (expected={ev:.8e}, actual={av:.8e}, atol={atol}, rtol={rtol})"
                );
            }
            (Value::Array(ea), Value::Array(aa)) => {
                assert_eq!(ea.len(), aa.len(), "{path}: 数组长度不匹配");
                for (i, (ev, av)) in ea.iter().zip(aa.iter()).enumerate() {
                    compare_numeric(&format!("{path}[{i}]"), ev, av, atol, rtol);
                }
            }
            (Value::Object(eo), Value::Object(ao)) => {
                let ek: BTreeSet<&str> = eo.keys().map(String::as_str).collect();
                let ak: BTreeSet<&str> = ao.keys().map(String::as_str).collect();
                assert_eq!(ek, ak, "{path}: 映射键集合不匹配");
                for (k, ev) in eo {
                    compare_numeric(&format!("{path}.{k}"), ev, &ao[k], atol, rtol);
                }
            }
            _ => panic!("{path}: 数值节点类型不匹配 expected={expected} actual={actual}"),
        }
    }

    fn find_rule<'a>(rules: &'a Value, id: &str, output: &str, binding_unit: &str) -> &'a Value {
        let unit = match binding_unit {
            "sample" | "metric" => rules["sample_units"]["synthetic"]
                .as_str()
                .expect("sample_units.synthetic 缺失"),
            other => other,
        };
        let mut matched = rules["rules"]
            .as_array()
            .expect("rules 须为数组")
            .iter()
            .filter(|r| {
                r["id"] == id
                    && r["output"] == output
                    && r["unit"] == unit
                    && r["device"] == "cpu"
                    && r["precision"] == "float32"
                    && r["task"] == "long_term_forecast"
            });
        let rule = matched
            .next()
            .unwrap_or_else(|| panic!("未找到规则：id={id}, output={output}, unit={unit}"));
        assert!(
            matched.next().is_none(),
            "命中多条规则：id={id}, output={output}, unit={unit}"
        );
        rule
    }

    fn assert_model_branches(
        id: &str,
        expected_branches: &[&str],
        runner: fn(
            &str,
            &Value,
            &RunContext,
        ) -> Result<Value, its_models::future_cv_world::FutureCvWorldError>,
    ) {
        let reference: Value =
            serde_json::from_str(include_str!("../../../../evidence/references/26.json"))
                .expect("解析 evidence/references/26.json 失败");
        let rules: Value =
            serde_json::from_str(include_str!("../../../../evidence/rules/4.0.1-cpu-9.json"))
                .expect("解析 evidence/rules/4.0.1-cpu-9.json 失败");

        let exact_set: BTreeSet<&str> = rules["exact"]
            .as_array()
            .expect("exact 须为数组")
            .iter()
            .map(|v| v.as_str().expect("exact 元素须为字符串"))
            .collect();
        let bindings = rules["tickets"]["26"]["bindings"][id]
            .as_object()
            .unwrap_or_else(|| panic!("缺少 {id} bindings"));
        let item = reference["items"][id]
            .as_object()
            .unwrap_or_else(|| panic!("26.json 缺少 {id} 条目"));
        assert_eq!(item.len(), expected_branches.len(), "{id} 分支总数不符");

        let ctx = RunContext::new(256 << 20, None);
        for &branch in expected_branches {
            let case = &item[branch];
            let actual = runner(branch, &case["inputs"], &ctx)
                .unwrap_or_else(|e| panic!("{id}/{branch} 执行失败：{e}"));
            let actual_obj = actual
                .as_object()
                .unwrap_or_else(|| panic!("{id}/{branch} 输出须为对象"));
            let expected_obj = case["outputs"]
                .as_object()
                .unwrap_or_else(|| panic!("{id}/{branch} 参考输出须为对象"));

            let act_keys: BTreeSet<&str> = actual_obj.keys().map(String::as_str).collect();
            let exp_keys: BTreeSet<&str> = expected_obj.keys().map(String::as_str).collect();
            assert_eq!(act_keys, exp_keys, "{id}/{branch} 输出键集合与参考不符");

            for (key, exp_val) in expected_obj {
                let binding_unit = bindings
                    .get(key)
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("bindings 缺少键 {id}/{key}"));
                let act_val = &actual_obj[key];
                let path = format!("{id}/{branch}.{key}");
                if binding_unit == "exact" {
                    assert!(
                        exact_set.contains(key.as_str()),
                        "{path} 标记为 exact 但未登记在 rules.exact"
                    );
                    assert_eq!(act_val, exp_val, "{path} 精确项不匹配");
                } else {
                    let rule = find_rule(&rules, id, key, binding_unit);
                    let atol = rule["atol"].as_f64().expect("atol 缺失");
                    let rtol = rule["rtol"].as_f64().expect("rtol 缺失");
                    compare_numeric(&path, exp_val, act_val, atol, rtol);
                }
            }

            if branch.starts_with("train_") {
                assert_eq!(
                    actual_obj["initial_weights_sha256"],
                    expected_obj["initial_weights_sha256"]
                );
                assert_eq!(
                    actual_obj["test_main_pred"],
                    actual_obj["reloaded_test_main_pred"]
                );
                assert_eq!(
                    actual_obj["test_quality_pred"],
                    actual_obj["reloaded_test_quality_pred"]
                );
            }
        }
    }

    #[test]
    fn paper_aligned_all_five_frozen_branches_match_reference_and_rules() {
        assert_model_branches(
            FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID,
            &[
                "contract",
                "mixer_and_moe",
                "train_401",
                "train_402",
                "train_403",
            ],
            run_paper_aligned_case,
        );
    }

    #[test]
    fn concat_fusion_all_four_frozen_branches_match_reference_and_rules() {
        assert_model_branches(
            FUTURE_CV_PAPER_ALIGNED_CONCAT_FUSION_ID,
            &["contract", "train_401", "train_402", "train_403"],
            run_concat_fusion_case,
        );
    }

    #[test]
    fn oracle_zeroed_all_four_frozen_branches_match_reference_and_rules() {
        assert_model_branches(
            FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
            &["contract", "train_401", "train_402", "train_403"],
            run_oracle_zeroed_case,
        );
    }

    #[test]
    fn unknown_branches_do_not_echo_and_oracle_zeroed_rejects_respond() {
        use std::time::{Duration, Instant};

        use candle_core::{DType, Device, Tensor};
        use its_models::future_cv::FutureCvInputs;
        use its_models::future_cv_world::FutureCvWorldModel;
        use its_models::future_cv_world::paper_aligned::{
            FutureCVPaperAlignedWorldModel, FutureCVPaperAlignedWorldModelConcatFusion,
        };

        let ctx = RunContext::new(64 << 20, None);
        let secret = "__secret_unknown_branch_token__";
        for runner in [
            run_paper_aligned_case as fn(&str, &Value, &RunContext) -> Result<Value, _>,
            run_concat_fusion_case,
            run_oracle_zeroed_case,
        ] {
            let err = runner(secret, &json!({}), &ctx).unwrap_err();
            assert_eq!(err.kind, FutureCvWorldErrorKind::InvalidInput);
            assert!(!err.reason.contains(secret));
        }

        let reference: Value =
            serde_json::from_str(include_str!("../../../../evidence/references/26.json"))
                .expect("解析 26.json 失败");
        let cfg_raw = &reference["items"][FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID]["contract"]["inputs"]
            ["config"];
        let cfg = FutureCVPaperAlignedConfig::from_json_checked(
            cfg_raw,
            FUTURE_CV_PAPER_ALIGNED_ORACLE_ZEROED_ID,
        )
        .expect("配置合法");
        let spec = FutureCvInitSpec::default();
        let oz = FutureCVPaperAlignedWorldModelOracleZeroed::init(cfg.clone(), &spec, 401)
            .expect("初始化成功");
        assert!(!oz.can_respond());
        let resp_err = oz.require_respond().unwrap_err();
        assert_eq!(resp_err.kind, FutureCvErrorKind::UnsupportedCapability);

        // PaperAligned / ConcatFusion 正常配置支持 Respond，缺缓冲区键和 NaN 权重必须拒载
        let pa = FutureCVPaperAlignedWorldModel::init(cfg.clone(), &spec, 401).expect("pa");
        let cf =
            FutureCVPaperAlignedWorldModelConcatFusion::init(cfg.clone(), &spec, 401).expect("cf");
        let xh = Tensor::ones((1, 12, 5), DType::F32, &Device::Cpu).expect("xh");
        let qc = Tensor::ones((1, 3), DType::F32, &Device::Cpu).expect("qc");
        let fcv = Tensor::ones((1, 4, 2), DType::F32, &Device::Cpu).expect("fcv");
        let inp = FutureCvInputs::new(&xh, &qc, &fcv, None, None);
        assert!(
            pa.require_respond()
                .expect("pa respond")
                .respond_forward(&inp)
                .is_ok()
        );
        assert!(
            cf.require_respond()
                .expect("cf respond")
                .respond_forward(&inp)
                .is_ok()
        );

        let pa_params = pa.named_parameters();
        let mut pa_bufs = pa.f32_buffers().expect("bufs");
        assert_eq!(
            pa_bufs.keys().cloned().collect::<BTreeSet<_>>(),
            FutureCVPaperAlignedWorldModel::expected_buffer_keys()
        );
        let reloaded = FutureCVPaperAlignedWorldModel::from_named_and_buffers(
            cfg.clone(),
            &pa_params,
            Some(&pa_bufs),
        )
        .expect("reload ok");
        assert_eq!(
            pa.weights_sha256().expect("sha1"),
            reloaded.weights_sha256().expect("sha2")
        );

        pa_bufs.remove("hist_idwt.lo_r");
        let buf_err = FutureCVPaperAlignedWorldModel::from_named_and_buffers(
            cfg.clone(),
            &pa_params,
            Some(&pa_bufs),
        )
        .unwrap_err();
        assert_eq!(buf_err.kind, FutureCvWorldErrorKind::IncompatibleCheckpoint);

        let mut nan_params = pa_params;
        nan_params.insert(
            "hist_revin.affine_bias".to_owned(),
            Tensor::from_vec(vec![f32::NAN; 5], 5, &Device::Cpu).expect("nan"),
        );
        let nan_err =
            FutureCVPaperAlignedWorldModel::from_named_and_buffers(cfg, &nan_params, None)
                .unwrap_err();
        assert_eq!(nan_err.kind, FutureCvWorldErrorKind::IncompatibleCheckpoint);

        // 过期 deadline 立即中断并返回 deadline_exceeded
        let expired = RunContext::new(64 << 20, Some(Instant::now()));
        std::thread::sleep(Duration::from_millis(2));
        let tr_in =
            &reference["items"][FUTURE_CV_PAPER_ALIGNED_WORLD_MODEL_ID]["train_401"]["inputs"];
        let dl_err = run_paper_aligned_case("train_401", tr_in, &expired).unwrap_err();
        assert_eq!(dl_err.to_core_error().code, "deadline_exceeded");

        // 未知 train_loss_mode 返回 InvalidConfig，未知 missing_key 返回 InvalidInput
        let mut bad_loss_in = tr_in.clone();
        bad_loss_in["train_loss_mode"] = json!("bogus_loss_mode");
        assert_eq!(
            run_paper_aligned_case("train_401", &bad_loss_in, &ctx)
                .unwrap_err()
                .kind,
            FutureCvWorldErrorKind::InvalidConfig
        );

        let mut bad_key_in = tr_in.clone();
        bad_key_in["missing_key"] = json!("nonexistent.parameter.key");
        assert_eq!(
            run_paper_aligned_case("train_401", &bad_key_in, &ctx)
                .unwrap_err()
                .kind,
            FutureCvWorldErrorKind::InvalidInput
        );

        // strict_gru 配置下动态报告 native_pytorch_cpu / train_mamba_ssm_used=false
        let mut gru_train_in = tr_in.clone();
        gru_train_in["config"]["world_model_mixer_safe_mode"] = json!("strict_gru");
        gru_train_in["epochs"] = json!(1);
        gru_train_in["missing_key"] = json!("hist_proj.weight");
        let gru_out = run_paper_aligned_case("train_401", &gru_train_in, &ctx).unwrap();
        assert_eq!(gru_out["train_compute_layer"], json!("native_pytorch_cpu"));
        assert_eq!(gru_out["train_mamba_ssm_used"], json!(false));
    }
}
