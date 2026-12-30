#![cfg(any(feature = "ridge", feature = "dlinear"))]

use its_core::RunContext;
use its_runtime::publication::{Contract, Network, Predictor, Validation};

#[test]
fn malformed_verifier_arguments_never_echo_paths_or_write_a_digest() {
    for (hash, budget) in [
        ("A".repeat(64), "100"),
        ("0".repeat(63), "100"),
        ("0".repeat(64), "+100"),
    ] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_its-verify"))
            .args(["private-location", &hash, budget])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert_eq!(output.stderr, b"invalid_arguments\n");
    }
}

#[cfg(feature = "ridge")]
mod ridge {
    use super::*;
    use its_models::ridge::{RidgeModel, RidgePlan, Solver, Standardize, Structure};

    fn structure() -> Structure {
        Structure {
            seq_len: 1,
            pred_len: 1,
            target_columns: vec!["温度".into()],
            alpha: 1.,
            fit_intercept: true,
            solver: Solver::Svd,
        }
    }

    fn contract() -> Contract {
        Contract {
            role: "出口温度预测".into(),
            units: vec!["℃".into()],
            period_ms: 1000,
            network: Network::Ridge {
                columns: vec!["温度".into()],
                structure: structure(),
            },
        }
    }

    fn constant(value: f64, ctx: &RunContext) -> RidgeModel {
        let transform = Standardize::fit(&[vec![2.], vec![6.]], [0, 2], ctx).unwrap();
        RidgePlan::new(vec!["温度".into()], structure(), transform, ctx)
            .unwrap()
            .fit(&[-1., 1.], &[value; 2], ctx)
            .unwrap()
    }

    #[test]
    fn only_named_business_and_model_fields_are_accepted() {
        use serde_json::json;

        let value = serde_json::to_value(contract()).unwrap();
        assert_eq!(
            serde_json::from_value::<Contract>(value.clone()).unwrap(),
            contract()
        );
        let mut unknown = value.clone();
        unknown["network"]["device"] = json!("cuda");
        let mut positional = value.clone();
        positional["network"]["structure"] = json!([1, 1, ["温度"], 1., true, "svd"]);
        for malformed in [
            unknown,
            positional,
            json!(["出口温度预测", ["℃"], 1000, value["network"]]),
        ] {
            assert!(serde_json::from_value::<Contract>(malformed).is_err());
        }
    }

    #[test]
    fn no_partial_winner_on_invalid_validation_or_late_cancellation() {
        let ctx = RunContext::new(1 << 20, None);
        let model = constant(0., &ctx);
        let contract = contract();
        let choice = ("model", Predictor::Ridge(&model));
        let run = RunContext::new(1 << 20, None);
        let validation = |input, target| Validation { input, target };
        for (input, target, field) in [
            (&[][..], &[4.][..], "input"),
            (&[1., 2.], &[4.], "target"),
            (&[1.], &[f64::INFINITY], "target"),
            (&[1.], &[f64::MAX], "mse"),
            (&[f64::NAN], &[4.], "windows"),
        ] {
            let err = contract
                .select([choice], validation(input, target), &run)
                .unwrap_err();
            assert_eq!(err.field, field);
            assert_eq!(run.used_bytes(), 0);
        }
        let candidates = std::iter::once(choice).chain(std::iter::from_fn(|| {
            run.cancel();
            None
        }));
        let err = contract
            .select(candidates, validation(&[1.], &[4.]), &run)
            .unwrap_err();
        assert_eq!(err.code, "cancelled");
        assert_eq!(run.used_bytes(), 0);
    }

    #[test]
    fn applies_input_statistics_and_restores_each_target_by_name() {
        let ctx = RunContext::new(1 << 20, None);
        let columns = || vec!["温度".into(), "压力".into()];
        let layout = || Structure {
            alpha: 0.,
            fit_intercept: false,
            target_columns: vec!["压力".into(), "温度".into()],
            ..structure()
        };
        let transform = Standardize::fit(&[vec![2., 10.], vec![6., 30.]], [0, 2], &ctx).unwrap();
        let model = RidgePlan::new(columns(), layout(), transform, &ctx)
            .unwrap()
            .fit(&[1., 0., 0., 1.], &[2., 3., -1., 4.], &ctx)
            .unwrap();
        let mut axes = columns();
        for swapped in [false, true] {
            if swapped {
                axes.reverse();
            }
            let config = Contract {
                units: vec!["℃".into(), "Pa".into()],
                network: Network::Ridge {
                    columns: axes.clone(),
                    structure: layout(),
                },
                ..contract()
            };
            // 标准化为 [1, -1] 后预测 [3, -1]，按压力、温度分别反变换。
            let choice = config.select(
                [("two", Predictor::Ridge(&model))],
                Validation {
                    input: &[6., 10.],
                    target: &[50., 2.],
                },
                &ctx,
            );
            if swapped {
                assert_eq!(choice.unwrap_err().field, "columns");
            } else {
                assert!(choice.unwrap().mse() < 1e-24);
            }
        }
    }

    #[test]
    fn small_residuals_decide_the_winner_in_either_window_order() {
        let ctx = RunContext::new(1 << 20, None);
        let contract = contract();
        let zero = constant(-2., &ctx);
        let one = constant(-1.5, &ctx);
        // 两个大残差的平方和相同，其余窗口的平方和分别为 24 和 9。
        let mut target = [1.; 23];
        target[..2].copy_from_slice(&[100_000_000., -99_999_999.]);
        target[22] = -2.;
        for reversed in [false, true] {
            if reversed {
                target.reverse();
            }
            let best = contract
                .select(
                    [
                        ("zero", Predictor::Ridge(&zero)),
                        ("one", Predictor::Ridge(&one)),
                    ],
                    Validation {
                        input: &[4.; 23],
                        target: &target,
                    },
                    &ctx,
                )
                .unwrap();
            assert_eq!(best.run_id(), "one");
        }
    }

    #[test]
    fn squared_residuals_do_not_reverse_the_choice_at_large_offsets() {
        let ctx = RunContext::new(1 << 20, None);
        let contract = contract();
        let zero = constant(-2., &ctx);
        let one = constant(-1.5, &ctx);
        // 对称的大目标贡献 2x² 和 2x²+2，另两个窗口贡献 1.25 和 0.25。
        for x in [1e8, 1e16, 1e40] {
            let mut target = [x, -x, 1., 0.5];
            for _ in 0..2 {
                let selected = contract
                    .select(
                        [
                            ("one", Predictor::Ridge(&one)),
                            ("zero", Predictor::Ridge(&zero)),
                        ],
                        Validation {
                            input: &[4.; 4],
                            target: &target,
                        },
                        &ctx,
                    )
                    .unwrap();
                assert_eq!(selected.run_id(), "zero", "target={target:?}");
                target.reverse();
            }
        }
    }

    #[test]
    fn mse_rounds_once_after_division_including_subnormal_ties() {
        let ctx = RunContext::new(1 << 20, None);
        let contract = contract();
        let zero = constant(-2., &ctx);
        let tiny = 2f64.powi(-537);
        for (target, expected) in [
            (&[1., 0., 0.][..], 1. / 3.),
            (&[2f64.powi(512), 0.], 2f64.powi(1023)),
            (&[tiny, 0.], 0.),
            (&[tiny, 2. * tiny], f64::from_bits(2)),
            (&[tiny, tiny, tiny, 0.], f64::from_bits(1)),
        ] {
            let choice = contract
                .select(
                    [("zero", Predictor::Ridge(&zero))],
                    Validation {
                        input: &[4.; 4][..target.len()],
                        target,
                    },
                    &ctx,
                )
                .unwrap();
            assert_eq!(choice.mse(), expected);
        }
    }

    #[test]
    fn selects_on_all_raw_targets_and_keeps_first_minimum() {
        let ctx = RunContext::new(1 << 20, None);
        let contract = contract();
        // 均值 4、标准差 2，标准化空间的常量 0 和 1 分别还原为 4 和 6。
        let four = constant(0., &ctx);
        let six = constant(1., &ctx);
        let best = contract
            .select(
                [
                    ("four", Predictor::Ridge(&four)),
                    ("six", Predictor::Ridge(&six)),
                    ("another-six", Predictor::Ridge(&six)),
                ],
                Validation {
                    input: &[2., 6.],
                    target: &[6., 8.],
                },
                &ctx,
            )
            .unwrap();
        assert_eq!(best.run_id(), "six");
        assert_eq!(best.mse(), 2.);
    }
}

#[cfg(feature = "dlinear")]
mod dlinear {
    use super::*;
    use candle_core::{Device, Tensor};
    use its_models::dlinear::{Config, DLinear, Named};

    fn model() -> DLinear {
        let mut weights = Named::new();
        for branch in ["Linear_Seasonal", "Linear_Trend"] {
            weights.insert(
                format!("{branch}.weight"),
                Tensor::new(&[[0f32, 1.], [1., 0.]], &Device::Cpu).unwrap(),
            );
            weights.insert(
                format!("{branch}.bias"),
                Tensor::new(&[0f32, 0.], &Device::Cpu).unwrap(),
            );
        }
        DLinear::from_named(
            Config {
                seq_len: 2,
                pred_len: 2,
                moving_avg: 1,
                individual: false,
                channels: vec!["进口".into(), "出口".into()],
            },
            weights,
        )
        .unwrap()
    }

    fn contract(model: &DLinear) -> Contract {
        Contract {
            role: "温度预测".into(),
            units: vec!["℃".into(); model.config().channels.len()],
            period_ms: 500,
            network: Network::DLinear {
                config: model.config().clone(),
            },
        }
    }

    #[test]
    fn rejects_reordered_channels_overflow_and_insufficient_workspace() {
        let model = model();
        let valid = contract(&model);
        let run = RunContext::new(1 << 20, None);
        let score = |contract: &Contract, value, ctx: &RunContext| {
            contract
                .select(
                    [("cpu", Predictor::DLinear(&model))],
                    Validation {
                        input: &[value, 1., 2., 3.],
                        target: &[2., 3., 0., 1.],
                    },
                    ctx,
                )
                .unwrap_err()
        };
        let mut wrong = model.config().clone();
        wrong.channels.swap(0, 1);
        let swapped = Contract {
            network: Network::DLinear { config: wrong },
            ..contract(&model)
        };
        assert_eq!(score(&swapped, 0., &run).field, "network");
        assert_eq!(score(&valid, f64::MAX, &run).field, "input");
        assert_eq!(run.used_bytes(), 0);
        let small = RunContext::new(16, None);
        assert_eq!(score(&valid, 0., &small).code, "resource_exhausted");
        assert_eq!(small.used_bytes(), 0);
    }

    #[test]
    fn compares_mixed_scale_errors_before_rounding_and_keeps_the_first_tie() {
        let biased = |bias: [f32; 4]| {
            let mut weights = Named::new();
            for (branch, values) in [("Linear_Seasonal", bias), ("Linear_Trend", [0.; 4])] {
                weights.insert(
                    format!("{branch}.weight"),
                    Tensor::new(&[[0f32; 1]; 4], &Device::Cpu).unwrap(),
                );
                weights.insert(
                    format!("{branch}.bias"),
                    Tensor::new(&values, &Device::Cpu).unwrap(),
                );
            }
            DLinear::from_named(
                Config {
                    seq_len: 1,
                    pred_len: 4,
                    moving_avg: 1,
                    individual: false,
                    channels: vec!["出口".into()],
                },
                weights,
            )
            .unwrap()
        };
        let large = 100_000_000.;
        let first = biased([1., 1., large, 0.]);
        let tied = biased([large, 1., 1., 0.]);
        let worse = biased([large, 1., 1., 1.]);
        let contract = contract(&first);
        let ctx = RunContext::new(1 << 20, None);
        let select = |models| {
            contract
                .select(
                    models,
                    Validation {
                        input: &[0.],
                        target: &[0.; 4],
                    },
                    &ctx,
                )
                .unwrap()
        };
        let best = select([
            ("first", Predictor::DLinear(&first)),
            ("worse", Predictor::DLinear(&worse)),
            ("tied", Predictor::DLinear(&tied)),
        ]);
        assert_eq!(best.run_id(), "first");
        assert_eq!(best.mse(), 2_500_000_000_000_000.5);

        // 末位的 1 不足以改变舍入后的均方误差，仍决定候选优劣。
        let extra = biased([large, 1., 0., 0.]);
        let exact = biased([large, 0., 0., 0.]);
        let best = select([
            ("extra", Predictor::DLinear(&extra)),
            ("exact", Predictor::DLinear(&exact)),
            ("tied", Predictor::DLinear(&tied)),
        ]);
        assert_eq!(best.run_id(), "exact");
    }

    #[test]
    fn scores_cpu_predictions_in_batch_step_channel_order() {
        let model = model();
        let contract = contract(&model);
        let ctx = RunContext::new(1 << 20, None);
        // 两路投影均反转两步历史。第一个数转为 f32 时舍入，末项误差为 2。
        let best = contract
            .select(
                [("cpu", Predictor::DLinear(&model))],
                Validation {
                    input: &[16777217., 2., 3., 4., 5., 6., 7., 8.],
                    target: &[3., 4., 16777216., 2., 7., 8., 5., 8.],
                },
                &ctx,
            )
            .unwrap();
        assert_eq!(best.mse(), 0.5);
        assert_eq!(ctx.used_bytes(), 0);
    }
}
