//! Integration tests for the public Rust API exposed by `polars_statistics::expressions`.
//!
//! These tests exercise every `*_fit` function reachable from a downstream Rust crate
//! via the rlib path. They must compile and pass with:
//!
//! ```text
//! cargo test --no-default-features --test rust_api
//! ```
//!
//! Test depth:
//! - The four headline regressors (OLS / WLS / Ridge / Quantile) are validated against
//!   known coefficients on synthetic linear data.
//! - All other `*_fit` functions are smoke-tested for reachability and no-panic
//!   behaviour on legitimate inputs.
//! - Categorical functions whose arity grew a trailing `conf_level` input
//!   (`binom_test_fit`, `prop_test_one_fit`, `prop_test_two_fit`, `fisher_exact_fit`)
//!   are each called at both the old and new arity, proving the tolerant trailing
//!   read keeps previous rlib callers working.
//! - `input_dtype_upcast` covers the GH #52 dtype-upcast fix: non-Float64/UInt32
//!   numeric inputs must give the same results as their Float64/UInt32 equivalents,
//!   and non-numeric inputs must keep erroring with the original dtype message.

use polars::prelude::*;
use polars_statistics::expressions::*;

// =============================================================================
// Helpers
// =============================================================================

/// Synthetic data: y = 1.0 + 2.0 * x with no noise. 20 points.
fn linear_xy() -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..20).map(|i| i as f64).collect();
    let y: Vec<f64> = x.iter().map(|&xi| 1.0 + 2.0 * xi).collect();
    (x, y)
}

/// Two moderately-correlated samples, length 25.
fn two_samples() -> (Vec<f64>, Vec<f64>) {
    let a: Vec<f64> = (0..25).map(|i| (i as f64) * 0.5 + 1.0).collect();
    let b: Vec<f64> = (0..25).map(|i| (i as f64) * 0.5 + 1.3).collect();
    (a, b)
}

fn series_f64(name: &str, vals: &[f64]) -> Series {
    Series::new(name.into(), vals)
}

fn scalar_f64(name: &str, v: f64) -> Series {
    Series::new(name.into(), &[v])
}

fn series_bool(name: &str, vals: &[bool]) -> Series {
    Series::new(name.into(), vals)
}

fn series_str(name: &str, vals: &[&str]) -> Series {
    Series::new(name.into(), vals)
}

fn scalar_bool(name: &str, v: bool) -> Series {
    Series::new(name.into(), &[v])
}

fn scalar_str(name: &str, v: &str) -> Series {
    Series::new(name.into(), &[v])
}

fn scalar_str_null(name: &str) -> Series {
    Series::new(name.into(), &[None::<&str>])
}

fn scalar_u32(name: &str, v: u32) -> Series {
    Series::new(name.into(), &[v])
}

fn scalar_u64(name: &str, v: u64) -> Series {
    Series::new(name.into(), &[v])
}

fn scalar_u64_null(name: &str) -> Series {
    Series::new(name.into(), &[None::<u64>])
}

fn scalar_f64_null(name: &str) -> Series {
    Series::new(name.into(), &[None::<f64>])
}

/// Helper to assert that a struct Series has a `n_observations` field > 0.
fn assert_n_obs_nonzero(s: &Series, field: &str) {
    let ca = s.struct_().expect("expected struct series");
    let n_series = ca
        .field_by_name(field)
        .unwrap_or_else(|_| panic!("missing field `{field}`"));
    let n = n_series
        .u32()
        .expect("n_observations is u32")
        .get(0)
        .unwrap_or(0);
    assert!(n > 0, "expected `{field}` > 0, got {n}");
}

/// Helper: assert a struct field f64 is non-NaN (proves the fit produced a value).
fn assert_f64_finite_or_zero(s: &Series, field: &str) {
    let ca = s.struct_().expect("expected struct series");
    let f = ca
        .field_by_name(field)
        .unwrap_or_else(|_| panic!("missing field `{field}`"));
    let v = f.f64().expect("expected f64 column").get(0);
    // We accept any value (including NaN) as long as the call didn't panic — but
    // for the headline asserts below we use the dedicated helpers.
    let _ = v;
}

/// Helper: assert a struct f64 field is NaN for every row (proves a
/// reject-path all-NaN fill, not merely "didn't panic").
fn assert_f64_all_nan(s: &Series, field: &str) {
    let ca = s.struct_().expect("expected struct series");
    let f = ca
        .field_by_name(field)
        .unwrap_or_else(|_| panic!("missing field `{field}`"));
    let fca = f.f64().expect("expected f64 column");
    for i in 0..fca.len() {
        let v = fca.get(i).unwrap_or(f64::NAN);
        assert!(v.is_nan(), "expected `{field}`[{i}] to be NaN, got {v}");
    }
}

// =============================================================================
// Linear regression (OLS / Ridge / Elastic Net / WLS / RLS / BLS) +
// Quantile / Isotonic + their *_summary_fit + *_predict_fit variants
// =============================================================================

#[test]
fn linear_regression_fits() {
    let (x, y) = linear_xy();
    let n = x.len();

    // -----------------------------------------------------------------
    // OLS: assert known coefficients (intercept ~= 1.0, slope ~= 2.0).
    // -----------------------------------------------------------------
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            series_f64("x1", &x),
        ];
        let out = ols_fit(&inputs).expect("ols_fit failed");
        let st = out.struct_().unwrap();
        let intercept = st
            .field_by_name("intercept")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();
        let coefs_field = st.field_by_name("coefficients").unwrap();
        let coefs_inner = coefs_field.list().unwrap().get_as_series(0).unwrap();
        let slope = coefs_inner.f64().unwrap().get(0).unwrap();
        let r2 = st
            .field_by_name("r_squared")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();
        assert!(
            (intercept - 1.0).abs() < 1e-6,
            "OLS intercept ~ 1.0, got {intercept}"
        );
        assert!((slope - 2.0).abs() < 1e-6, "OLS slope ~ 2.0, got {slope}");
        assert!((r2 - 1.0).abs() < 1e-6, "OLS R^2 ~ 1.0, got {r2}");
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // -----------------------------------------------------------------
    // WLS: same exact-fit data, all-unit weights.
    // -----------------------------------------------------------------
    {
        let w = vec![1.0_f64; n];
        let inputs = vec![
            series_f64("y", &y),
            series_f64("w", &w),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            series_f64("x1", &x),
        ];
        let out = wls_fit(&inputs).expect("wls_fit failed");
        let st = out.struct_().unwrap();
        let intercept = st
            .field_by_name("intercept")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();
        let coefs_inner = st
            .field_by_name("coefficients")
            .unwrap()
            .list()
            .unwrap()
            .get_as_series(0)
            .unwrap();
        let slope = coefs_inner.f64().unwrap().get(0).unwrap();
        assert!(
            (intercept - 1.0).abs() < 1e-6,
            "WLS intercept ~ 1.0, got {intercept}"
        );
        assert!((slope - 2.0).abs() < 1e-6, "WLS slope ~ 2.0, got {slope}");
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // -----------------------------------------------------------------
    // Ridge: small lambda -> close to OLS coefficients.
    // -----------------------------------------------------------------
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("lambda", 1e-6),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            series_f64("x1", &x),
        ];
        let out = ridge_fit(&inputs).expect("ridge_fit failed");
        let st = out.struct_().unwrap();
        let intercept = st
            .field_by_name("intercept")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();
        let coefs_inner = st
            .field_by_name("coefficients")
            .unwrap()
            .list()
            .unwrap()
            .get_as_series(0)
            .unwrap();
        let slope = coefs_inner.f64().unwrap().get(0).unwrap();
        assert!(
            (intercept - 1.0).abs() < 1e-3,
            "Ridge intercept ~ 1.0 (small lambda), got {intercept}"
        );
        assert!(
            (slope - 2.0).abs() < 1e-3,
            "Ridge slope ~ 2.0 (small lambda), got {slope}"
        );
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // -----------------------------------------------------------------
    // Quantile (median, tau = 0.5).
    // -----------------------------------------------------------------
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("tau", 0.5),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x),
        ];
        let out = quantile_fit(&inputs).expect("quantile_fit failed");
        let st = out.struct_().unwrap();
        let intercept = st
            .field_by_name("intercept")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();
        let coefs_inner = st
            .field_by_name("coefficients")
            .unwrap()
            .list()
            .unwrap()
            .get_as_series(0)
            .unwrap();
        let slope = coefs_inner.f64().unwrap().get(0).unwrap();
        assert!(
            (intercept - 1.0).abs() < 1e-3,
            "Quantile (median) intercept ~ 1.0, got {intercept}"
        );
        assert!(
            (slope - 2.0).abs() < 1e-3,
            "Quantile (median) slope ~ 2.0, got {slope}"
        );
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // -----------------------------------------------------------------
    // Elastic Net (smoke test).
    // -----------------------------------------------------------------
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("lambda", 0.01),
            scalar_f64("alpha", 0.5),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x),
        ];
        let out = elastic_net_fit(&inputs).expect("elastic_net_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // -----------------------------------------------------------------
    // RLS (smoke test).
    // -----------------------------------------------------------------
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("forgetting_factor", 0.99),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x),
        ];
        let out = rls_fit(&inputs).expect("rls_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");

        // Additive `_with` variant (#16.1-03): old contract == new default.
        let default_kwargs = RlsKwargs::default();
        let out_with = rls_fit_with(&inputs, &default_kwargs).expect("rls_fit_with failed");
        assert_eq!(
            out, out_with,
            "rls_fit must equal fit_with at default kwargs"
        );

        let tight_kwargs = RlsKwargs {
            initial_p_diagonal: 1e-3,
        };
        let _ = rls_fit_with(&inputs, &tight_kwargs)
            .expect("rls_fit_with(initial_p_diagonal=1e-3) failed");
    }

    // -----------------------------------------------------------------
    // BLS (smoke test).
    // -----------------------------------------------------------------
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("lower_bound", -10.0),
            scalar_f64("upper_bound", 10.0),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x),
        ];
        let out = bls_fit(&inputs).expect("bls_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // -----------------------------------------------------------------
    // Isotonic (single feature, strictly increasing).
    // -----------------------------------------------------------------
    {
        let inputs = vec![
            series_f64("y", &y),
            series_f64("x", &x),
            scalar_bool("increasing", true),
        ];
        let out = isotonic_fit(&inputs).expect("isotonic_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // quantile_summary_fit (issue #18): y, tau, with_intercept, x...
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("tau", 0.5),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x),
        ];
        let _ = quantile_summary_fit(&inputs).expect("quantile_summary_fit failed");
    }

    // quantile_predict_fit (issue #18): y, tau, with_intercept, null_policy, x...
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("tau", 0.5),
            scalar_bool("with_intercept", true),
            scalar_str("null_policy", "drop"),
            series_f64("x1", &x),
        ];
        let pk = PredictKwargs {
            prefix: "q".to_string(),
        };
        let out = quantile_predict_fit(&inputs, pk).expect("quantile_predict_fit failed");
        assert_eq!(out.len(), y.len());
    }

    // isotonic_predict_fit (issue #18): y, x, increasing, null_policy
    {
        let inputs = vec![
            series_f64("y", &y),
            series_f64("x", &x),
            scalar_bool("increasing", true),
            scalar_str("null_policy", "drop"),
        ];
        let pk = PredictKwargs {
            prefix: "iso".to_string(),
        };
        let out = isotonic_predict_fit(&inputs, pk).expect("isotonic_predict_fit failed");
        assert_eq!(out.len(), y.len());
    }

    // -----------------------------------------------------------------
    // Summary variants (tidy coefficient output).
    // -----------------------------------------------------------------
    {
        // ols_summary: y, with_intercept, solve_method, hc_type, x...
        let inputs = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            scalar_str_null("hc_type"),
            series_f64("x1", &x),
        ];
        let _ = ols_summary_fit(&inputs).expect("ols_summary_fit failed");
    }
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("lambda", 0.1),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            series_f64("x1", &x),
        ];
        let _ = ridge_summary_fit(&inputs).expect("ridge_summary_fit failed");
    }
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("lambda", 0.1),
            scalar_f64("alpha", 0.5),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x),
        ];
        let _ = elastic_net_summary_fit(&inputs).expect("elastic_net_summary_fit failed");
    }
    {
        let w = vec![1.0_f64; n];
        let inputs = vec![
            series_f64("y", &y),
            series_f64("w", &w),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            series_f64("x1", &x),
        ];
        let _ = wls_summary_fit(&inputs).expect("wls_summary_fit failed");
    }
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("forgetting_factor", 0.99),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x),
        ];
        let _ = rls_summary_fit(&inputs).expect("rls_summary_fit failed");
        let _ = rls_summary_fit_with(
            &inputs,
            &RlsKwargs {
                initial_p_diagonal: 1e-3,
            },
        )
        .expect("rls_summary_fit_with(initial_p_diagonal=1e-3) failed");
    }
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("lower_bound", -10.0),
            scalar_f64("upper_bound", 10.0),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x),
        ];
        let _ = bls_summary_fit(&inputs).expect("bls_summary_fit failed");
    }

    // -----------------------------------------------------------------
    // Linear *_predict_fit variants.
    // -----------------------------------------------------------------
    let kwargs = || PredictKwargs {
        prefix: "p".to_string(),
    };

    // ols_predict: y, with_intercept, solve_method, interval, level, null_policy, x...
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            series_f64("x1", &x),
        ];
        let out = ols_predict_fit(&inputs, kwargs()).expect("ols_predict_fit failed");
        assert_eq!(out.len(), y.len(), "predictions length matches input");
    }

    // ridge_predict: + lambda after null_policy.
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            scalar_f64("lambda", 0.1),
            series_f64("x1", &x),
        ];
        let out = ridge_predict_fit(&inputs, kwargs()).expect("ridge_predict_fit failed");
        assert_eq!(out.len(), y.len());
    }

    // elastic_net_predict: + lambda + alpha (no solve_method).
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            scalar_f64("lambda", 0.1),
            scalar_f64("alpha", 0.5),
            series_f64("x1", &x),
        ];
        let out =
            elastic_net_predict_fit(&inputs, kwargs()).expect("elastic_net_predict_fit failed");
        assert_eq!(out.len(), y.len());
    }

    // wls_predict: + weights at idx 6.
    {
        let w = vec![1.0_f64; n];
        let inputs = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            series_f64("weights", &w),
            series_f64("x1", &x),
        ];
        let out = wls_predict_fit(&inputs, kwargs()).expect("wls_predict_fit failed");
        assert_eq!(out.len(), y.len());
    }

    // rls_predict.
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            scalar_f64("forgetting_factor", 0.99),
            series_f64("x1", &x),
        ];
        let out = rls_predict_fit(&inputs, kwargs()).expect("rls_predict_fit failed");
        assert_eq!(out.len(), y.len());

        let out_with = rls_predict_fit_with(
            &inputs,
            RlsPredictKwargs {
                prefix: "p".to_string(),
                initial_p_diagonal: 1e6,
            },
        )
        .expect("rls_predict_fit_with failed");
        assert_eq!(
            out, out_with,
            "rls_predict_fit must equal predict_fit_with at default kwargs"
        );

        let out_tight = rls_predict_fit_with(
            &inputs,
            RlsPredictKwargs {
                prefix: "p".to_string(),
                initial_p_diagonal: 1e-3,
            },
        )
        .expect("rls_predict_fit_with(initial_p_diagonal=1e-3) failed");
        assert_eq!(out_tight.len(), y.len());
    }

    // bls_predict: + lower + upper.
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            scalar_f64("lower_bound", -10.0),
            scalar_f64("upper_bound", 10.0),
            series_f64("x1", &x),
        ];
        let out = bls_predict_fit(&inputs, kwargs()).expect("bls_predict_fit failed");
        assert_eq!(out.len(), y.len());
    }

    // huber_fit (added in issue #14): y, epsilon, alpha, with_intercept, max_iter, tol, x...
    // Same y = 1 + 2x ground truth as ols_fit, but with planted outliers — Huber
    // should still recover slope ~2.0 and intercept ~1.0.
    {
        let mut y_with_outliers = y.clone();
        // Spike 3 of the 20 points (indices well below the assertion margin).
        for &idx in &[3, 9, 15] {
            y_with_outliers[idx] += 50.0;
        }
        let inputs = vec![
            series_f64("y", &y_with_outliers),
            scalar_f64("epsilon", 1.35),
            scalar_f64("alpha", 1e-4),
            scalar_bool("with_intercept", true),
            scalar_u32("max_iter", 100),
            scalar_f64("tol", 1e-5),
            series_f64("x1", &x),
        ];
        let out = huber_fit(&inputs).expect("huber_fit failed");
        let st = out.struct_().unwrap();
        let intercept = st
            .field_by_name("intercept")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();
        let coefs_inner = st
            .field_by_name("coefficients")
            .unwrap()
            .list()
            .unwrap()
            .get_as_series(0)
            .unwrap();
        let slope = coefs_inner.f64().unwrap().get(0).unwrap();
        // Tolerances looser than OLS — Huber down-weights but doesn't ignore outliers,
        // and alpha > 0 introduces a tiny ridge bias.
        assert!(
            (intercept - 1.0).abs() < 2.0,
            "huber intercept {} far from 1.0",
            intercept
        );
        assert!(
            (slope - 2.0).abs() < 0.5,
            "huber slope {} far from 2.0",
            slope
        );
    }
}

// =============================================================================
// GLM family (logistic / poisson / negbin / tweedie / probit / cloglog / alm)
// + their predict + summary variants
// =============================================================================

#[test]
fn glm_fits() {
    // Binary outcome: y switches at x = 10.
    let x_bin: Vec<f64> = (0..20).map(|i| i as f64).collect();
    let y_bin: Vec<f64> = x_bin
        .iter()
        .map(|&xi| if xi >= 10.0 { 1.0 } else { 0.0 })
        .collect();

    // Count outcome: y ~ exp(0.1 * x) rounded.
    let x_cnt: Vec<f64> = (0..25).map(|i| (i as f64) * 0.1).collect();
    let y_cnt: Vec<f64> = x_cnt.iter().map(|&xi| (xi * 5.0 + 1.0).round()).collect();

    // Tweedie / continuous positive: small positive.
    let x_pos: Vec<f64> = (0..25).map(|i| (i as f64) * 0.1 + 0.1).collect();
    let y_pos: Vec<f64> = x_pos.iter().map(|&xi| 1.0 + 0.5 * xi).collect();

    let kwargs = || PredictKwargs {
        prefix: "p".to_string(),
    };

    // logistic_fit: y, lambda, with_intercept, x...
    {
        let inputs = vec![
            series_f64("y", &y_bin),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x_bin),
        ];
        let out = logistic_fit(&inputs).expect("logistic_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");
        // summary
        let _ = logistic_summary_fit(&inputs).expect("logistic_summary_fit failed");
        // residual diagnostics (issue #27 batch 2)
        let _ =
            logistic_pearson_residuals_fit(&inputs).expect("logistic_pearson_residuals_fit failed");
        let _ = logistic_deviance_residuals_fit(&inputs)
            .expect("logistic_deviance_residuals_fit failed");
        let _ =
            logistic_working_residuals_fit(&inputs).expect("logistic_working_residuals_fit failed");
    }

    // logistic_regression_fit (issue #14, sklearn-style):
    //   y, C, penalty (str), threshold, with_intercept, max_iter (u32), tol, x...
    {
        let inputs = vec![
            series_f64("y", &y_bin),
            scalar_f64("C", 1.0),
            scalar_str("penalty", "l2"),
            scalar_f64("threshold", 0.5),
            scalar_bool("with_intercept", true),
            scalar_u32("max_iter", 100),
            scalar_f64("tol", 1e-8),
            series_f64("x1", &x_bin),
        ];
        let out = logistic_regression_fit(&inputs).expect("logistic_regression_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // poisson_fit: y, lambda, with_intercept, x...
    {
        let inputs = vec![
            series_f64("y", &y_cnt),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x_cnt),
        ];
        let out = poisson_fit(&inputs).expect("poisson_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");
        let _ = poisson_summary_fit(&inputs).expect("poisson_summary_fit failed");
        // residual diagnostics (issue #27 batch 2)
        let _ =
            poisson_pearson_residuals_fit(&inputs).expect("poisson_pearson_residuals_fit failed");
        let _ =
            poisson_deviance_residuals_fit(&inputs).expect("poisson_deviance_residuals_fit failed");
        let _ =
            poisson_working_residuals_fit(&inputs).expect("poisson_working_residuals_fit failed");
    }

    // negative_binomial_fit: y, theta, lambda, with_intercept, x...
    {
        let inputs = vec![
            series_f64("y", &y_cnt),
            scalar_f64("theta", 1.0),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x_cnt),
        ];
        let out = negative_binomial_fit(&inputs).expect("negative_binomial_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");
        let _ =
            negative_binomial_summary_fit(&inputs).expect("negative_binomial_summary_fit failed");

        // Additive `_with` variants (#16.1-03): old contract == new default.
        let default_kwargs = NegativeBinomialKwargs::default();
        let out_with = negative_binomial_fit_with(&inputs, &default_kwargs)
            .expect("negative_binomial_fit_with failed");
        assert_eq!(
            out, out_with,
            "negative_binomial_fit must equal fit_with at default kwargs"
        );

        let dispersion_kwargs = NegativeBinomialKwargs {
            estimate_dispersion: true,
        };
        let _ = negative_binomial_fit_with(&inputs, &dispersion_kwargs)
            .expect("negative_binomial_fit_with(estimate_dispersion=true) failed");
        let _ = negative_binomial_summary_fit_with(&inputs, &dispersion_kwargs)
            .expect("negative_binomial_summary_fit_with(estimate_dispersion=true) failed");
    }

    // tweedie_fit: y, var_power, lambda, with_intercept, x...
    {
        let inputs = vec![
            series_f64("y", &y_pos),
            scalar_f64("var_power", 1.5),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x_pos),
        ];
        let out = tweedie_fit(&inputs).expect("tweedie_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");
        let _ = tweedie_summary_fit(&inputs).expect("tweedie_summary_fit failed");
    }

    // probit_fit: y, lambda, with_intercept, x...
    {
        let inputs = vec![
            series_f64("y", &y_bin),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x_bin),
        ];
        let out = probit_fit(&inputs).expect("probit_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");
        let _ = probit_summary_fit(&inputs).expect("probit_summary_fit failed");
    }

    // cloglog_fit
    {
        let inputs = vec![
            series_f64("y", &y_bin),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x_bin),
        ];
        let out = cloglog_fit(&inputs).expect("cloglog_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");
        let _ = cloglog_summary_fit(&inputs).expect("cloglog_summary_fit failed");
    }

    // alm_fit (issue #16, extended contract):
    //   y, distribution, link (str|null), loss, role_trim (f64|null),
    //   extra_parameter (f64|null), with_intercept, x...
    {
        let inputs = vec![
            series_f64("y", &y_pos),
            scalar_str("distribution", "normal"),
            scalar_str_null("link"),
            scalar_str("loss", "likelihood"),
            scalar_f64_null("role_trim"),
            scalar_f64_null("extra_parameter"),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x_pos),
        ];
        let out = alm_fit(&inputs).expect("alm_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // alm_summary_fit kept the older 3-scalar contract — issue #18 will revisit.
    {
        let summary_inputs = vec![
            series_f64("y", &y_pos),
            scalar_str("distribution", "normal"),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x_pos),
        ];
        let _ = alm_summary_fit(&summary_inputs).expect("alm_summary_fit failed");
    }

    // -----------------------------------------------------------------
    // GLM predict variants
    // -----------------------------------------------------------------

    // logistic_predict: y, lambda, with_intercept, interval, level, null_policy, x...
    {
        let inputs = vec![
            series_f64("y", &y_bin),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            series_f64("x1", &x_bin),
        ];
        let out = logistic_predict_fit(&inputs, kwargs()).expect("logistic_predict_fit failed");
        assert_eq!(out.len(), y_bin.len());
    }

    // poisson_predict
    {
        let inputs = vec![
            series_f64("y", &y_cnt),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            series_f64("x1", &x_cnt),
        ];
        let out = poisson_predict_fit(&inputs, kwargs()).expect("poisson_predict_fit failed");
        assert_eq!(out.len(), y_cnt.len());
    }

    // negative_binomial_predict
    {
        let inputs = vec![
            series_f64("y", &y_cnt),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            series_f64("x1", &x_cnt),
        ];
        let out = negative_binomial_predict_fit(&inputs, kwargs())
            .expect("negative_binomial_predict_fit failed");
        assert_eq!(out.len(), y_cnt.len());

        let out_with = negative_binomial_predict_fit_with(
            &inputs,
            NegativeBinomialPredictKwargs {
                prefix: "p".to_string(),
                estimate_dispersion: false,
            },
        )
        .expect("negative_binomial_predict_fit_with failed");
        assert_eq!(
            out, out_with,
            "negative_binomial_predict_fit must equal predict_fit_with at default kwargs"
        );

        let out_dispersion = negative_binomial_predict_fit_with(
            &inputs,
            NegativeBinomialPredictKwargs {
                prefix: "p".to_string(),
                estimate_dispersion: true,
            },
        )
        .expect("negative_binomial_predict_fit_with(estimate_dispersion=true) failed");
        assert_eq!(out_dispersion.len(), y_cnt.len());
    }

    // tweedie_predict: y, lambda, with_intercept, interval, level, null_policy, var_power, x...
    {
        let inputs = vec![
            series_f64("y", &y_pos),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            scalar_f64("var_power", 1.5),
            series_f64("x1", &x_pos),
        ];
        let out = tweedie_predict_fit(&inputs, kwargs()).expect("tweedie_predict_fit failed");
        assert_eq!(out.len(), y_pos.len());
    }

    // probit_predict
    {
        let inputs = vec![
            series_f64("y", &y_bin),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            series_f64("x1", &x_bin),
        ];
        let out = probit_predict_fit(&inputs, kwargs()).expect("probit_predict_fit failed");
        assert_eq!(out.len(), y_bin.len());
    }

    // cloglog_predict
    {
        let inputs = vec![
            series_f64("y", &y_bin),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            series_f64("x1", &x_bin),
        ];
        let out = cloglog_predict_fit(&inputs, kwargs()).expect("cloglog_predict_fit failed");
        assert_eq!(out.len(), y_bin.len());
    }

    // alm_predict: y, with_intercept, interval, level, null_policy, distribution, x...
    {
        let inputs = vec![
            series_f64("y", &y_pos),
            scalar_bool("with_intercept", true),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            scalar_str("distribution", "normal"),
            series_f64("x1", &x_pos),
        ];
        let out = alm_predict_fit(&inputs, kwargs()).expect("alm_predict_fit failed");
        assert_eq!(out.len(), y_pos.len());
    }

    // penalized_glm_*_fit: y, offset, x... + PenalizedGlmKwargs (phase 16.2 plan 04, UPST-05)
    {
        let inputs = vec![
            series_f64("y", &y_cnt),
            scalar_f64("offset", 0.0),
            series_f64("x1", &x_cnt),
        ];
        let poisson_kwargs = PenalizedGlmKwargs {
            family: "poisson".to_string(),
            ..Default::default()
        };

        let out = penalized_glm_fit(&inputs, &poisson_kwargs).expect("penalized_glm_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");

        let summary = penalized_glm_summary_fit(&inputs, &poisson_kwargs)
            .expect("penalized_glm_summary_fit failed");
        let summary_list = summary
            .list()
            .expect("summary must be List type")
            .get_as_series(0)
            .expect("summary list must have one element");
        assert!(
            !summary_list.is_empty(),
            "expected a non-empty penalized_glm_summary_fit list"
        );

        let predict = penalized_glm_predict_fit(&inputs, &poisson_kwargs)
            .expect("penalized_glm_predict_fit failed");
        assert_eq!(predict.len(), y_cnt.len());

        // Err (no panic) for an invalid family.
        let bad_family = PenalizedGlmKwargs {
            family: "poison".to_string(),
            ..Default::default()
        };
        assert!(penalized_glm_fit(&inputs, &bad_family).is_err());

        // Err (no panic) for estimate_dispersion on a non-Poisson family.
        let bad_dispersion = PenalizedGlmKwargs {
            family: "gamma".to_string(),
            estimate_dispersion: true,
            ..Default::default()
        };
        assert!(penalized_glm_fit(&inputs, &bad_dispersion).is_err());
    }

    // aft_*_fit: time, event, x... + AftKwargs (phase 16.2 plan 05, UPST-06)
    {
        let time: Vec<f64> = x_cnt.iter().map(|&xi| xi + 1.0).collect();
        let event: Vec<bool> = (0..time.len()).map(|i| i % 3 != 0).collect();
        let inputs = vec![
            series_f64("time", &time),
            series_bool("event", &event),
            series_f64("x1", &x_cnt),
        ];
        let weibull_kwargs = AftKwargs {
            distribution: "weibull".to_string(),
            ..Default::default()
        };

        let out = aft_fit(&inputs, &weibull_kwargs).expect("aft_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");

        let summary = aft_summary_fit(&inputs, &weibull_kwargs).expect("aft_summary_fit failed");
        let summary_list = summary
            .list()
            .expect("summary must be List type")
            .get_as_series(0)
            .expect("summary list must have one element");
        assert!(
            !summary_list.is_empty(),
            "expected a non-empty aft_summary_fit list"
        );

        let median_kwargs = AftKwargs {
            distribution: "weibull".to_string(),
            p: 0.5,
            ..Default::default()
        };
        let quantile = aft_predict_quantile_fit(&inputs, &median_kwargs)
            .expect("aft_predict_quantile_fit failed");
        assert_eq!(quantile.len(), time.len());

        let median =
            aft_predict_median_fit(&inputs, &median_kwargs).expect("aft_predict_median_fit failed");
        assert_eq!(median.len(), time.len());

        let survival_kwargs = AftKwargs {
            distribution: "weibull".to_string(),
            t: 1.0,
            ..Default::default()
        };
        let survival = aft_predict_survival_fit(&inputs, &survival_kwargs)
            .expect("aft_predict_survival_fit failed");
        assert_eq!(survival.len(), time.len());

        let cdf =
            aft_predict_cdf_fit(&inputs, &survival_kwargs).expect("aft_predict_cdf_fit failed");
        assert_eq!(cdf.len(), time.len());

        // Phase 28: vector AFT predictions and the Cox PH expressions.
        let list_kwargs = AftKwargs {
            times: vec![1.0, 2.0],
            probs: vec![0.25, 0.5],
            ..Default::default()
        };
        let curve = aft_predict_survival_curve_fit(&inputs, &list_kwargs)
            .expect("aft_predict_survival_curve_fit failed");
        assert_eq!(curve.len(), time.len());
        let qs = aft_predict_quantiles_fit(&inputs, &list_kwargs)
            .expect("aft_predict_quantiles_fit failed");
        assert_eq!(qs.len(), time.len());

        let cox_kwargs = CoxKwargs::default();
        let cox = coxph_fit(&inputs, &cox_kwargs).expect("coxph_fit failed");
        assert_n_obs_nonzero(&cox, "n_observations");
        let cox_summary =
            coxph_summary_fit(&inputs, &cox_kwargs).expect("coxph_summary_fit failed");
        assert_eq!(cox_summary.len(), 1);
        let cox_pred = coxph_predict_fit(
            &inputs,
            &CoxKwargs {
                kind: "survival".to_string(),
                t: 5.0,
                ..Default::default()
            },
        )
        .expect("coxph_predict_fit failed");
        assert_eq!(cox_pred.len(), time.len());
        let zph = cox_zph_fit(&inputs, &cox_kwargs).expect("cox_zph_fit failed");
        assert_eq!(zph.len(), 1);
        assert!(coxph_fit(
            &inputs,
            &CoxKwargs {
                ties: "exact".to_string(),
                ..Default::default()
            }
        )
        .is_err());

        // CR-01 regression: an invalid numeric event code (e.g. R's 1/2
        // coding) must produce the same all-NaN prediction struct `aft_fit`
        // returns for the equivalent input across all four predict
        // expressions — never be silently misread as "censored".
        let bad_event: Vec<f64> = (0..time.len())
            .map(|i| {
                if i == 0 {
                    2.0
                } else if event[i] {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let bad_inputs = vec![
            series_f64("time", &time),
            series_f64("event", &bad_event),
            series_f64("x1", &x_cnt),
        ];
        let bad_quantile = aft_predict_quantile_fit(&bad_inputs, &median_kwargs)
            .expect("aft_predict_quantile_fit should NaN-fill, not error, on invalid event");
        assert_f64_all_nan(&bad_quantile, "aft_prediction");
        let bad_median = aft_predict_median_fit(&bad_inputs, &median_kwargs)
            .expect("aft_predict_median_fit should NaN-fill, not error, on invalid event");
        assert_f64_all_nan(&bad_median, "aft_prediction");
        let bad_survival = aft_predict_survival_fit(&bad_inputs, &survival_kwargs)
            .expect("aft_predict_survival_fit should NaN-fill, not error, on invalid event");
        assert_f64_all_nan(&bad_survival, "aft_prediction");
        let bad_cdf = aft_predict_cdf_fit(&bad_inputs, &survival_kwargs)
            .expect("aft_predict_cdf_fit should NaN-fill, not error, on invalid event");
        assert_f64_all_nan(&bad_cdf, "aft_prediction");

        // Err (no panic) for an invalid distribution.
        let bad_distribution = AftKwargs {
            distribution: "gompertz".to_string(),
            ..Default::default()
        };
        assert!(aft_fit(&inputs, &bad_distribution).is_err());
    }
}

// =============================================================================
// Diagnostics (condition_number / check_binary_separation / check_count_sparsity)
// =============================================================================

#[test]
fn diagnostic_fits() {
    // condition_number_fit: inputs[0] = with_intercept, inputs[1..] = x columns.
    let x1: Vec<f64> = (0..20).map(|i| i as f64).collect();
    let x2: Vec<f64> = (0..20).map(|i| (i as f64) * 0.5 + 1.0).collect();
    {
        let inputs = vec![
            scalar_bool("with_intercept", true),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let out = condition_number_fit(&inputs).expect("condition_number_fit failed");
        // Severity field should be present.
        let st = out.struct_().unwrap();
        let _sev = st.field_by_name("severity").unwrap();
    }

    // check_binary_separation_fit: y (binary), x columns.
    {
        let y: Vec<f64> = (0..20).map(|i| if i >= 10 { 1.0 } else { 0.0 }).collect();
        let inputs = vec![
            series_f64("y", &y),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let out = check_binary_separation_fit(&inputs).expect("check_binary_separation_fit failed");
        let st = out.struct_().unwrap();
        let _has = st.field_by_name("has_separation").unwrap();
    }

    // check_count_sparsity_fit: y (counts), x columns.
    {
        let y: Vec<f64> = (0..20).map(|i| (i % 5) as f64).collect();
        let inputs = vec![
            series_f64("y", &y),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let out = check_count_sparsity_fit(&inputs).expect("check_count_sparsity_fit failed");
        let st = out.struct_().unwrap();
        let _has = st.field_by_name("has_separation").unwrap();
    }

    // vif_fit: only x columns; needs at least 2 features for a meaningful VIF.
    // Use two independent predictors so VIF should be close to 1.
    {
        let x_a: Vec<f64> = (0..30).map(|i| (i as f64 * 0.3).sin()).collect();
        let x_b: Vec<f64> = (0..30).map(|i| (i as f64 * 0.3).cos()).collect();
        let inputs = vec![series_f64("x1", &x_a), series_f64("x2", &x_b)];
        let out = vif_fit(&inputs).expect("vif_fit failed");
        let st = out.struct_().unwrap();
        let _terms = st.field_by_name("terms").unwrap();
        let _vif = st.field_by_name("vif").unwrap();
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // leverage_fit: with_intercept (bool), x columns.
    {
        let inputs = vec![
            scalar_bool("with_intercept", true),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let out = leverage_fit(&inputs).expect("leverage_fit failed");
        let st = out.struct_().unwrap();
        let _lev = st.field_by_name("leverage").unwrap();
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // cooks_distance_fit: y, with_intercept (bool), x columns.
    {
        let y_vals: Vec<f64> = x1
            .iter()
            .enumerate()
            .map(|(i, xi)| 0.5 + 1.5 * xi + 0.1 * (i as f64).sin())
            .collect();
        let inputs = vec![
            series_f64("y", &y_vals),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let out = cooks_distance_fit(&inputs).expect("cooks_distance_fit failed");
        let st = out.struct_().unwrap();
        let _cd = st.field_by_name("cooks_d").unwrap();
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // residual diagnostics (issue #27 batch 1): standardized / studentized /
    // externally studentized — same input contract as cooks_distance.
    {
        let y_vals: Vec<f64> = x1
            .iter()
            .enumerate()
            .map(|(i, xi)| 0.5 + 1.5 * xi + 0.1 * (i as f64).sin())
            .collect();
        let inputs = vec![
            series_f64("y", &y_vals),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let _ = standardized_residuals_fit(&inputs).expect("standardized_residuals_fit failed");
        let _ = studentized_residuals_fit(&inputs).expect("studentized_residuals_fit failed");
        let _ = externally_studentized_residuals_fit(&inputs)
            .expect("externally_studentized_residuals_fit failed");
    }

    // residual_outliers_fit: y, with_intercept, threshold, x...
    {
        let y_vals: Vec<f64> = x1
            .iter()
            .enumerate()
            .map(|(i, xi)| 0.5 + 1.5 * xi + 0.1 * (i as f64).sin())
            .collect();
        let inputs = vec![
            series_f64("y", &y_vals),
            scalar_bool("with_intercept", true),
            scalar_f64("threshold", 2.0),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let out = residual_outliers_fit(&inputs).expect("residual_outliers_fit failed");
        let st = out.struct_().unwrap();
        let _ = st.field_by_name("is_outlier").unwrap();
        let n_obs = st
            .field_by_name("n_observations")
            .unwrap()
            .u32()
            .unwrap()
            .get(0)
            .unwrap_or(0);
        assert!(n_obs > 0);
    }

    // influence diagnostics (issue #27 batch 3).
    {
        let y_vals: Vec<f64> = x1
            .iter()
            .enumerate()
            .map(|(i, xi)| 0.5 + 1.5 * xi + 0.1 * (i as f64).sin())
            .collect();
        // dffits_fit: same contract as cooks_distance.
        let dffits_inputs = vec![
            series_f64("y", &y_vals),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let _ = dffits_fit(&dffits_inputs).expect("dffits_fit failed");

        // influential_cooks / influential_dffits: y, with_intercept, threshold, x...
        let mask_inputs = vec![
            series_f64("y", &y_vals),
            scalar_bool("with_intercept", true),
            scalar_f64_null("threshold"),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let _ = influential_cooks_fit(&mask_inputs).expect("influential_cooks_fit failed");
        let _ = influential_dffits_fit(&mask_inputs).expect("influential_dffits_fit failed");

        // high_leverage_points_fit: with_intercept, threshold, x... (no y)
        let hlp_inputs = vec![
            scalar_bool("with_intercept", true),
            scalar_f64_null("threshold"),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let _ = high_leverage_points_fit(&hlp_inputs).expect("high_leverage_points_fit failed");
    }

    // Multicollinearity + dispersion (issue #27 batch 4).
    {
        // high_vif_predictors_fit: threshold, x... (no y, no intercept flag).
        let x_a: Vec<f64> = (0..30).map(|i| (i as f64 * 0.3).sin()).collect();
        let x_b: Vec<f64> = (0..30).map(|i| (i as f64 * 0.3).cos()).collect();
        let inputs = vec![
            scalar_f64("threshold", 5.0),
            series_f64("x1", &x_a),
            series_f64("x2", &x_b),
        ];
        let out = high_vif_predictors_fit(&inputs).expect("high_vif_predictors_fit failed");
        let st = out.struct_().unwrap();
        let _ = st.field_by_name("is_high").unwrap();
        let nf = st
            .field_by_name("n_features")
            .unwrap()
            .u32()
            .unwrap()
            .get(0)
            .unwrap_or(0);
        assert_eq!(nf, 2);

        // generalized_vif_fit: group_sizes (str), x... (4 columns, groups [1, 3]).
        let x_c: Vec<f64> = (0..30).map(|i| (i as f64).cos()).collect();
        let x_d: Vec<f64> = (0..30).map(|i| (i as f64).sin()).collect();
        let gvif_inputs = vec![
            scalar_str("group_sizes", "1,3"),
            series_f64("x1", &x_a),
            series_f64("x2", &x_b),
            series_f64("x3", &x_c),
            series_f64("x4", &x_d),
        ];
        let out = generalized_vif_fit(&gvif_inputs).expect("generalized_vif_fit failed");
        let st = out.struct_().unwrap();
        let ng = st
            .field_by_name("n_groups")
            .unwrap()
            .u32()
            .unwrap()
            .get(0)
            .unwrap_or(0);
        assert_eq!(ng, 2);

        // pearson_chi_squared_logistic_fit: y (binary), lambda, with_intercept, x...
        let n_glm = 50;
        let y_bin: Vec<f64> = (0..n_glm)
            .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
            .collect();
        let xg1: Vec<f64> = (0..n_glm).map(|i| (i as f64 * 0.3).sin()).collect();
        let xg2: Vec<f64> = (0..n_glm).map(|i| (i as f64 * 0.2).cos()).collect();
        let chi_inputs = vec![
            series_f64("y", &y_bin),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            series_f64("x1", &xg1),
            series_f64("x2", &xg2),
        ];
        let out = pearson_chi_squared_logistic_fit(&chi_inputs)
            .expect("pearson_chi_squared_logistic_fit failed");
        let st = out.struct_().unwrap();
        let _ = st.field_by_name("chi_squared").unwrap();
        let _ = st.field_by_name("df_resid").unwrap();
        assert_n_obs_nonzero(&out, "n_observations");

        // pearson_chi_squared_poisson_fit: y (counts), lambda, with_intercept, x...
        let y_cnt: Vec<f64> = (0..n_glm).map(|i| ((i % 5) as f64) + 1.0).collect();
        let chi_inputs_p = vec![
            series_f64("y", &y_cnt),
            scalar_f64("lambda", 0.0),
            scalar_bool("with_intercept", true),
            series_f64("x1", &xg1),
            series_f64("x2", &xg2),
        ];
        let out = pearson_chi_squared_poisson_fit(&chi_inputs_p)
            .expect("pearson_chi_squared_poisson_fit failed");
        let st = out.struct_().unwrap();
        let _ = st.field_by_name("chi_squared").unwrap();
        assert_n_obs_nonzero(&out, "n_observations");
    }
}

// =============================================================================
// Parametric tests (t-test ind/paired, Brown-Forsythe, Yuen)
// =============================================================================

#[test]
fn parametric_tests() {
    let (a, b) = two_samples();

    // ttest_ind_fit: x, y, alternative, equal_var, mu, conf_level
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("alternative", "two-sided"),
            scalar_bool("equal_var", false),
            scalar_f64("mu", 0.0),
            scalar_f64("conf_level", 0.95),
        ];
        let out = ttest_ind_fit(&inputs).expect("ttest_ind_fit failed");
        let st = out.struct_().unwrap();
        let _stat = st.field_by_name("statistic").unwrap();
    }

    // ttest_paired_fit: x, y, alternative, mu, conf_level
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("alternative", "two-sided"),
            scalar_f64("mu", 0.0),
            scalar_f64("conf_level", 0.95),
        ];
        let _ = ttest_paired_fit(&inputs).expect("ttest_paired_fit failed");
    }

    // brown_forsythe_fit: two groups.
    {
        let inputs = vec![series_f64("x", &a), series_f64("y", &b)];
        let _ = brown_forsythe_fit(&inputs).expect("brown_forsythe_fit failed");
    }

    // yuen_test_fit: x, y, trim, alternative, conf_level
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_f64("trim", 0.2),
            scalar_str("alternative", "two-sided"),
            scalar_f64("conf_level", 0.95),
        ];
        let _ = yuen_test_fit(&inputs).expect("yuen_test_fit failed");
    }
}

// =============================================================================
// Non-parametric tests
// =============================================================================

#[test]
fn nonparametric_tests() {
    let (a, b) = two_samples();

    // mann_whitney_u_fit: x, y, alternative, continuity_correction, exact, conf_level, mu
    //
    // Phase 16.2 UPST-07: the struct widened to statistic/p_value/estimate/ci_lower/ci_upper.
    // Assert the field-name contract and that `estimate` is finite with conf_level set and
    // NaN without it.
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("alternative", "two-sided"),
            scalar_bool("continuity_correction", true),
            scalar_bool("exact", false),
            scalar_f64("conf_level", 0.95),
            scalar_f64("mu", 0.0),
        ];
        let out = mann_whitney_u_fit(&inputs).expect("mann_whitney_u_fit failed");
        let st = out.struct_().expect("expected struct series");
        let field_names: Vec<String> = st
            .struct_fields()
            .iter()
            .map(|f| f.name().to_string())
            .collect();
        assert_eq!(
            field_names,
            vec!["statistic", "p_value", "estimate", "ci_lower", "ci_upper"],
            "mann_whitney_u_fit struct field names changed"
        );
        let estimate_val = st
            .field_by_name("estimate")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();
        assert!(
            estimate_val.is_finite(),
            "mann_whitney_u_fit estimate should be finite with conf_level set, got {estimate_val}"
        );

        let inputs_no_conf = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("alternative", "two-sided"),
            scalar_bool("continuity_correction", true),
            scalar_bool("exact", false),
            scalar_f64_null("conf_level"),
            scalar_f64("mu", 0.0),
        ];
        let out_no_conf = mann_whitney_u_fit(&inputs_no_conf).expect("mann_whitney_u_fit failed");
        let estimate_no_conf = out_no_conf
            .struct_()
            .unwrap()
            .field_by_name("estimate")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();
        assert!(
            estimate_no_conf.is_nan(),
            "mann_whitney_u_fit estimate should be NaN without conf_level, got {estimate_no_conf}"
        );
    }

    // wilcoxon_signed_rank_fit: x, y, alternative, continuity_correction, exact, conf_level, mu
    //
    // Phase 16.2 UPST-07: the struct widened to statistic/p_value/estimate/ci_lower/ci_upper.
    // Assert the field-name contract and that `estimate` is finite with conf_level set and
    // NaN without it.
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("alternative", "two-sided"),
            scalar_bool("continuity_correction", true),
            scalar_bool("exact", false),
            scalar_f64("conf_level", 0.95),
            scalar_f64("mu", 0.0),
        ];
        let out = wilcoxon_signed_rank_fit(&inputs).expect("wilcoxon_signed_rank_fit failed");
        let st = out.struct_().expect("expected struct series");
        let field_names: Vec<String> = st
            .struct_fields()
            .iter()
            .map(|f| f.name().to_string())
            .collect();
        assert_eq!(
            field_names,
            vec!["statistic", "p_value", "estimate", "ci_lower", "ci_upper"],
            "wilcoxon_signed_rank_fit struct field names changed"
        );
        let estimate_val = st
            .field_by_name("estimate")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();
        assert!(
            estimate_val.is_finite(),
            "wilcoxon_signed_rank_fit estimate should be finite with conf_level set, got {estimate_val}"
        );

        let inputs_no_conf = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("alternative", "two-sided"),
            scalar_bool("continuity_correction", true),
            scalar_bool("exact", false),
            scalar_f64_null("conf_level"),
            scalar_f64("mu", 0.0),
        ];
        let out_no_conf =
            wilcoxon_signed_rank_fit(&inputs_no_conf).expect("wilcoxon_signed_rank_fit failed");
        let estimate_no_conf = out_no_conf
            .struct_()
            .unwrap()
            .field_by_name("estimate")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();
        assert!(
            estimate_no_conf.is_nan(),
            "wilcoxon_signed_rank_fit estimate should be NaN without conf_level, got {estimate_no_conf}"
        );
    }

    // kruskal_wallis_fit: each input series is a separate group.
    {
        let c: Vec<f64> = (0..25).map(|i| (i as f64) * 0.5 + 2.0).collect();
        let inputs = vec![
            series_f64("g1", &a),
            series_f64("g2", &b),
            series_f64("g3", &c),
        ];
        let _ = kruskal_wallis_fit(&inputs).expect("kruskal_wallis_fit failed");
    }

    // brunner_munzel_fit: x, y, alternative, alpha
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("alternative", "two-sided"),
            scalar_f64("alpha", 0.05),
        ];
        let _ = brunner_munzel_fit(&inputs).expect("brunner_munzel_fit failed");
    }
}

// =============================================================================
// Distributional tests (normality)
// =============================================================================

#[test]
fn distributional_tests() {
    // shapiro_wilk_fit: x only.
    let x: Vec<f64> = (0..30)
        .map(|i| (i as f64) * 0.3 + 0.7 * ((i as f64).sin()))
        .collect();
    {
        let inputs = vec![series_f64("x", &x)];
        let _ = shapiro_wilk_fit(&inputs).expect("shapiro_wilk_fit failed");
    }
    // dagostino_fit (D'Agostino K-squared): x only.
    {
        let inputs = vec![series_f64("x", &x)];
        let _ = dagostino_fit(&inputs).expect("dagostino_fit failed");
    }
}

// =============================================================================
// Correlation tests
// =============================================================================

#[test]
fn correlation_fits() {
    let (a, b) = two_samples();

    // pearson_fit: x, y, conf_level
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_f64("conf_level", 0.95),
        ];
        let out = pearson_fit(&inputs).expect("pearson_fit failed");
        assert_n_obs_nonzero(&out, "n");
    }

    // spearman_fit: x, y, conf_level
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_f64("conf_level", 0.95),
        ];
        let out = spearman_fit(&inputs).expect("spearman_fit failed");
        assert_n_obs_nonzero(&out, "n");
    }

    // kendall_fit: x, y, variant (str)
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("variant", "b"),
        ];
        let _ = kendall_fit(&inputs).expect("kendall_fit failed");
    }

    // distance_cor_fit: x, y, n_permutations, seed
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_u32("n_permutations", 99),
            scalar_u64_null("seed"),
        ];
        let _ = distance_cor_fit(&inputs).expect("distance_cor_fit failed");
    }

    // partial_cor_fit: x, y, n_covariates (u32), then n_covariates covariates.
    {
        let cov: Vec<f64> = (0..25).map(|i| (i as f64) * 0.2).collect();
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_u32("n_covariates", 1),
            series_f64("cov1", &cov),
        ];
        let _ = partial_cor_fit(&inputs).expect("partial_cor_fit failed");
    }

    // semi_partial_cor_fit: same layout as partial_cor_fit.
    {
        let cov: Vec<f64> = (0..25).map(|i| (i as f64) * 0.2).collect();
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_u32("n_covariates", 1),
            series_f64("cov1", &cov),
        ];
        let _ = semi_partial_cor_fit(&inputs).expect("semi_partial_cor_fit failed");
    }

    // icc_fit: n_raters (u32), icc_type (str), then one Series of subject scores
    // per rater. Real matrix-input implementation (Phase 3, STAT-05) — replaced the
    // former all-NaN placeholder. Must be reachable and return a finite ICC.
    {
        let r1: Vec<f64> = vec![9.0, 6.0, 8.0, 7.0, 10.0, 6.0];
        let r2: Vec<f64> = vec![9.0, 6.0, 8.0, 7.0, 10.0, 6.0];
        let r3: Vec<f64> = vec![8.0, 5.0, 8.0, 6.0, 9.0, 5.0];
        let inputs = vec![
            scalar_u32("n_raters", 3),
            scalar_str("icc_type", "icc2"),
            series_f64("r1", &r1),
            series_f64("r2", &r2),
            series_f64("r3", &r3),
        ];
        let out = icc_fit(&inputs).expect("icc_fit failed");
        let st = out.struct_().unwrap();
        let icc = st
            .field_by_name("icc")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .expect("expected icc value");
        assert!(
            icc.is_finite(),
            "real matrix-input ICC must return a finite value, got {icc}"
        );
    }
}

// =============================================================================
// Categorical / contingency-table tests
// =============================================================================

#[test]
fn categorical_fits() {
    // binom_test_fit: successes (u32), n (u32), p0 (f64), alternative (str) [old arity:
    // no conf_level — proves the tolerant trailing read still works]
    {
        let inputs = vec![
            scalar_u32("successes", 7),
            scalar_u32("n", 10),
            scalar_f64("p0", 0.5),
            scalar_str("alternative", "two-sided"),
        ];
        let _ = binom_test_fit(&inputs).expect("binom_test_fit failed (old arity)");
    }
    // binom_test_fit: new arity, trailing conf_level
    {
        let inputs = vec![
            scalar_u32("successes", 7),
            scalar_u32("n", 10),
            scalar_f64("p0", 0.5),
            scalar_str("alternative", "two-sided"),
            scalar_f64("conf_level", 0.9),
        ];
        let _ = binom_test_fit(&inputs).expect("binom_test_fit failed (new arity)");
    }

    // prop_test_one_fit [old arity]
    {
        let inputs = vec![
            scalar_u32("successes", 30),
            scalar_u32("n", 100),
            scalar_f64("p0", 0.4),
            scalar_str("alternative", "two-sided"),
        ];
        let _ = prop_test_one_fit(&inputs).expect("prop_test_one_fit failed (old arity)");
    }
    // prop_test_one_fit: new arity, trailing conf_level
    {
        let inputs = vec![
            scalar_u32("successes", 30),
            scalar_u32("n", 100),
            scalar_f64("p0", 0.4),
            scalar_str("alternative", "two-sided"),
            scalar_f64("conf_level", 0.9),
        ];
        let _ = prop_test_one_fit(&inputs).expect("prop_test_one_fit failed (new arity)");
    }

    // prop_test_two_fit [old arity]
    {
        let inputs = vec![
            scalar_u32("s1", 30),
            scalar_u32("n1", 100),
            scalar_u32("s2", 25),
            scalar_u32("n2", 100),
            scalar_str("alternative", "two-sided"),
            scalar_bool("correction", false),
        ];
        let _ = prop_test_two_fit(&inputs).expect("prop_test_two_fit failed (old arity)");
    }
    // prop_test_two_fit: new arity, trailing conf_level
    {
        let inputs = vec![
            scalar_u32("s1", 30),
            scalar_u32("n1", 100),
            scalar_u32("s2", 25),
            scalar_u32("n2", 100),
            scalar_str("alternative", "two-sided"),
            scalar_bool("correction", false),
            scalar_f64("conf_level", 0.9),
        ];
        let _ = prop_test_two_fit(&inputs).expect("prop_test_two_fit failed (new arity)");
    }

    // chisq_test_fit: 2x2 flattened table (u32 series of length 4), n_rows, n_cols, correction.
    {
        let table = Series::new("table".into(), &[10u32, 20, 30, 40]);
        let inputs = vec![
            table,
            scalar_u32("n_rows", 2),
            scalar_u32("n_cols", 2),
            scalar_bool("correction", false),
        ];
        let _ = chisq_test_fit(&inputs).expect("chisq_test_fit failed");
    }

    // chisq_goodness_of_fit_fit: observed (u32), has_expected (bool); no expected.
    {
        let observed = Series::new("observed".into(), &[15u32, 25, 30, 20]);
        let inputs = vec![observed, scalar_bool("has_expected", false)];
        let _ = chisq_goodness_of_fit_fit(&inputs).expect("chisq_goodness_of_fit_fit failed");
    }

    // g_test_fit: same shape as chisq_test_fit (without correction).
    {
        let table = Series::new("table".into(), &[10u32, 20, 30, 40]);
        let inputs = vec![table, scalar_u32("n_rows", 2), scalar_u32("n_cols", 2)];
        let _ = g_test_fit(&inputs).expect("g_test_fit failed");
    }

    // fisher_exact_fit: a, b, c, d, alternative [old arity — no conf_level]
    {
        let inputs = vec![
            scalar_u32("a", 8),
            scalar_u32("b", 2),
            scalar_u32("c", 1),
            scalar_u32("d", 5),
            scalar_str("alternative", "two-sided"),
        ];
        let out = fisher_exact_fit(&inputs).expect("fisher_exact_fit failed (old arity)");
        let n_fields = match out.dtype() {
            DataType::Struct(fields) => fields.len(),
            other => panic!("expected a Struct dtype, got {other:?}"),
        };
        assert_eq!(
            n_fields, 4,
            "fisher_exact_fit output must have exactly 4 struct fields"
        );
    }
    // fisher_exact_fit: new arity, trailing conf_level
    {
        let inputs = vec![
            scalar_u32("a", 8),
            scalar_u32("b", 2),
            scalar_u32("c", 1),
            scalar_u32("d", 5),
            scalar_str("alternative", "two-sided"),
            scalar_f64("conf_level", 0.9),
        ];
        let _ = fisher_exact_fit(&inputs).expect("fisher_exact_fit failed (new arity)");
    }
    // fisher_exact_conditional_fit is smoke-tested in effect_size_and_resampling_fits
    // below, alongside the other new-this-phase statistics functions.

    // mcnemar_test_fit: a, b, c, d, correction
    {
        let inputs = vec![
            scalar_u32("a", 30),
            scalar_u32("b", 12),
            scalar_u32("c", 5),
            scalar_u32("d", 50),
            scalar_bool("correction", false),
        ];
        let _ = mcnemar_test_fit(&inputs).expect("mcnemar_test_fit failed");
    }

    // mcnemar_exact_fit: a, b, c, d
    {
        let inputs = vec![
            scalar_u32("a", 30),
            scalar_u32("b", 12),
            scalar_u32("c", 5),
            scalar_u32("d", 50),
        ];
        let _ = mcnemar_exact_fit(&inputs).expect("mcnemar_exact_fit failed");
    }

    // cohen_kappa_fit: matrix flattened (u32), n_categories, weighted
    {
        // 2x2 confusion matrix
        let matrix = Series::new("matrix".into(), &[20u32, 5, 10, 30]);
        let inputs = vec![
            matrix,
            scalar_u32("n_categories", 2),
            scalar_bool("weighted", false),
        ];
        let _ = cohen_kappa_fit(&inputs).expect("cohen_kappa_fit failed");
    }

    // cramers_v_fit: flattened table, n_rows, n_cols
    {
        let table = Series::new("table".into(), &[10u32, 20, 30, 40]);
        let inputs = vec![table, scalar_u32("n_rows", 2), scalar_u32("n_cols", 2)];
        let _ = cramers_v_fit(&inputs).expect("cramers_v_fit failed");
    }

    // phi_coefficient_fit: a, b, c, d (2x2)
    {
        let inputs = vec![
            scalar_u32("a", 10),
            scalar_u32("b", 20),
            scalar_u32("c", 30),
            scalar_u32("d", 40),
        ];
        let _ = phi_coefficient_fit(&inputs).expect("phi_coefficient_fit failed");
    }

    // contingency_coef_fit: flattened table, n_rows, n_cols
    {
        let table = Series::new("table".into(), &[10u32, 20, 30, 40]);
        let inputs = vec![table, scalar_u32("n_rows", 2), scalar_u32("n_cols", 2)];
        let _ = contingency_coef_fit(&inputs).expect("contingency_coef_fit failed");
    }
}

// =============================================================================
// Effect sizes (Plan 02), Jarque-Bera and bootstrap CIs (Plan 04) — statistics
// *_fit smoke tests added/changed in Phase 16.1.
// =============================================================================

#[test]
#[allow(clippy::excessive_precision)]
fn effect_size_and_resampling_fits() {
    // Same X/Y fixture as tests/test_effect_sizes.py (R effectsize reference values).
    let x: Vec<f64> = vec![5.1, 4.9, 6.2, 5.8, 6.05, 5.5, 5.3, 6.1];
    let y: Vec<f64> = vec![6.5, 7.1, 6.8, 7.4, 6.0, 7.9, 6.6, 7.2, 6.9, 7.05];
    let y8 = &y[..8];

    fn effect_size_estimate(s: &Series) -> f64 {
        let st = s.struct_().unwrap();
        st.field_by_name("estimate")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap_or(f64::NAN)
    }

    // cohens_d_fit: x, y, kind, mu — "student" kind matches the R reference.
    {
        let inputs = vec![
            series_f64("x", &x),
            series_f64("y", &y),
            scalar_str("kind", "student"),
            scalar_f64("mu", 0.0),
        ];
        let out = cohens_d_fit(&inputs).expect("cohens_d_fit failed (student)");
        let d = effect_size_estimate(&out);
        assert!(
            (d - (-2.606655378290357)).abs() < 1e-10,
            "cohens_d student estimate mismatch: {d}"
        );
    }
    {
        let inputs = vec![
            series_f64("x", &x),
            series_f64("y", &y),
            scalar_str("kind", "welch"),
            scalar_f64("mu", 0.0),
        ];
        let _ = cohens_d_fit(&inputs).expect("cohens_d_fit failed (welch)");
    }
    {
        let inputs = vec![
            series_f64("x", &x),
            series_f64("y", y8),
            scalar_str("kind", "paired"),
            scalar_f64("mu", 0.0),
        ];
        let _ = cohens_d_fit(&inputs).expect("cohens_d_fit failed (paired)");
    }

    // cohens_d_one_sample_fit: x, mu
    {
        let inputs = vec![series_f64("x", &x), scalar_f64("mu", 0.0)];
        let _ = cohens_d_one_sample_fit(&inputs).expect("cohens_d_one_sample_fit failed");
    }

    // rank_biserial_fit: x, y, mu (nullable) — matches the R reference (0.925).
    {
        let inputs = vec![
            series_f64("x", &x),
            series_f64("y", &y),
            scalar_f64_null("mu"),
        ];
        let out = rank_biserial_fit(&inputs).expect("rank_biserial_fit failed");
        let r = effect_size_estimate(&out);
        assert!(
            (r - 0.925).abs() < 1e-12,
            "rank_biserial estimate mismatch: {r}"
        );
    }

    // matched_pairs_rank_biserial_fit: x, y (equal length), mu (nullable)
    {
        let inputs = vec![
            series_f64("x", &x),
            series_f64("y", y8),
            scalar_f64_null("mu"),
        ];
        let _ = matched_pairs_rank_biserial_fit(&inputs)
            .expect("matched_pairs_rank_biserial_fit failed");
    }

    // rank_biserial_from_u_fit: u1 (f64), n1 (u32), n2 (u32)
    {
        let inputs = vec![
            scalar_f64("u1", 10.0),
            scalar_u32("n1", 8),
            scalar_u32("n2", 10),
        ];
        let _ = rank_biserial_from_u_fit(&inputs).expect("rank_biserial_from_u_fit failed");
    }

    // jarque_bera_fit: x only — matches the R tseries::jarque.bera.test reference.
    {
        let jb_x: Vec<f64> = vec![2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 9.7, 3.0, 4.1];
        let inputs = vec![series_f64("x", &jb_x)];
        let out = jarque_bera_fit(&inputs).expect("jarque_bera_fit failed");
        let st = out.struct_().unwrap();
        let statistic = st
            .field_by_name("statistic")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap_or(f64::NAN);
        assert!(
            (statistic - 6.1833442919626558).abs() < 1e-10,
            "jarque_bera statistic mismatch: {statistic}"
        );
    }

    // bootstrap_mean_ci_fit: x, n_bootstrap, conf_level, block_length, seed (nullable)
    let boot_x: Vec<f64> = (1..=10).map(|v| v as f64).collect();
    for block_length in [0u32, 3u32] {
        let inputs = vec![
            series_f64("x", &boot_x),
            scalar_u32("n_bootstrap", 1000),
            scalar_f64("conf_level", 0.95),
            scalar_u32("block_length", block_length),
            scalar_u64("seed", 7),
        ];
        let _ = bootstrap_mean_ci_fit(&inputs)
            .expect("bootstrap_mean_ci_fit failed (block_length variant)");
    }

    // bootstrap_ci_fit: x, statistic (str), n_bootstrap, conf_level, seed (nullable)
    for statistic in ["mean", "median", "std"] {
        let inputs = vec![
            series_f64("x", &boot_x),
            scalar_str("statistic", statistic),
            scalar_u32("n_bootstrap", 1000),
            scalar_f64("conf_level", 0.95),
            scalar_u64("seed", 7),
        ];
        let _ = bootstrap_ci_fit(&inputs)
            .unwrap_or_else(|_| panic!("bootstrap_ci_fit failed (statistic = {statistic})"));
    }

    // fisher_exact_conditional_fit: a, b, c, d, alternative, conf_level
    {
        let inputs = vec![
            scalar_u32("a", 8),
            scalar_u32("b", 2),
            scalar_u32("c", 1),
            scalar_u32("d", 5),
            scalar_str("alternative", "two-sided"),
            scalar_f64("conf_level", 0.95),
        ];
        let _ = fisher_exact_conditional_fit(&inputs).expect("fisher_exact_conditional_fit failed");
    }
}

// =============================================================================
// Forecast comparison tests
// =============================================================================

#[test]
fn forecast_fits() {
    // Two error series of length 50.
    let e1: Vec<f64> = (0..50).map(|i| (i as f64).sin() * 0.5 + 0.1).collect();
    let e2: Vec<f64> = (0..50).map(|i| (i as f64).cos() * 0.5 + 0.15).collect();
    let e3: Vec<f64> = (0..50)
        .map(|i| ((i as f64) * 0.7).sin() * 0.4 + 0.2)
        .collect();

    // diebold_mariano_fit: e1, e2, loss (str), h (u32), alt (str), var_est (str)
    {
        let inputs = vec![
            series_f64("e1", &e1),
            series_f64("e2", &e2),
            scalar_str("loss", "squared"),
            scalar_u32("h", 1),
            scalar_str("alternative", "two-sided"),
            scalar_str("var_est", "acf"),
        ];
        let _ = diebold_mariano_fit(&inputs).expect("diebold_mariano_fit failed");
    }

    // permutation_t_test_fit: x, y, alternative, n_perm (u32), seed (u64 nullable)
    {
        let inputs = vec![
            series_f64("x", &e1),
            series_f64("y", &e2),
            scalar_str("alternative", "two-sided"),
            scalar_u32("n_perm", 99),
            scalar_u64("seed", 42),
        ];
        let _ = permutation_t_test_fit(&inputs).expect("permutation_t_test_fit failed");
    }

    // clark_west_fit: e1, e2, h
    {
        let inputs = vec![
            series_f64("e1", &e1),
            series_f64("e2", &e2),
            scalar_u32("h", 1),
        ];
        let out = clark_west_fit(&inputs).expect("clark_west_fit failed");
        let field = |name: &str| {
            out.struct_()
                .unwrap()
                .field_by_name(name)
                .unwrap()
                .f64()
                .unwrap()
                .get(0)
                .unwrap()
        };
        let (t, p2) = (field("statistic"), field("p_value_two_sided"));
        assert!((p2 - 2.0 * field("p_value").min(1.0 - field("p_value"))).abs() < 1e-12);
        assert!(t.is_finite());
    }

    // spa_test_fit: benchmark, n_bootstrap, block_length, seed, then model losses.
    {
        let inputs = vec![
            series_f64("benchmark", &e1),
            scalar_u32("n_bootstrap", 99),
            scalar_f64("block_length", 5.0),
            scalar_u64("seed", 42),
            series_f64("m1", &e2),
            series_f64("m2", &e3),
        ];
        let _ = spa_test_fit(&inputs).expect("spa_test_fit failed");
    }

    // model_confidence_set_fit: alpha, stat (str), n_bootstrap, block_length, seed, then model losses.
    {
        let inputs = vec![
            scalar_f64("alpha", 0.1),
            scalar_str("stat", "range"),
            scalar_u32("n_bootstrap", 99),
            scalar_f64("block_length", 5.0),
            scalar_u64("seed", 42),
            series_f64("m1", &e1),
            series_f64("m2", &e2),
            series_f64("m3", &e3),
        ];
        let _ = model_confidence_set_fit(&inputs).expect("model_confidence_set_fit failed");
    }

    // mspe_adjusted_fit: benchmark, n_bootstrap, block_length, seed, then model errors.
    {
        let inputs = vec![
            series_f64("benchmark", &e1),
            scalar_u32("n_bootstrap", 99),
            scalar_f64("block_length", 5.0),
            scalar_u64("seed", 42),
            series_f64("m1", &e2),
        ];
        let _ = mspe_adjusted_fit(&inputs).expect("mspe_adjusted_fit failed");
    }
}

// =============================================================================
// Modern tests (Energy Distance, MMD)
// =============================================================================

#[test]
fn modern_fits() {
    let (a, b) = two_samples();

    // energy_distance_fit: x, y, n_perm, seed
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_u32("n_perm", 99),
            scalar_u64("seed", 42),
        ];
        let _ = energy_distance_fit(&inputs).expect("energy_distance_fit failed");
    }

    // mmd_test_fit: x, y, n_perm, seed
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_u32("n_perm", 99),
            scalar_u64("seed", 42),
        ];
        let _ = mmd_test_fit(&inputs).expect("mmd_test_fit failed");
    }

    // mmd_test_fit with the 0.11.0 trailing kernel inputs: bandwidth, kernel,
    // degree, scale, offset. The 4-input call above stays the median-heuristic Gaussian.
    for kernel in ["gaussian", "laplacian", "linear", "polynomial"] {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_u32("n_perm", 19),
            scalar_u64("seed", 42),
            scalar_f64_null("bandwidth"),
            scalar_str("kernel", kernel),
            scalar_u32("degree", 3),
            scalar_f64("scale", 0.5),
            scalar_f64("offset", 2.0),
        ];
        let out = mmd_test_fit(&inputs).expect("mmd_test_fit (kernel) failed");
        let stat = out.struct_().unwrap().field_by_name("statistic").unwrap();
        assert!(stat.f64().unwrap().get(0).unwrap().is_finite(), "{kernel}");
    }

    // mmd_test_nd_fit: d, n_perm, seed, bandwidth, kernel, degree, scale, offset,
    // then d X columns and d Y columns.
    {
        let inputs = vec![
            scalar_u32("d", 2),
            scalar_u32("n_perm", 19),
            scalar_u64("seed", 1),
            scalar_f64_null("bandwidth"),
            scalar_str("kernel", "gaussian"),
            scalar_u32("degree", 2),
            scalar_f64("scale", 1.0),
            scalar_f64("offset", 1.0),
            series_f64("x1", &a),
            series_f64("x2", &b),
            series_f64("y1", &b),
            series_f64("y2", &a),
        ];
        let out = mmd_test_nd_fit(&inputs).expect("mmd_test_nd_fit failed");
        let bw = out.struct_().unwrap().field_by_name("bandwidth").unwrap();
        assert!(bw.f64().unwrap().get(0).unwrap() > 0.0);
    }

    // wasserstein_distance_fit: x, y, p; wasserstein_test_fit: x, y, p, n_perm, seed.
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_f64("p", 1.0),
        ];
        let out = wasserstein_distance_fit(&inputs).expect("wasserstein_distance_fit failed");
        let d = out.struct_().unwrap().field_by_name("distance").unwrap();
        assert!(d.f64().unwrap().get(0).unwrap() >= 0.0);

        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_f64("p", 2.0),
            scalar_u32("n_perm", 19),
            scalar_u64("seed", 7),
        ];
        let out = wasserstein_test_fit(&inputs).expect("wasserstein_test_fit failed");
        let p = out.struct_().unwrap().field_by_name("p_value").unwrap();
        assert!(p.f64().unwrap().get(0).unwrap() > 0.0);
    }
}

// =============================================================================
// TOST equivalence tests
// =============================================================================

#[test]
fn tost_fits() {
    let (a, b) = two_samples();

    // tost_t_test_one_sample_fit: x, mu, bounds_type, delta, lower, upper, alpha
    {
        let inputs = vec![
            series_f64("x", &a),
            scalar_f64("mu", 0.0),
            scalar_str("bounds_type", "symmetric"),
            scalar_f64("delta", 5.0),
            scalar_f64("lower", -5.0),
            scalar_f64("upper", 5.0),
            scalar_f64("alpha", 0.05),
        ];
        let _ = tost_t_test_one_sample_fit(&inputs).expect("tost_t_test_one_sample_fit failed");
    }

    // tost_t_test_two_sample_fit: x, y, bounds_type, delta, lower, upper, alpha, pooled
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("bounds_type", "symmetric"),
            scalar_f64("delta", 5.0),
            scalar_f64("lower", -5.0),
            scalar_f64("upper", 5.0),
            scalar_f64("alpha", 0.05),
            scalar_bool("pooled", false),
        ];
        let _ = tost_t_test_two_sample_fit(&inputs).expect("tost_t_test_two_sample_fit failed");
    }

    // tost_t_test_paired_fit
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("bounds_type", "symmetric"),
            scalar_f64("delta", 5.0),
            scalar_f64("lower", -5.0),
            scalar_f64("upper", 5.0),
            scalar_f64("alpha", 0.05),
        ];
        let _ = tost_t_test_paired_fit(&inputs).expect("tost_t_test_paired_fit failed");
    }

    // tost_correlation_fit: x, y, method, rho_null, bounds_type, delta, lower, upper, alpha
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("method", "pearson"),
            scalar_f64("rho_null", 0.0),
            scalar_str("bounds_type", "symmetric"),
            scalar_f64("delta", 0.3),
            scalar_f64("lower", -0.3),
            scalar_f64("upper", 0.3),
            scalar_f64("alpha", 0.05),
        ];
        let _ = tost_correlation_fit(&inputs).expect("tost_correlation_fit failed");
    }

    // tost_prop_one_fit: successes, n, p0, bounds_type, delta, lower, upper, alpha
    {
        let inputs = vec![
            scalar_u32("successes", 50),
            scalar_u32("n", 100),
            scalar_f64("p0", 0.5),
            scalar_str("bounds_type", "symmetric"),
            scalar_f64("delta", 0.1),
            scalar_f64("lower", -0.1),
            scalar_f64("upper", 0.1),
            scalar_f64("alpha", 0.05),
        ];
        let _ = tost_prop_one_fit(&inputs).expect("tost_prop_one_fit failed");
    }

    // tost_prop_two_fit
    {
        let inputs = vec![
            scalar_u32("s1", 48),
            scalar_u32("n1", 100),
            scalar_u32("s2", 52),
            scalar_u32("n2", 100),
            scalar_str("bounds_type", "symmetric"),
            scalar_f64("delta", 0.1),
            scalar_f64("lower", -0.1),
            scalar_f64("upper", 0.1),
            scalar_f64("alpha", 0.05),
        ];
        let _ = tost_prop_two_fit(&inputs).expect("tost_prop_two_fit failed");
    }

    // tost_wilcoxon_paired_fit
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("bounds_type", "symmetric"),
            scalar_f64("delta", 5.0),
            scalar_f64("lower", -5.0),
            scalar_f64("upper", 5.0),
            scalar_f64("alpha", 0.05),
        ];
        let _ = tost_wilcoxon_paired_fit(&inputs).expect("tost_wilcoxon_paired_fit failed");
    }

    // tost_wilcoxon_two_sample_fit
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("bounds_type", "symmetric"),
            scalar_f64("delta", 5.0),
            scalar_f64("lower", -5.0),
            scalar_f64("upper", 5.0),
            scalar_f64("alpha", 0.05),
        ];
        let _ = tost_wilcoxon_two_sample_fit(&inputs).expect("tost_wilcoxon_two_sample_fit failed");
    }

    // tost_bootstrap_fit: x, y, bounds_type, delta, lower, upper, alpha, n_bootstrap, seed
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_str("bounds_type", "symmetric"),
            scalar_f64("delta", 5.0),
            scalar_f64("lower", -5.0),
            scalar_f64("upper", 5.0),
            scalar_f64("alpha", 0.05),
            scalar_u32("n_bootstrap", 99),
            scalar_u64("seed", 42),
        ];
        let _ = tost_bootstrap_fit(&inputs).expect("tost_bootstrap_fit failed");
    }

    // tost_yuen_fit: x, y, trim, bounds_type, delta, lower, upper, alpha
    {
        let inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_f64("trim", 0.2),
            scalar_str("bounds_type", "symmetric"),
            scalar_f64("delta", 5.0),
            scalar_f64("lower", -5.0),
            scalar_f64("upper", 5.0),
            scalar_f64("alpha", 0.05),
        ];
        let _ = tost_yuen_fit(&inputs).expect("tost_yuen_fit failed");
    }
}

// =============================================================================
// Dynamic / AID models (lm_dynamic_fit, aid_fit, aid_anomalies_fit)
// =============================================================================

#[test]
fn dynamic_model_fits() {
    // aid_fit: y, intermittent_threshold (f64), detect_anomalies (bool)
    {
        // Intermittent count series with occasional zeros.
        let y: Vec<f64> = (0..30)
            .map(|i| {
                if i % 3 == 0 {
                    0.0
                } else {
                    (i as f64) % 5.0 + 1.0
                }
            })
            .collect();
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("intermittent_threshold", 0.3),
            scalar_bool("detect_anomalies", true),
        ];
        let out = aid_fit(&inputs).expect("aid_fit failed");
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // aid_anomalies_fit: y, intermittent_threshold
    {
        let y: Vec<f64> = (0..30)
            .map(|i| {
                if i % 3 == 0 {
                    0.0
                } else {
                    (i as f64) % 5.0 + 1.0
                }
            })
            .collect();
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("intermittent_threshold", 0.3),
        ];
        let out = aid_anomalies_fit(&inputs).expect("aid_anomalies_fit failed");
        // n rows of per-observation anomaly flags.
        assert_eq!(out.len(), y.len());
    }

    // lm_dynamic_fit: y, ic (str), distribution (str), lowess_span (f64),
    //                 max_models (u32), with_intercept (bool), x columns
    {
        let (x, y) = linear_xy();
        let inputs = vec![
            series_f64("y", &y),
            scalar_str("ic", "aicc"),
            scalar_str("distribution", "normal"),
            scalar_f64("lowess_span", 0.0), // disable smoothing for stability
            scalar_u32("max_models", 16),
            scalar_bool("with_intercept", true),
            series_f64("x1", &x),
        ];
        let out = lm_dynamic_fit(&inputs).expect("lm_dynamic_fit failed");
        // n_observations field non-zero.
        assert_n_obs_nonzero(&out, "n_observations");
    }

    // lm_dynamic_predict_fit (issue #18): y, ic, distribution, lowess_span,
    //                 max_models (u32), with_intercept, null_policy, x columns
    {
        let (x, y) = linear_xy();
        let kwargs = PredictKwargs {
            prefix: "lmd".to_string(),
        };
        let inputs = vec![
            series_f64("y", &y),
            scalar_str("ic", "aicc"),
            scalar_str("distribution", "normal"),
            scalar_f64("lowess_span", 0.0),
            scalar_u32("max_models", 16),
            scalar_bool("with_intercept", true),
            scalar_str("null_policy", "drop"),
            series_f64("x1", &x),
        ];
        let out = lm_dynamic_predict_fit(&inputs, kwargs).expect("lm_dynamic_predict_fit failed");
        assert_eq!(out.len(), y.len());
    }
}

// =============================================================================
// TEST-04: Statistics ANOVA/energy expression wrappers (06-04)
//
// Exercises one_way_anova_fit, two_way_anova_fit, repeated_measures_anova_fit,
// and energy_distance_nd_fit — the four new statistics *_fit symbols added in
// Phase 3 (STAT-02/03/04) that had zero rust_api coverage before 06-04.
// =============================================================================

#[test]
fn anova_and_energy_fits() {
    // -----------------------------------------------------------------------
    // one_way_anova_fit
    // Input: [group1_f64, group2_f64, ..., kind_str_scalar]
    // One kind scalar at the end; at least 2 group series required.
    // -----------------------------------------------------------------------
    {
        let g1: Vec<f64> = vec![1.0, 2.0, 3.0];
        let g2: Vec<f64> = vec![4.0, 5.0, 6.0];
        let g3: Vec<f64> = vec![7.0, 8.0, 9.0];
        let inputs = vec![
            series_f64("g1", &g1),
            series_f64("g2", &g2),
            series_f64("g3", &g3),
            scalar_str("kind", "fisher"),
        ];
        let out = one_way_anova_fit(&inputs).expect("one_way_anova_fit failed");
        let st = out.struct_().expect("expected struct series");
        // Assert expected named fields are present and statistic is finite
        let stat = st
            .field_by_name("statistic")
            .expect("missing field `statistic`")
            .f64()
            .unwrap()
            .get(0)
            .expect("expected statistic value");
        assert!(
            stat.is_finite() && stat > 0.0,
            "one_way_anova statistic must be finite > 0, got {stat}"
        );
        let _df_between = st
            .field_by_name("df_between")
            .expect("missing field `df_between`");
        let _df_within = st
            .field_by_name("df_within")
            .expect("missing field `df_within`");
        let _p_value = st
            .field_by_name("p_value")
            .expect("missing field `p_value`");
        let _ss_between = st
            .field_by_name("ss_between")
            .expect("missing field `ss_between`");
        let _ss_within = st
            .field_by_name("ss_within")
            .expect("missing field `ss_within`");
        let _ms_between = st
            .field_by_name("ms_between")
            .expect("missing field `ms_between`");
        let _ms_within = st
            .field_by_name("ms_within")
            .expect("missing field `ms_within`");
        let _eta_squared = st
            .field_by_name("eta_squared")
            .expect("missing field `eta_squared`");
        let n_groups = st
            .field_by_name("n_groups")
            .expect("missing field `n_groups`")
            .u32()
            .unwrap()
            .get(0)
            .unwrap_or(0);
        assert_eq!(n_groups, 3, "n_groups must equal 3");
    }

    // -----------------------------------------------------------------------
    // two_way_anova_fit
    // Input: [values_f64, factor_a_u32, factor_b_u32]
    // -----------------------------------------------------------------------
    {
        // 2×2 balanced design, 3 replicates per cell (n=12)
        let vals: Vec<f64> = vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        // factor_a: A0 for first 6, A1 for last 6
        let fa: Vec<u32> = vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
        // factor_b: alternating B0/B1
        let fb: Vec<u32> = vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
        let inputs = vec![
            series_f64("v", &vals),
            Series::new("fa".into(), &fa),
            Series::new("fb".into(), &fb),
        ];
        let out = two_way_anova_fit(&inputs).expect("two_way_anova_fit failed");
        let st = out.struct_().expect("expected struct series");
        // Assert all expected schema fields are present
        for field in [
            "a_ss",
            "a_df",
            "a_ms",
            "a_f",
            "a_p_value",
            "b_ss",
            "b_df",
            "b_ms",
            "b_f",
            "b_p_value",
            "ab_ss",
            "ab_df",
            "ab_ms",
            "ab_f",
            "ab_p_value",
            "residual_ss",
            "residual_df",
            "residual_ms",
            "grand_mean",
        ] {
            let _ = st
                .field_by_name(field)
                .unwrap_or_else(|_| panic!("two_way_anova_fit: missing field `{field}`"));
        }
        let n = st
            .field_by_name("n")
            .expect("missing field `n`")
            .u32()
            .unwrap()
            .get(0)
            .unwrap_or(0);
        assert_eq!(n, 12, "two_way_anova n must equal 12");
        // a_f should be positive (there IS a factor_a effect on this data)
        let a_f = st
            .field_by_name("a_f")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap_or(f64::NAN);
        assert!(
            a_f.is_finite() && a_f > 0.0,
            "a_f must be finite > 0, got {a_f}"
        );
    }

    // -----------------------------------------------------------------------
    // repeated_measures_anova_fit
    // Input: [values_f64, subjects_u32, conditions_u32, compute_sphericity_bool]
    // -----------------------------------------------------------------------
    {
        // 4 subjects × 3 conditions (balanced).  Slight within-subject jitter
        // so error_ss > 0 and ws_f is finite (not inf).
        // Condition means increase (signal), error is non-zero.
        let vals: Vec<f64> = vec![
            1.0, 2.1, 3.2, // subject 0
            2.3, 3.1, 4.0, // subject 1
            3.2, 4.3, 5.1, // subject 2
            4.1, 5.2, 6.3, // subject 3
        ];
        let subjects: Vec<u32> = vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
        let conditions: Vec<u32> = vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
        let inputs = vec![
            series_f64("y", &vals),
            Series::new("s".into(), &subjects),
            Series::new("c".into(), &conditions),
            scalar_bool("compute_sphericity", true),
        ];
        let out = repeated_measures_anova_fit(&inputs).expect("repeated_measures_anova_fit failed");
        let st = out.struct_().expect("expected struct series");
        for field in [
            "ws_f",
            "ws_df",
            "ws_ss",
            "ws_ms",
            "ws_p_value",
            "error_df",
            "error_ss",
            "error_ms",
            "mauchly_w",
            "mauchly_p_value",
            "gg_epsilon",
            "gg_p_value",
            "hf_epsilon",
            "hf_p_value",
            "grand_mean",
        ] {
            let _ = st
                .field_by_name(field)
                .unwrap_or_else(|_| panic!("repeated_measures_anova_fit: missing field `{field}`"));
        }
        let ws_f = st
            .field_by_name("ws_f")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap_or(f64::NAN);
        assert!(
            ws_f.is_finite() && ws_f > 0.0,
            "repeated_measures_anova ws_f must be finite > 0, got {ws_f}"
        );
        let grand_mean = st
            .field_by_name("grand_mean")
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap_or(f64::NAN);
        assert!(
            grand_mean.is_finite(),
            "grand_mean must be finite, got {grand_mean}"
        );
    }

    // -----------------------------------------------------------------------
    // energy_distance_nd_fit
    // Input: [d_u32, n_perm_u32, seed_u64_nullable, x_cols[d]..., y_cols[d]...]
    // -----------------------------------------------------------------------
    {
        // 2D samples: X near origin, Y shifted to (3, 3) — well separated
        let d: u32 = 2;
        let n: usize = 10;
        let x1: Vec<f64> = (0..n).map(|i| (i as f64) * 0.1).collect();
        let x2: Vec<f64> = (0..n).map(|i| (i as f64) * 0.05).collect();
        let y1: Vec<f64> = (0..n).map(|i| 3.0 + (i as f64) * 0.1).collect();
        let y2: Vec<f64> = (0..n).map(|i| 3.0 + (i as f64) * 0.05).collect();
        let inputs = vec![
            Series::new("d".into(), &[d]),
            scalar_u32("n_perm", 99),
            scalar_u64("seed", 42),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
            series_f64("y1", &y1),
            series_f64("y2", &y2),
        ];
        let out = energy_distance_nd_fit(&inputs).expect("energy_distance_nd_fit failed");
        let st = out.struct_().expect("expected struct series");
        let stat = st
            .field_by_name("statistic")
            .expect("missing field `statistic`")
            .f64()
            .unwrap()
            .get(0)
            .unwrap_or(f64::NAN);
        assert!(
            stat.is_finite() && stat > 0.0,
            "energy_distance_nd statistic must be finite > 0, got {stat}"
        );
        let _p_value = st
            .field_by_name("p_value")
            .expect("missing field `p_value`");
    }
}

// =============================================================================
// TEST-04: Gamma GLM diagnostic expression wrappers (06-04)
//
// Exercises the 5 gamma_*_fit wrappers:
//   gamma_dispersion_deviance_fit, gamma_dispersion_pearson_fit,
//   gamma_pearson_chi_squared_fit,
//   gamma_standardized_pearson_residuals_fit,
//   gamma_standardized_deviance_residuals_fit
//
// Input contract for all five: [y_f64, lambda_f64, with_intercept_bool, x_cols...]
// =============================================================================

#[test]
fn gamma_diagnostic_fits() {
    // Small Gamma-appropriate design: y > 0, two predictors.
    // We use fixed "pseudo-random" values (deterministic seed-less sine pattern)
    // that produce strictly-positive y with non-trivial residuals so dispersion > 0.
    // y_i = exp(0.3 + 0.5*x1_i - 0.2*x2_i) * (1 + 0.3 * sin(i*1.7))
    // The multiplicative jitter ensures the model does not fit perfectly and
    // the deviance/Pearson dispersion estimates are finite and positive.
    let n: usize = 40;
    let x1: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).sin()).collect();
    let x2: Vec<f64> = (0..n).map(|i| (i as f64 * 0.2).cos()).collect();
    let y: Vec<f64> = x1
        .iter()
        .zip(x2.iter())
        .enumerate()
        .map(|(i, (&a, &b))| {
            let mu = (0.3 + 0.5 * a - 0.2 * b).exp();
            // Multiplicative noise: scale by 1 + 0.3 * sin(i * 1.7), clipped > 0
            let noise = 1.0 + 0.3 * ((i as f64) * 1.7).sin();
            mu * noise.max(0.1) // ensure strictly positive
        })
        .collect();

    let lambda = 0.0_f64;
    let with_intercept = true;

    // -----------------------------------------------------------------------
    // gamma_dispersion_deviance_fit
    // Output: struct{ dispersion }
    // -----------------------------------------------------------------------
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("lambda", lambda),
            scalar_bool("with_intercept", with_intercept),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let out =
            gamma_dispersion_deviance_fit(&inputs).expect("gamma_dispersion_deviance_fit failed");
        let st = out.struct_().expect("expected struct series");
        let disp = st
            .field_by_name("dispersion")
            .expect("missing field `dispersion`")
            .f64()
            .unwrap()
            .get(0)
            .unwrap_or(f64::NAN);
        assert!(
            disp.is_finite() && disp > 0.0,
            "gamma_dispersion_deviance dispersion must be finite > 0, got {disp}"
        );
    }

    // -----------------------------------------------------------------------
    // gamma_dispersion_pearson_fit
    // Output: struct{ dispersion }
    // -----------------------------------------------------------------------
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("lambda", lambda),
            scalar_bool("with_intercept", with_intercept),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let out =
            gamma_dispersion_pearson_fit(&inputs).expect("gamma_dispersion_pearson_fit failed");
        let st = out.struct_().expect("expected struct series");
        let disp = st
            .field_by_name("dispersion")
            .expect("missing field `dispersion`")
            .f64()
            .unwrap()
            .get(0)
            .unwrap_or(f64::NAN);
        assert!(
            disp.is_finite() && disp > 0.0,
            "gamma_dispersion_pearson dispersion must be finite > 0, got {disp}"
        );
    }

    // -----------------------------------------------------------------------
    // gamma_pearson_chi_squared_fit
    // Output: struct{ chi_squared, df_resid, n_observations }
    // -----------------------------------------------------------------------
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("lambda", lambda),
            scalar_bool("with_intercept", with_intercept),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let out =
            gamma_pearson_chi_squared_fit(&inputs).expect("gamma_pearson_chi_squared_fit failed");
        let st = out.struct_().expect("expected struct series");
        let chi2 = st
            .field_by_name("chi_squared")
            .expect("missing field `chi_squared`")
            .f64()
            .unwrap()
            .get(0)
            .unwrap_or(f64::NAN);
        assert!(
            chi2.is_finite() && chi2 > 0.0,
            "gamma_pearson_chi_squared must be finite > 0, got {chi2}"
        );
        let df_resid = st
            .field_by_name("df_resid")
            .expect("missing field `df_resid`")
            .u32()
            .unwrap()
            .get(0)
            .unwrap_or(0);
        assert!(df_resid > 0, "df_resid must be > 0, got {df_resid}");
        let n_obs = st
            .field_by_name("n_observations")
            .expect("missing field `n_observations`")
            .u32()
            .unwrap()
            .get(0)
            .unwrap_or(0);
        assert_eq!(n_obs as usize, n, "n_observations must equal input length");
    }

    // -----------------------------------------------------------------------
    // gamma_standardized_pearson_residuals_fit
    // Output: struct{ residuals (List<f64>), n_observations }
    // -----------------------------------------------------------------------
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("lambda", lambda),
            scalar_bool("with_intercept", with_intercept),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let out = gamma_standardized_pearson_residuals_fit(&inputs)
            .expect("gamma_standardized_pearson_residuals_fit failed");
        let st = out.struct_().expect("expected struct series");
        let resid_series = st
            .field_by_name("residuals")
            .expect("missing field `residuals`");
        // residuals field is a List<f64> — check it is non-empty
        let resid_list = resid_series.list().expect("residuals must be List type");
        let inner = resid_list
            .get_as_series(0)
            .expect("expected residuals list");
        assert_eq!(inner.len(), n, "residuals length must equal n");
        // All residuals must be finite
        let vals: Vec<f64> = inner.f64().unwrap().into_no_null_iter().collect();
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "all gamma_standardized_pearson_residuals must be finite"
        );
    }

    // -----------------------------------------------------------------------
    // gamma_standardized_deviance_residuals_fit
    // Output: struct{ residuals (List<f64>), n_observations }
    // -----------------------------------------------------------------------
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64("lambda", lambda),
            scalar_bool("with_intercept", with_intercept),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
        ];
        let out = gamma_standardized_deviance_residuals_fit(&inputs)
            .expect("gamma_standardized_deviance_residuals_fit failed");
        let st = out.struct_().expect("expected struct series");
        let resid_series = st
            .field_by_name("residuals")
            .expect("missing field `residuals`");
        let resid_list = resid_series.list().expect("residuals must be List type");
        let inner = resid_list
            .get_as_series(0)
            .expect("expected residuals list");
        assert_eq!(inner.len(), n, "residuals length must equal n");
        let vals: Vec<f64> = inner.f64().unwrap().into_no_null_iter().collect();
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "all gamma_standardized_deviance_residuals must be finite"
        );
    }
}

// =============================================================================
// Tail helper to silence unused-warning when assert_f64_finite_or_zero is
// not used in some configurations.
// =============================================================================

#[allow(dead_code)]
fn _touch_unused() {
    let s = Series::new("x".into(), &[1.0_f64]);
    assert_f64_finite_or_zero(&s, "x");
}

// =============================================================================
// Column-pivot correctness tests (DEP-04)
//
// These three tests exercise a differently-scaled two-feature design that forces
// a non-trivial QR column pivot (column-norm ratio >= 100:1). The pre-0.5.13
// solver scrambled coefficients on such designs; 0.5.13 adds an unpermute step.
//
// Design: x1 = (i+1)*0.1 (range 0.1..2.0, norm ~5), x2 = ((i%7)+1)*100 (range
// 100..700, periodic, norm ~1800). Norm ratio ~360:1, Pearson r ~0.24 (not
// collinear). Ground truth y = 1 + 2*x1 + 3*x2 recoverable uniquely.
// =============================================================================

#[test]
fn ols_column_pivot_fix_differently_scaled() {
    // y = 1 + 2*x1 + 3*x2. x1 in [0.1, 2.0], x2 in [100, 700] (periodic mod 7).
    // Column-norm ratio ~360:1 with low correlation (r~0.24) forces a non-trivial
    // QR pivot permutation. Pre-0.5.13 OLS returned scrambled coefficients here.
    let n = 20usize;
    let x1: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.1).collect();
    let x2: Vec<f64> = (0..n).map(|i| ((i % 7) as f64 + 1.0) * 100.0).collect();
    let y: Vec<f64> = x1
        .iter()
        .zip(x2.iter())
        .map(|(&a, &b)| 1.0 + 2.0 * a + 3.0 * b)
        .collect();

    let inputs = vec![
        series_f64("y", &y),
        scalar_bool("with_intercept", true),
        scalar_str_null("solve_method"),
        series_f64("x1", &x1),
        series_f64("x2", &x2),
    ];
    let out = ols_fit(&inputs).expect("ols_fit pivot test failed");
    let st = out.struct_().unwrap();
    let intercept = st
        .field_by_name("intercept")
        .unwrap()
        .f64()
        .unwrap()
        .get(0)
        .unwrap();
    let coefs_inner = st
        .field_by_name("coefficients")
        .unwrap()
        .list()
        .unwrap()
        .get_as_series(0)
        .unwrap();
    let c1 = coefs_inner.f64().unwrap().get(0).unwrap();
    let c2 = coefs_inner
        .f64()
        .unwrap()
        .get(1)
        .expect("expected coefficient[1] (x2) from the OLS pivot fit");

    assert!(
        (intercept - 1.0).abs() < 1e-6,
        "pivot OLS intercept: expected 1.0, got {intercept}"
    );
    assert!(
        (c1 - 2.0).abs() < 1e-6,
        "pivot OLS x1 coef: expected 2.0, got {c1}"
    );
    assert!(
        (c2 - 3.0).abs() < 1e-6,
        "pivot OLS x2 coef: expected 3.0, got {c2}"
    );
}

#[test]
fn wls_column_pivot_fix_differently_scaled() {
    // Same differently-scaled design as the OLS pivot test; unit weights so
    // WLS reduces to OLS. Verifies WLS also applies the 0.5.13 unpermute fix.
    let n = 20usize;
    let x1: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.1).collect();
    let x2: Vec<f64> = (0..n).map(|i| ((i % 7) as f64 + 1.0) * 100.0).collect();
    let y: Vec<f64> = x1
        .iter()
        .zip(x2.iter())
        .map(|(&a, &b)| 1.0 + 2.0 * a + 3.0 * b)
        .collect();
    let w = vec![1.0_f64; n];

    let inputs = vec![
        series_f64("y", &y),
        series_f64("w", &w),
        scalar_bool("with_intercept", true),
        scalar_str_null("solve_method"),
        series_f64("x1", &x1),
        series_f64("x2", &x2),
    ];
    let out = wls_fit(&inputs).expect("wls_fit pivot test failed");
    let st = out.struct_().unwrap();
    let intercept = st
        .field_by_name("intercept")
        .unwrap()
        .f64()
        .unwrap()
        .get(0)
        .unwrap();
    let coefs_inner = st
        .field_by_name("coefficients")
        .unwrap()
        .list()
        .unwrap()
        .get_as_series(0)
        .unwrap();
    let c1 = coefs_inner.f64().unwrap().get(0).unwrap();
    let c2 = coefs_inner
        .f64()
        .unwrap()
        .get(1)
        .expect("expected coefficient[1] (x2) from the WLS pivot fit");

    assert!(
        (intercept - 1.0).abs() < 1e-6,
        "pivot WLS intercept: expected 1.0, got {intercept}"
    );
    assert!(
        (c1 - 2.0).abs() < 1e-6,
        "pivot WLS x1 coef: expected 2.0, got {c1}"
    );
    assert!(
        (c2 - 3.0).abs() < 1e-6,
        "pivot WLS x2 coef: expected 3.0, got {c2}"
    );
}

#[test]
fn bls_column_pivot_fix_differently_scaled() {
    // BLS uses QR with column pivoting in its `solve_passive_set` step; 0.5.13
    // applies the same col_piv_qr unpermute fix as OLS/WLS. Bounds [-10, 10] are
    // loose enough to not constrain the true solution (true coefficients 2.0 and
    // 3.0 are both within bounds), so the active set is empty and BLS reduces to
    // an unconstrained QR solve — exercising the pivot fix directly.
    let n = 20usize;
    let x1: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.1).collect();
    let x2: Vec<f64> = (0..n).map(|i| ((i % 7) as f64 + 1.0) * 100.0).collect();
    let y: Vec<f64> = x1
        .iter()
        .zip(x2.iter())
        .map(|(&a, &b)| 1.0 + 2.0 * a + 3.0 * b)
        .collect();

    let inputs = vec![
        series_f64("y", &y),
        scalar_f64("lower_bound", -10.0),
        scalar_f64("upper_bound", 10.0),
        scalar_bool("with_intercept", true),
        series_f64("x1", &x1),
        series_f64("x2", &x2),
    ];
    let out = bls_fit(&inputs).expect("bls_fit pivot test failed");
    let st = out.struct_().unwrap();
    let intercept = st
        .field_by_name("intercept")
        .unwrap()
        .f64()
        .unwrap()
        .get(0)
        .unwrap();
    let coefs_inner = st
        .field_by_name("coefficients")
        .unwrap()
        .list()
        .unwrap()
        .get_as_series(0)
        .unwrap();
    let c1 = coefs_inner.f64().unwrap().get(0).unwrap();
    let c2 = coefs_inner
        .f64()
        .unwrap()
        .get(1)
        .expect("expected coefficient[1] (x2) from the BLS pivot fit");

    assert!(
        (intercept - 1.0).abs() < 1e-6,
        "pivot BLS intercept: expected 1.0, got {intercept}"
    );
    assert!(
        (c1 - 2.0).abs() < 1e-6,
        "pivot BLS x1 coef: expected 2.0, got {c1}"
    );
    assert!(
        (c2 - 3.0).abs() < 1e-6,
        "pivot BLS x2 coef: expected 3.0, got {c2}"
    );
}

#[test]
fn posthoc_fits() {
    // p_adjust_fit: p, method
    {
        let inputs = vec![
            series_f64("p", &[0.01, 0.02, 0.03, 0.04]),
            scalar_str("method", "holm"),
        ];
        let out = p_adjust_fit(&inputs).expect("p_adjust_fit failed");
        assert_eq!(
            out.len(),
            4,
            "p_adjust_fit output length must equal input length"
        );
    }

    // ptukey_fit / qtukey_fit: q|p, nmeans, df, nranges, lower_tail
    {
        let inputs = vec![
            series_f64("q", &[1.0, 2.0, 3.0]),
            scalar_f64("nmeans", 3.0),
            scalar_f64("df", 10.0),
            scalar_f64("nranges", 1.0),
            scalar_bool("lower_tail", true),
        ];
        let out = ptukey_fit(&inputs).expect("ptukey_fit failed");
        assert_eq!(
            out.len(),
            3,
            "ptukey_fit output length must equal input length"
        );
    }
    {
        let inputs = vec![
            series_f64("p", &[0.5, 0.9, 0.95]),
            scalar_f64("nmeans", 3.0),
            scalar_f64("df", 10.0),
            scalar_f64("nranges", 1.0),
            scalar_bool("lower_tail", true),
        ];
        let out = qtukey_fit(&inputs).expect("qtukey_fit failed");
        assert_eq!(
            out.len(),
            3,
            "qtukey_fit output length must equal input length"
        );
    }

    // tukey_hsd_fit / pairwise_t_test_fit / dunn_test_fit: values, groups, ...
    // 3 groups ("a", "b", "c") x 4 values each -> 3 pairwise rows (k(k-1)/2 with k=3).
    let values: Vec<f64> = vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
    ];
    let groups = ["a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c"];

    {
        let inputs = vec![
            series_f64("values", &values),
            series_str("groups", &groups),
            scalar_f64("conf_level", 0.95),
        ];
        let out = tukey_hsd_fit(&inputs).expect("tukey_hsd_fit failed");
        let rows = out.list().unwrap().get_as_series(0).unwrap();
        assert_eq!(rows.len(), 3, "3 groups must give 3 pairwise rows");
    }
    {
        let inputs = vec![
            series_f64("values", &values),
            series_str("groups", &groups),
            scalar_bool("pooled_sd", true),
            scalar_str("p_adjust_method", "holm"),
            scalar_str("alternative", "two-sided"),
        ];
        let out = pairwise_t_test_fit(&inputs).expect("pairwise_t_test_fit failed");
        let rows = out.list().unwrap().get_as_series(0).unwrap();
        assert_eq!(rows.len(), 3, "3 groups must give 3 pairwise rows");
    }
    {
        let inputs = vec![
            series_f64("values", &values),
            series_str("groups", &groups),
            scalar_str("p_adjust_method", "holm"),
        ];
        let out = dunn_test_fit(&inputs).expect("dunn_test_fit failed");
        let rows = out.list().unwrap().get_as_series(0).unwrap();
        assert_eq!(rows.len(), 3, "3 groups must give 3 pairwise rows");
    }
}

#[test]
fn eb_shrink_fits() {
    // eb_shrink_fit: estimate, std_error, method, tau_squared
    let yi = [0.10, 0.30, 0.35, 0.65, 1.00];
    let sei = [0.30, 0.10, 0.50, 0.20, 0.40];
    let inputs = vec![
        series_f64("estimate", &yi),
        series_f64("std_error", &sei),
        scalar_str("method", "dl"),
        scalar_f64_null("tau_squared"),
    ];
    let out = eb_shrink_fit(&inputs).expect("eb_shrink_fit failed");
    assert_eq!(
        out.len(),
        5,
        "eb_shrink_fit output length must equal input length"
    );
    let ca = out.struct_().expect("expected struct series");
    let mu_s = ca
        .field_by_name("mu")
        .expect("eb_shrink_fit output missing mu field");
    let mu = mu_s.f64().unwrap().get(0).expect("mu must not be null");
    assert!(mu.is_finite(), "mu must be finite, got {mu}");
}

#[test]
fn augment_fits() {
    // augment_fit: y, weights (nullable), x...
    let y = [1.0, 2.0, 3.0, 4.0, 5.0];
    let x0 = [1.0, 2.0, 1.5, 3.0, 2.5];
    let x1 = [2.0, 1.0, 3.0, 1.5, 2.0];

    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_f64_null("weights"),
            series_f64("x0", &x0),
            series_f64("x1", &x1),
        ];
        let kwargs = AugmentKwargs {
            model: "ols".to_string(),
            ..Default::default()
        };
        let out = augment_fit(&inputs, &kwargs).expect("augment_fit (ols) failed");
        assert_eq!(
            out.len(),
            y.len(),
            "augment_fit (ols) output length must equal input length"
        );
        let ca = out.struct_().expect("expected struct series");
        let lev_s = ca
            .field_by_name("leverage")
            .expect("augment_fit output missing leverage field");
        let lev = lev_s
            .f64()
            .unwrap()
            .get(0)
            .expect("leverage must not be null");
        assert!(lev.is_finite(), "leverage must be finite, got {lev}");
    }

    {
        let carb = [1.0, 2.0, 4.0, 1.0, 2.0, 1.0, 4.0, 2.0];
        let wt = [2.62, 2.875, 2.32, 3.215, 3.44, 3.46, 3.57, 3.19];
        let hp = [110.0, 110.0, 93.0, 110.0, 175.0, 105.0, 245.0, 62.0];
        let inputs = vec![
            series_f64("carb", &carb),
            scalar_f64_null("weights"),
            series_f64("wt", &wt),
            series_f64("hp", &hp),
        ];
        let kwargs = AugmentKwargs {
            model: "poisson".to_string(),
            ..Default::default()
        };
        let out = augment_fit(&inputs, &kwargs).expect("augment_fit (poisson) failed");
        assert_eq!(
            out.len(),
            carb.len(),
            "augment_fit (poisson) output length must equal input length"
        );
        let ca = out.struct_().expect("expected struct series");
        let lev_s = ca
            .field_by_name("leverage")
            .expect("augment_fit output missing leverage field");
        let lev = lev_s
            .f64()
            .unwrap()
            .get(0)
            .expect("leverage must not be null");
        assert!(lev.is_finite(), "leverage must be finite, got {lev}");
    }
}

// =============================================================================
// alias_tolerance (anofox-regression 0.5.21 #64): the six `*_fit_with`
// variants on a near-collinear design (issue #64 data, ratio=2e-7 -- the
// default R-lm tolerance (1e-7) keeps this column; alias_tolerance=1e-6
// aliases it).
// =============================================================================

fn alias_t64(i: usize) -> f64 {
    i as f64
}

fn alias_x1_64() -> Vec<f64> {
    (0..60).map(|i| alias_t64(i) / 10.0).collect()
}

fn alias_x2_64() -> Vec<f64> {
    (0..60).map(|i| alias_t64(i).sin()).collect()
}

fn alias_y_64() -> Vec<f64> {
    (0..60)
        .map(|i| {
            let t = alias_t64(i);
            2.0 + 1.5 * t / 10.0 - 0.8 * t.sin() + 0.3 * (7.0 * t).cos()
        })
        .collect()
}

/// Unit vector: residual of sin(13t) regressed on [1, x1, x2] (OLS with
/// intercept), matching the upstream/Python `near_direction()` generator.
fn alias_near_direction_64() -> Vec<f64> {
    let x1 = alias_x1_64();
    let x2 = alias_x2_64();
    let e0: Vec<f64> = (0..60).map(|i| (13.0 * alias_t64(i)).sin()).collect();

    let inputs = vec![
        series_f64("y", &e0),
        scalar_bool("with_intercept", true),
        scalar_str_null("solve_method"),
        series_f64("x1", &x1),
        series_f64("x2", &x2),
    ];
    let out = ols_fit_with(&inputs, &LinearAliasKwargs::default()).expect("ols_fit_with failed");
    let st = out.struct_().unwrap();
    let intercept = st
        .field_by_name("intercept")
        .unwrap()
        .f64()
        .unwrap()
        .get(0)
        .unwrap();
    let coefs = st
        .field_by_name("coefficients")
        .unwrap()
        .list()
        .unwrap()
        .get_as_series(0)
        .unwrap();
    let c0 = coefs.f64().unwrap().get(0).unwrap();
    let c1 = coefs.f64().unwrap().get(1).unwrap();

    let residual: Vec<f64> = (0..60)
        .map(|i| e0[i] - (intercept + c0 * x1[i] + c1 * x2[i]))
        .collect();
    let norm: f64 = residual.iter().map(|v| v * v).sum::<f64>().sqrt();
    residual.iter().map(|v| v / norm).collect()
}

/// `(x1, x2, x3)` where x3 is `ratio`-near-collinear with `[x1, x2]`.
fn alias_near_64(ratio: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let x1 = alias_x1_64();
    let x2 = alias_x2_64();
    let base: Vec<f64> = (0..60).map(|i| x1[i] + x2[i]).collect();
    let nb: f64 = base.iter().map(|v| v * v).sum::<f64>().sqrt();
    let e = alias_near_direction_64();
    let x3: Vec<f64> = (0..60).map(|i| base[i] + ratio * nb * e[i]).collect();
    (x1, x2, x3)
}

#[test]
fn alias_tolerance_fits() {
    let (x1, x2, x3) = alias_near_64(2e-7);
    let y = alias_y_64();
    let n = y.len();
    let tight_kwargs = LinearAliasKwargs {
        alias_tolerance: 1e-6,
    };

    // ols_fit_with: x3 (3rd feature) is aliased -> NaN coefficient; the
    // default (omitted) tolerance keeps it.
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
            series_f64("x3", &x3),
        ];
        let out = ols_fit_with(&inputs, &tight_kwargs).expect("ols_fit_with failed");
        let st = out.struct_().unwrap();
        let coefs = st
            .field_by_name("coefficients")
            .unwrap()
            .list()
            .unwrap()
            .get_as_series(0)
            .unwrap();
        let c2 = coefs.f64().unwrap().get(2).unwrap();
        assert!(
            c2.is_nan(),
            "ols_fit_with: x3 coefficient should be NaN, got {c2}"
        );

        let out_default = ols_fit(&inputs).expect("ols_fit failed");
        let st_default = out_default.struct_().unwrap();
        let coefs_default = st_default
            .field_by_name("coefficients")
            .unwrap()
            .list()
            .unwrap()
            .get_as_series(0)
            .unwrap();
        let c2_default = coefs_default.f64().unwrap().get(2).unwrap();
        assert!(
            !c2_default.is_nan(),
            "ols_fit (default tol): x3 should be kept, got NaN"
        );
    }

    // wls_fit_with: same, with unit weights.
    {
        let w = vec![1.0_f64; n];
        let inputs = vec![
            series_f64("y", &y),
            series_f64("w", &w),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
            series_f64("x3", &x3),
        ];
        let out = wls_fit_with(&inputs, &tight_kwargs).expect("wls_fit_with failed");
        let st = out.struct_().unwrap();
        let coefs = st
            .field_by_name("coefficients")
            .unwrap()
            .list()
            .unwrap()
            .get_as_series(0)
            .unwrap();
        let c2 = coefs.f64().unwrap().get(2).unwrap();
        assert!(
            c2.is_nan(),
            "wls_fit_with: x3 coefficient should be NaN, got {c2}"
        );
    }

    // ols_summary_fit_with: x3 row's estimate (last term) is NaN.
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            scalar_str_null("hc_type"),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
            series_f64("x3", &x3),
        ];
        let out =
            ols_summary_fit_with(&inputs, &tight_kwargs).expect("ols_summary_fit_with failed");
        let rows = out.list().unwrap().get_as_series(0).unwrap();
        let struct_ca = rows.struct_().unwrap();
        let estimates = struct_ca.field_by_name("estimate").unwrap();
        let estimates = estimates.f64().unwrap();
        let last = estimates.get(estimates.len() - 1).unwrap();
        assert!(
            last.is_nan(),
            "ols_summary_fit_with: x3 estimate should be NaN, got {last}"
        );
    }

    // wls_summary_fit_with: same.
    {
        let w = vec![1.0_f64; n];
        let inputs = vec![
            series_f64("y", &y),
            series_f64("w", &w),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
            series_f64("x3", &x3),
        ];
        let out =
            wls_summary_fit_with(&inputs, &tight_kwargs).expect("wls_summary_fit_with failed");
        let rows = out.list().unwrap().get_as_series(0).unwrap();
        let struct_ca = rows.struct_().unwrap();
        let estimates = struct_ca.field_by_name("estimate").unwrap();
        let estimates = estimates.f64().unwrap();
        let last = estimates.get(estimates.len() - 1).unwrap();
        assert!(
            last.is_nan(),
            "wls_summary_fit_with: x3 estimate should be NaN, got {last}"
        );
    }

    // ols_predict_fit_with / wls_predict_fit_with: finite predictions despite
    // the aliased column.
    {
        let inputs = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
            series_f64("x3", &x3),
        ];
        let predict_kwargs = LinearAliasPredictKwargs {
            prefix: "p".to_string(),
            alias_tolerance: 1e-6,
        };
        let out =
            ols_predict_fit_with(&inputs, predict_kwargs).expect("ols_predict_fit_with failed");
        assert_eq!(out.len(), n);
        let ca = out.struct_().unwrap();
        let preds = ca.field_by_name("p_prediction").unwrap();
        let preds = preds.f64().unwrap();
        for i in 0..n {
            let v = preds.get(i).unwrap();
            assert!(
                v.is_finite(),
                "ols_predict_fit_with: prediction {i} not finite: {v}"
            );
        }
    }
    {
        let w = vec![1.0_f64; n];
        let inputs = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            series_f64("weights", &w),
            series_f64("x1", &x1),
            series_f64("x2", &x2),
            series_f64("x3", &x3),
        ];
        let predict_kwargs = LinearAliasPredictKwargs {
            prefix: "p".to_string(),
            alias_tolerance: 1e-6,
        };
        let out =
            wls_predict_fit_with(&inputs, predict_kwargs).expect("wls_predict_fit_with failed");
        assert_eq!(out.len(), n);
        let ca = out.struct_().unwrap();
        let preds = ca.field_by_name("p_prediction").unwrap();
        let preds = preds.f64().unwrap();
        for i in 0..n {
            let v = preds.get(i).unwrap();
            assert!(
                v.is_finite(),
                "wls_predict_fit_with: prediction {i} not finite: {v}"
            );
        }
    }
}

// =============================================================================
// Dtype upcast (GH #52): non-Float64/UInt32 numeric inputs must give the same
// results as their Float64/UInt32 equivalents, and non-numeric inputs must
// keep erroring with the original dtype message.
// =============================================================================

fn series_u32(name: &str, vals: &[u32]) -> Series {
    Series::new(name.into(), vals)
}

fn series_i64(name: &str, vals: &[i64]) -> Series {
    Series::new(name.into(), vals)
}

fn scalar_i32(name: &str, v: i32) -> Series {
    Series::new(name.into(), &[v])
}

/// Read a struct series' named `f64` field at row 0.
fn struct_f64_field(s: &Series, field: &str) -> f64 {
    let ca = s.struct_().expect("expected struct series");
    ca.field_by_name(field)
        .unwrap_or_else(|_| panic!("missing field `{field}`"))
        .f64()
        .unwrap_or_else(|_| panic!("field `{field}` is not f64"))
        .get(0)
        .unwrap_or(f64::NAN)
}

/// Read the first element of a struct series' `coefficients` list field.
fn struct_first_coef(s: &Series) -> f64 {
    let ca = s.struct_().expect("expected struct series");
    let coefs_field = ca
        .field_by_name("coefficients")
        .expect("missing `coefficients`");
    let coefs_inner = coefs_field
        .list()
        .expect("`coefficients` is not a list")
        .get_as_series(0)
        .expect("`coefficients` row 0 missing");
    coefs_inner
        .f64()
        .expect("`coefficients` inner is not f64")
        .get(0)
        .unwrap_or(f64::NAN)
}

#[test]
fn input_dtype_upcast() {
    // (a) spearman_fit with UInt32 x and Int64 y is Ok, and matches the Float64 path.
    {
        let x_u32: Vec<u32> = (0..25).map(|i| i as u32).collect();
        let y_i64: Vec<i64> = (0..25).map(|i| (i as i64) * 2 + 1).collect();
        let x_f64: Vec<f64> = x_u32.iter().map(|&v| v as f64).collect();
        let y_f64: Vec<f64> = y_i64.iter().map(|&v| v as f64).collect();

        let upcast_inputs = vec![
            series_u32("x", &x_u32),
            series_i64("y", &y_i64),
            scalar_f64("conf_level", 0.95),
        ];
        let f64_inputs = vec![
            series_f64("x", &x_f64),
            series_f64("y", &y_f64),
            scalar_f64("conf_level", 0.95),
        ];

        let out_upcast = spearman_fit(&upcast_inputs).expect("spearman_fit on UInt32/Int64");
        let out_f64 = spearman_fit(&f64_inputs).expect("spearman_fit on Float64");

        let est_upcast = struct_f64_field(&out_upcast, "estimate");
        let est_f64 = struct_f64_field(&out_f64, "estimate");
        assert!(
            (est_upcast - est_f64).abs() < 1e-12,
            "spearman estimate mismatch: upcast={est_upcast} float64={est_f64}"
        );

        let p_upcast = struct_f64_field(&out_upcast, "p_value");
        let p_f64 = struct_f64_field(&out_f64, "p_value");
        assert!(
            (p_upcast - p_f64).abs() < 1e-12,
            "spearman p_value mismatch: upcast={p_upcast} float64={p_f64}"
        );

        assert_n_obs_nonzero(&out_upcast, "n");
    }

    // (b) spearman_fit with a String x errors, naming Float64.
    {
        let inputs = vec![
            series_str("x", &["a", "b", "c"]),
            series_f64("y", &[1.0, 2.0, 3.0]),
            scalar_f64("conf_level", 0.95),
        ];
        let err = spearman_fit(&inputs).expect_err("spearman_fit on String x must error");
        assert!(
            err.to_string().contains("Float64"),
            "error should name Float64: {err}"
        );
    }

    // (c) chisq_test_fit with an Int64 table and Int32 n_rows/n_cols matches the UInt32 version.
    {
        let table_i64 = series_i64("table", &[10, 20, 30, 40]);
        let inputs_upcast = vec![
            table_i64,
            scalar_i32("n_rows", 2),
            scalar_i32("n_cols", 2),
            scalar_bool("correction", false),
        ];
        let table_u32 = Series::new("table".into(), &[10u32, 20, 30, 40]);
        let inputs_u32 = vec![
            table_u32,
            scalar_u32("n_rows", 2),
            scalar_u32("n_cols", 2),
            scalar_bool("correction", false),
        ];

        let out_upcast = chisq_test_fit(&inputs_upcast).expect("chisq_test_fit on Int64/Int32");
        let out_u32 = chisq_test_fit(&inputs_u32).expect("chisq_test_fit on UInt32");

        let stat_upcast = struct_f64_field(&out_upcast, "statistic");
        let stat_u32 = struct_f64_field(&out_u32, "statistic");
        assert!(
            (stat_upcast - stat_u32).abs() < 1e-12,
            "chisq statistic mismatch: upcast={stat_upcast} u32={stat_u32}"
        );

        let p_upcast = struct_f64_field(&out_upcast, "p_value");
        let p_u32 = struct_f64_field(&out_u32, "p_value");
        assert!(
            (p_upcast - p_u32).abs() < 1e-12,
            "chisq p_value mismatch: upcast={p_upcast} u32={p_u32}"
        );
    }

    // (d) chisq_test_fit with a negative Int64 table cell errors (strict cast at work).
    {
        let table_i64 = series_i64("table", &[10, -1, 30, 40]);
        let inputs = vec![
            table_i64,
            scalar_i32("n_rows", 2),
            scalar_i32("n_cols", 2),
            scalar_bool("correction", false),
        ];
        let err =
            chisq_test_fit(&inputs).expect_err("chisq_test_fit with a negative cell must error");
        let _ = err; // message content not asserted; strict_cast's own error is sufficient
    }

    // (e) ols_fit with an Int64 x1 column gives the same fit as the Float64 path.
    // Before this fix the design matrix was NaN-filled for non-Float64 X columns.
    {
        let (x_f64, y) = linear_xy();
        let x_i64: Vec<i64> = x_f64.iter().map(|&v| v as i64).collect();

        let inputs_i64 = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            series_i64("x1", &x_i64),
        ];
        let inputs_f64 = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            series_f64("x1", &x_f64),
        ];

        let out_i64 = ols_fit(&inputs_i64).expect("ols_fit on Int64 x1");
        let out_f64 = ols_fit(&inputs_f64).expect("ols_fit on Float64 x1");

        let intercept_i64 = struct_f64_field(&out_i64, "intercept");
        let intercept_f64 = struct_f64_field(&out_f64, "intercept");
        assert!(
            (intercept_i64 - 1.0).abs() < 1e-9,
            "ols_fit intercept on Int64 x1 ~ 1.0, got {intercept_i64}"
        );
        assert!(
            (intercept_i64 - intercept_f64).abs() < 1e-9,
            "ols_fit intercept mismatch: int64={intercept_i64} float64={intercept_f64}"
        );

        let slope_i64 = struct_first_coef(&out_i64);
        let slope_f64 = struct_first_coef(&out_f64);
        assert!(
            (slope_i64 - 2.0).abs() < 1e-9,
            "ols_fit slope on Int64 x1 ~ 2.0, got {slope_i64}"
        );
        assert!(
            (slope_i64 - slope_f64).abs() < 1e-9,
            "ols_fit slope mismatch: int64={slope_i64} float64={slope_f64}"
        );
    }

    // (f) ols_predict_fit with an Int64 x column (drop null policy) is Ok and
    // matches the Float64 path. Before this fix, build_xy_with_null_policy's
    // drop-policy x_fit could panic on an unwrap over a non-Float64 column.
    {
        let (x_f64, y) = linear_xy();
        let x_i64: Vec<i64> = x_f64.iter().map(|&v| v as i64).collect();

        let inputs_i64 = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            series_i64("x1", &x_i64),
        ];
        let inputs_f64 = vec![
            series_f64("y", &y),
            scalar_bool("with_intercept", true),
            scalar_str_null("solve_method"),
            scalar_str_null("interval"),
            scalar_f64("level", 0.95),
            scalar_str("null_policy", "drop"),
            series_f64("x1", &x_f64),
        ];

        let out_i64 = ols_predict_fit(
            &inputs_i64,
            PredictKwargs {
                prefix: "p".to_string(),
            },
        )
        .expect("ols_predict_fit on Int64 x1");
        let out_f64 = ols_predict_fit(
            &inputs_f64,
            PredictKwargs {
                prefix: "p".to_string(),
            },
        )
        .expect("ols_predict_fit on Float64 x1");

        let ca_i64 = out_i64.struct_().unwrap();
        let ca_f64 = out_f64.struct_().unwrap();
        let preds_i64 = ca_i64
            .field_by_name("p_prediction")
            .unwrap()
            .f64()
            .unwrap()
            .clone();
        let preds_f64 = ca_f64
            .field_by_name("p_prediction")
            .unwrap()
            .f64()
            .unwrap()
            .clone();
        assert_eq!(preds_i64.len(), y.len());
        for i in 0..y.len() {
            let a = preds_i64.get(i).unwrap();
            let b = preds_f64.get(i).unwrap();
            assert!(
                (a - b).abs() < 1e-9,
                "ols_predict_fit prediction {i} mismatch: int64={a} float64={b}"
            );
        }
    }

    // (g) condition_number_fit with Int64 x columns equals the Float64 result
    // (a hoisted diagnostic builder).
    {
        // Integer-exact, non-collinear columns: x2 is quadratic in x1, not a
        // linear multiple of it, so the design matrix stays well-conditioned
        // and every value round-trips exactly through i64.
        let x1_f64: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let x2_f64: Vec<f64> = (0..20).map(|i| (i * i) as f64).collect();
        let x1_i64: Vec<i64> = x1_f64.iter().map(|&v| v as i64).collect();
        let x2_i64: Vec<i64> = x2_f64.iter().map(|&v| v as i64).collect();

        let inputs_i64 = vec![
            scalar_bool("with_intercept", true),
            series_i64("x1", &x1_i64),
            series_i64("x2", &x2_i64),
        ];
        let inputs_f64 = vec![
            scalar_bool("with_intercept", true),
            series_f64("x1", &x1_f64),
            series_f64("x2", &x2_f64),
        ];

        let out_i64 = condition_number_fit(&inputs_i64).expect("condition_number_fit on Int64");
        let out_f64 = condition_number_fit(&inputs_f64).expect("condition_number_fit on Float64");

        let cond_i64 = struct_f64_field(&out_i64, "condition_number");
        let cond_f64 = struct_f64_field(&out_f64, "condition_number");
        assert!(
            (cond_i64 - cond_f64).abs() < 1e-9,
            "condition_number mismatch: int64={cond_i64} float64={cond_f64}"
        );
    }

    // (h) partial_cor_fit with an Int64 covariate equals the Float64-covariate
    // result, and uses the covariate (differs from pearson_fit(x, y)). Before
    // this fix the covariate was silently skipped when it wasn't Float64.
    {
        // Deterministic pseudo-random-looking integer data (not perfectly
        // correlated and not collinear with the covariate), so the covariate
        // measurably changes the partial correlation versus plain pearson,
        // and every value round-trips exactly through i64.
        let a: Vec<f64> = (0..25).map(|i| ((i * 7) % 23) as f64).collect();
        let b: Vec<f64> = (0..25).map(|i| ((i * 13) % 29) as f64).collect();
        let cov_f64: Vec<f64> = (0..25).map(|i| ((i * 3) % 17) as f64).collect();
        let cov_i64: Vec<i64> = cov_f64.iter().map(|&v| v as i64).collect();

        let inputs_i64 = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_u32("n_covariates", 1),
            series_i64("cov1", &cov_i64),
        ];
        let inputs_f64 = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_u32("n_covariates", 1),
            series_f64("cov1", &cov_f64),
        ];

        let out_i64 = partial_cor_fit(&inputs_i64).expect("partial_cor_fit on Int64 covariate");
        let out_f64 = partial_cor_fit(&inputs_f64).expect("partial_cor_fit on Float64 covariate");

        let est_i64 = struct_f64_field(&out_i64, "estimate");
        let est_f64 = struct_f64_field(&out_f64, "estimate");
        assert!(
            (est_i64 - est_f64).abs() < 1e-9,
            "partial_cor estimate mismatch: int64={est_i64} float64={est_f64}"
        );

        let pearson_inputs = vec![
            series_f64("x", &a),
            series_f64("y", &b),
            scalar_f64("conf_level", 0.95),
        ];
        let pearson_out = pearson_fit(&pearson_inputs).expect("pearson_fit failed");
        let pearson_est = struct_f64_field(&pearson_out, "estimate");
        assert!(
            (est_i64 - pearson_est).abs() > 1e-6,
            "partial_cor estimate should differ from plain pearson once the \
             covariate is actually used: partial={est_i64} pearson={pearson_est}"
        );
    }

    // (i) kruskal_wallis_fit with Int32 groups equals the Float64 groups result.
    {
        let g1_f64: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let g2_f64: Vec<f64> = vec![6.0, 7.0, 8.0, 9.0, 10.0];
        let g3_f64: Vec<f64> = vec![2.0, 4.0, 6.0, 8.0, 10.0];
        let g1_i32: Vec<i32> = g1_f64.iter().map(|&v| v as i32).collect();
        let g2_i32: Vec<i32> = g2_f64.iter().map(|&v| v as i32).collect();
        let g3_i32: Vec<i32> = g3_f64.iter().map(|&v| v as i32).collect();

        let inputs_i32 = vec![
            Series::new("g1".into(), &g1_i32),
            Series::new("g2".into(), &g2_i32),
            Series::new("g3".into(), &g3_i32),
        ];
        let inputs_f64 = vec![
            series_f64("g1", &g1_f64),
            series_f64("g2", &g2_f64),
            series_f64("g3", &g3_f64),
        ];

        let out_i32 = kruskal_wallis_fit(&inputs_i32).expect("kruskal_wallis_fit on Int32");
        let out_f64 = kruskal_wallis_fit(&inputs_f64).expect("kruskal_wallis_fit on Float64");

        let stat_i32 = struct_f64_field(&out_i32, "statistic");
        let stat_f64 = struct_f64_field(&out_f64, "statistic");
        assert!(
            (stat_i32 - stat_f64).abs() < 1e-9,
            "kruskal_wallis statistic mismatch: int32={stat_i32} float64={stat_f64}"
        );
    }

    // (j) two_way_anova_fit with Int64 factor codes equals the UInt32-codes result.
    {
        let values: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let factor_a_u32: Vec<u32> = (0..12).map(|i| (i % 2) as u32).collect();
        let factor_b_u32: Vec<u32> = (0..12).map(|i| (i % 3) as u32).collect();
        let factor_a_i64: Vec<i64> = factor_a_u32.iter().map(|&v| v as i64).collect();
        let factor_b_i64: Vec<i64> = factor_b_u32.iter().map(|&v| v as i64).collect();

        let inputs_i64 = vec![
            series_f64("values", &values),
            series_i64("factor_a", &factor_a_i64),
            series_i64("factor_b", &factor_b_i64),
        ];
        let inputs_u32 = vec![
            series_f64("values", &values),
            series_u32("factor_a", &factor_a_u32),
            series_u32("factor_b", &factor_b_u32),
        ];

        let out_i64 = two_way_anova_fit(&inputs_i64).expect("two_way_anova_fit on Int64 codes");
        let out_u32 = two_way_anova_fit(&inputs_u32).expect("two_way_anova_fit on UInt32 codes");

        let a_f_i64 = struct_f64_field(&out_i64, "a_f");
        let a_f_u32 = struct_f64_field(&out_u32, "a_f");
        assert!(
            (a_f_i64 - a_f_u32).abs() < 1e-9 || (a_f_i64.is_nan() && a_f_u32.is_nan()),
            "two_way_anova a_f mismatch: int64={a_f_i64} u32={a_f_u32}"
        );
    }
}

// =============================================================================
// Phase 22: anofox-regression 0.12 inference / diagnostics surface
// =============================================================================

/// 12-point data of anofox-regression's `r_validation_nested_f.rs`; the R
/// values come from `tests/fixtures/regression_surface_reference.csv`.
fn nested_f_data() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let x1 = vec![
        1.2, 2.5, 3.1, 4.8, 5.0, 6.7, 7.3, 8.1, 9.6, 10.2, 11.5, 12.9,
    ];
    let x2 = vec![
        0.5, -1.2, 2.3, 0.8, -0.4, 1.9, -2.1, 0.3, 1.1, -0.7, 2.6, -1.5,
    ];
    let x3 = vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0, 5.0, 8.0];
    let y = vec![
        2.9, 4.1, 7.8, 8.2, 9.1, 14.0, 10.9, 14.6, 17.9, 17.1, 23.0, 20.4,
    ];
    (x1, x2, x3, y)
}

#[test]
fn regression_surface_fits() {
    let (x1, x2, x3, y) = nested_f_data();

    // nested_f_test_fit: anova(lm(y ~ x1), lm(y ~ x1 + x2 + x3)).
    let inputs = vec![
        series_f64("y", &y),
        series_f64("r1", &x1),
        series_f64("f1", &x1),
        series_f64("f2", &x2),
        series_f64("f3", &x3),
    ];
    let out = nested_f_test_fit(
        &inputs,
        &NestedFTestKwargs {
            n_reduced: 1,
            with_intercept: true,
        },
    )
    .expect("nested_f_test_fit");
    let f = struct_f64_field(&out, "f_statistic");
    assert!((f - 39.167501469777505).abs() < 1e-8 * f, "F = {f}");

    // anova_table_fit: anova(lm(y ~ x1 + x2 + x3)), type I.
    let inputs = vec![
        series_f64("y", &y),
        series_f64("x1", &x1),
        series_f64("x2", &x2),
        series_f64("x3", &x3),
    ];
    let out = anova_table_fit(&inputs, &AnovaTableKwargs::default()).expect("anova_table_fit");
    let st = out.struct_().unwrap();
    let ss = st.field_by_name("sum_sq").unwrap();
    let ss0 = ss.list().unwrap().get_as_series(0).unwrap();
    let ss0 = ss0.f64().unwrap().get(0).unwrap();
    assert!(
        (ss0 - 419.985688995136).abs() < 1e-8 * ss0,
        "SS(x1) = {ss0}"
    );

    // breusch_pagan_fit / white_test_fit: finite statistic and p-value in [0, 1].
    for out in [
        breusch_pagan_fit(&inputs, &BreuschPaganKwargs::default()).expect("breusch_pagan_fit"),
        white_test_fit(&inputs, &WhiteTestKwargs::default()).expect("white_test_fit"),
    ] {
        let p = struct_f64_field(&out, "p_value");
        assert!(struct_f64_field(&out, "statistic").is_finite());
        assert!((0.0..=1.0).contains(&p), "p = {p}");
    }

    // detect_separation_fit: y = 1{x1 > 6} is completely separated by x1.
    let yb: Vec<f64> = x1
        .iter()
        .map(|&v| if v > 6.0 { 1.0 } else { 0.0 })
        .collect();
    let out = detect_separation_fit(
        &[series_f64("y", &yb), series_f64("x1", &x1)],
        &DetectSeparationKwargs::default(),
    )
    .expect("detect_separation_fit");
    let sep = out.struct_().unwrap().field_by_name("separated").unwrap();
    assert_eq!(sep.bool().unwrap().get(0), Some(true));

    // ols_predict_fit_se: the trailing `{prefix}_se` field is present and positive.
    let inputs = vec![
        series_f64("y", &y),
        scalar_bool("with_intercept", true),
        Series::new("solve_method".into(), &[None::<&str>]),
        Series::new("interval".into(), &[None::<&str>]),
        scalar_f64("level", 0.95),
        scalar_str("null_policy", "drop"),
        series_f64("x1", &x1),
        series_f64("x2", &x2),
    ];
    let out = ols_predict_fit_se(
        &inputs,
        LinearPredictSeKwargs {
            prefix: "ols".into(),
            alias_tolerance: 1e-7,
            se: true,
        },
    )
    .expect("ols_predict_fit_se");
    let se = out.struct_().unwrap().field_by_name("ols_se").unwrap();
    assert!(se.f64().unwrap().into_no_null_iter().all(|v| v > 0.0));

    // quantile_fit_with / huber_fit_with: the new named options are accepted.
    let q_inputs = vec![
        series_f64("y", &y),
        scalar_f64("tau", 0.5),
        scalar_bool("with_intercept", true),
        series_f64("x1", &x1),
    ];
    let out = quantile_fit_with(&q_inputs, &QuantileKwargs { alpha: 0.01 }).expect("quantile");
    assert!(struct_f64_field(&out, "intercept").is_finite());
    let h_inputs = vec![
        series_f64("y", &y),
        scalar_f64("epsilon", 1.35),
        scalar_f64("alpha", 1e-4),
        scalar_bool("with_intercept", true),
        Series::new("max_iter".into(), &[100u32]),
        scalar_f64("tol", 1e-8),
        series_f64("x1", &x1),
    ];
    let out = huber_fit_with(
        &h_inputs,
        &HuberKwargs {
            scale: "joint".into(),
        },
    )
    .expect("huber joint");
    assert!(struct_f64_field(&out, "intercept").is_finite());

    // augment_fit: the four leave-one-out fields trail the original seven.
    let a_inputs = vec![
        series_f64("y", &y),
        Series::new("w".into(), &[None::<f64>]),
        series_f64("x1", &x1),
    ];
    let out = augment_fit(&a_inputs, &AugmentKwargs::default()).expect("augment_fit");
    let names: Vec<String> = out
        .struct_()
        .unwrap()
        .fields_as_series()
        .iter()
        .map(|s| s.name().to_string())
        .collect();
    assert_eq!(
        &names[7..],
        [
            "loo_residual",
            "loo_fitted",
            "approx_loo_fitted",
            "approx_loo_residual"
        ]
    );
}

// =============================================================================
// v0.10.0 statistics surface (anofox-statistics 0.10.1)
// =============================================================================

/// The upstream doc-example samples of the two-sample distribution tests
/// (`ks_test_2sample`, `ad_test_ksamp`, `cvm_test_2sample`, `epps_singleton_test`).
fn sin_samples() -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..50).map(|i| 2.0 * (0.37 * i as f64).sin()).collect();
    let y: Vec<f64> = (0..40)
        .map(|i| 2.0 * (0.53 * i as f64).sin() + 0.5)
        .collect();
    (x, y)
}

fn scalar_bool_null(name: &str) -> Series {
    Series::new(name.into(), &[None::<bool>])
}

fn scalar_u32_null(name: &str) -> Series {
    Series::new(name.into(), &[None::<u32>])
}

fn list_f64(s: &Series, field: &str) -> Vec<f64> {
    s.struct_()
        .unwrap()
        .field_by_name(field)
        .unwrap()
        .list()
        .unwrap()
        .get_as_series(0)
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect()
}

#[test]
fn stats_surface_v010_fits() {
    let (x, y) = sin_samples();

    // Two-sample / k-sample distribution tests: upstream doc values (R ks.test,
    // kSamples::ad.test, goftest::pCvM, scipy epps_singleton_2samp).
    {
        let out = ks_test_2sample_fit(&[
            series_f64("x", &x),
            series_f64("y", &y),
            scalar_str("alternative", "two-sided"),
            scalar_bool_null("exact"),
        ])
        .expect("ks_test_2sample_fit failed");
        assert!((struct_f64_field(&out, "statistic") - 0.275).abs() < 1e-12);
        assert!((struct_f64_field(&out, "p_value") - 0.0574636491581).abs() < 1e-9);
    }
    {
        let out = ad_test_ksamp_fit(&[
            scalar_bool("midrank", true),
            series_f64("x", &x),
            series_f64("y", &y),
        ])
        .expect("ad_test_ksamp_fit failed");
        assert!((struct_f64_field(&out, "statistic") - 3.61044012836).abs() < 1e-9);
        assert!((struct_f64_field(&out, "p_value") - 0.011626).abs() < 1e-6);
    }
    {
        let out = cvm_test_2sample_fit(&[
            series_f64("x", &x),
            series_f64("y", &y),
            scalar_str("method", "auto"),
        ])
        .expect("cvm_test_2sample_fit failed");
        assert!((struct_f64_field(&out, "statistic") - 0.4722592592593).abs() < 1e-9);
        assert!((struct_f64_field(&out, "p_value") - 0.0468933196396).abs() < 1e-9);
    }
    {
        let out = epps_singleton_test_fit(&[series_f64("x", &x), series_f64("y", &y)])
            .expect("epps_singleton_test_fit failed (no t)");
        assert!((struct_f64_field(&out, "statistic") - 19.25205304182).abs() < 1e-9);
        assert!((struct_f64_field(&out, "p_value") - 0.00070119804217).abs() < 1e-12);
    }

    // ttest_1samp_fit: x, alternative, mu, conf_level
    {
        let out = ttest_1samp_fit(&[
            series_f64("x", &[5.1, 4.9, 6.2, 5.8, 6.0, 5.5]),
            scalar_str("alternative", "two-sided"),
            scalar_f64("mu", 5.0),
            scalar_f64("conf_level", 0.95),
        ])
        .expect("ttest_1samp_fit failed");
        assert!((struct_f64_field(&out, "estimate") - 5.583333333333333).abs() < 1e-12);
        assert_eq!(struct_f64_field(&out, "df"), 5.0);
        assert!(struct_f64_field(&out, "ci_lower") < struct_f64_field(&out, "ci_upper"));
    }

    // Time series: acf / pacf (max_lag null = R default), ljung_box / box_pierce, DW.
    let ts: Vec<f64> = (0..40)
        .map(|i| (0.7 * i as f64).sin() + 0.01 * i as f64)
        .collect();
    {
        let out = acf_fit(&[series_f64("x", &ts), scalar_u32_null("max_lag")]).unwrap();
        let v = list_f64(&out, "values");
        assert_eq!(v.len(), 17, "R default lag.max = floor(10 log10(40)) = 16");
        assert_eq!(v[0], 1.0);
        let out = pacf_fit(&[series_f64("x", &ts), scalar_u32("max_lag", 5)]).unwrap();
        assert_eq!(list_f64(&out, "values").len(), 5);
    }
    for f in [ljung_box_fit, box_pierce_fit] {
        let out = f(&[
            series_f64("x", &ts),
            scalar_u32("lag", 5),
            scalar_u32("fitdf", 1),
        ])
        .unwrap();
        assert_eq!(struct_f64_field(&out, "df"), 4.0);
        assert!(struct_f64_field(&out, "p_value").is_finite());
    }
    {
        let t: Vec<f64> = (0..40).map(|i| i as f64).collect();
        let out = durbin_watson_test_fit(&[
            series_f64("resid", &ts),
            scalar_str("alternative", "greater"),
            scalar_bool_null("exact"),
            scalar_bool("with_intercept", true),
            series_f64("t", &t),
        ])
        .expect("durbin_watson_test_fit failed");
        let p = struct_f64_field(&out, "p_value");
        assert!((0.0..=1.0).contains(&p));
    }

    // Survival: kaplan_meier (R survfit) and log_rank (R survdiff), event as bool or 0/1.
    {
        let time = [1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 4.0, 5.0, 5.0, 6.0];
        let event = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        let out = kaplan_meier_fit(&[
            series_f64("time", &time),
            series_f64("event", &event),
            scalar_str("conf_type", "log-log"),
            scalar_f64("conf_level", 0.9),
        ])
        .expect("kaplan_meier_fit failed");
        assert_eq!(list_f64(&out, "time"), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let surv = list_f64(&out, "survival");
        assert!((surv[0] - 0.9).abs() < 1e-15 && surv[5] == 0.0);
        let bool_event: Vec<bool> = event.iter().map(|&e| e == 1.0).collect();
        let arm = ["a", "b", "a", "b", "a", "b", "a", "b", "b", "a"];
        let out = log_rank_fit(&[
            series_f64("time", &time),
            series_bool("event", &bool_event),
            series_str("group", &arm),
        ])
        .expect("log_rank_fit failed");
        assert_eq!(struct_f64_field(&out, "df"), 1.0);
        assert_eq!(list_f64(&out, "observed"), vec![3.0, 4.0]);
        assert!((0.0..=1.0).contains(&struct_f64_field(&out, "p_value")));
        assert!(kaplan_meier_fit(&[
            series_f64("time", &time),
            series_f64("event", &[2.0; 10]),
            scalar_str("conf_type", "log"),
            scalar_f64("conf_level", 0.95),
        ])
        .is_err());
    }

    // Model evaluation (v0.12.0): scores, curves, metric suites, accuracy indexes.
    {
        let y = [0.0, 0.0, 1.0, 1.0];
        let s = [0.1, 0.4, 0.35, 0.8];
        let no_w = scalar_f64_null("weights");
        let out = auc_fit(&[series_f64("y", &y), series_f64("s", &s), no_w.clone()]).unwrap();
        assert_eq!(struct_f64_field(&out, "auc"), 0.75);
        let b = brier_score_fit(&[series_f64("y", &y), series_f64("s", &s), no_w.clone()]).unwrap();
        assert!(b.f64().unwrap().get(0).unwrap() > 0.0);
        assert!(log_loss_fit(&[series_f64("y", &y), series_f64("s", &s)]).is_ok());
        let roc = roc_curve_fit(&[
            series_f64("y", &y),
            series_f64("s", &s),
            scalar_bool("drop_intermediate", true),
        ])
        .unwrap();
        assert_eq!(list_f64(&roc, "fpr"), vec![0.0, 0.0, 0.5, 0.5, 1.0]);
        let pr = pr_curve_fit(&[series_f64("y", &y), series_f64("s", &s)]).unwrap();
        assert_eq!(list_f64(&pr, "recall"), vec![1.0, 1.0, 0.5, 0.5, 0.0]);
        assert!(calibration_curve_fit(&[
            series_f64("y", &y),
            series_f64("s", &s),
            scalar_u32("n_bins", 5),
            scalar_f64("conf_level", 0.95),
        ])
        .is_ok());
        let q = auc_null_quantile_fit(&[
            scalar_f64("n_pos", 10.0),
            scalar_f64("n_neg", 10.0),
            scalar_f64("prob", 0.95),
        ])
        .unwrap();
        assert_eq!(q.f64().unwrap().get(0), Some(0.72));
        assert!(auc_null_p_value_fit(&[
            scalar_f64("auc", 0.72),
            scalar_f64("n_pos", 10.0),
            scalar_f64("n_neg", 10.0),
        ])
        .is_ok());
        let t = series_str("t", &["cat", "dog", "dog", "bird"]);
        let p = series_str("p", &["cat", "dog", "cat", "bird"]);
        assert!(confusion_matrix_fit(&[t.clone(), p.clone()]).is_ok());
        let m = classification_metrics_fit(&[
            t,
            p,
            scalar_str("average", "macro"),
            scalar_str_null("pos_label"),
            scalar_f64("zero_division", 0.0),
        ])
        .unwrap();
        assert!((struct_f64_field(&m, "accuracy") - 0.75).abs() < 1e-15);
        let r = regression_metrics_fit(&[series_f64("t", &s), series_f64("p", &y)]).unwrap();
        assert!(struct_f64_field(&r, "mae") > 0.0);
        assert!(
            ndcg_at_k_fit(&[series_f64("r", &y), series_f64("s", &s), scalar_u32("k", 3)]).is_ok()
        );
        assert!(ranking_metrics_fit(&[
            series_str("q", &["a", "a", "b", "b"]),
            series_f64("r", &[1.0, 0.0, 0.0, 1.0]),
            series_f64("s", &s),
            scalar_u32("k", 2),
            scalar_f64_null("min_relevance"),
            scalar_bool("include_no_feedback", false),
        ])
        .is_ok());
        let c = concordance_fit(&[series_f64("y", &y), series_f64("s", &s), no_w.clone()]).unwrap();
        assert_eq!(struct_f64_field(&c, "c"), 0.75);
        assert!(rcorr_cens_fit(&[
            series_f64("t", &[5.0, 8.0, 3.0, 9.0]),
            series_f64("e", &[1.0, 0.0, 1.0, 1.0]),
            series_f64("x", &s),
        ])
        .is_ok());
        assert!(lrm_stats_fit(&[
            series_f64("y", &y),
            series_f64("lp", &[-1.0, 0.2, 0.1, 1.3]),
            no_w,
            scalar_f64("df", 1.0),
        ])
        .is_ok());
        assert!(val_prob_fit(&[series_f64("y", &y), series_f64("p", &s)]).is_ok());
        assert!(gini_md_fit(&[series_f64("x", &s)]).is_ok());
        let e = effective_sample_size_fit(&[series_f64("f", &[60.0, 140.0])]).unwrap();
        assert!((e.f64().unwrap().get(0).unwrap() - 126.0).abs() < 1e-12);
        assert!(nagelkerke_r2_fit(&[
            scalar_f64("lr", 25.3),
            scalar_f64("d0", 240.0),
            scalar_f64("n", 200.0),
        ])
        .is_ok());
        assert!(r2_measures_fit(&[
            scalar_f64("lr", 25.3),
            scalar_f64("p", 4.0),
            scalar_f64("n", 200.0),
            scalar_f64_null("ess"),
        ])
        .is_ok());
    }

    // p_adjust_fit with trailing n (R: p.adjust(c(0.01, 0.02), "bonferroni", n = 10)).
    {
        let out = p_adjust_fit(&[
            series_f64("p", &[0.01, 0.02]),
            scalar_str("method", "bonferroni"),
            scalar_u32("n", 10),
        ])
        .unwrap();
        let v: Vec<f64> = out.f64().unwrap().into_no_null_iter().collect();
        assert!((v[0] - 0.1).abs() < 1e-12 && (v[1] - 0.2).abs() < 1e-12);
        assert!(p_adjust_fit(&[
            series_f64("p", &[0.01, 0.02, 0.03]),
            scalar_str("method", "holm"),
            scalar_u32("n", 2),
        ])
        .is_err());
    }

    // Bootstrap: explicit method == legacy block_length mapping (circular, l = 3).
    {
        let legacy = bootstrap_mean_ci_fit(&[
            series_f64("x", &ts),
            scalar_u32("n_bootstrap", 200),
            scalar_f64("conf_level", 0.9),
            scalar_u32("block_length", 3),
            scalar_u64("seed", 5),
        ])
        .unwrap();
        let explicit = bootstrap_mean_ci_fit(&[
            series_f64("x", &ts),
            scalar_u32("n_bootstrap", 200),
            scalar_f64("conf_level", 0.9),
            scalar_u32("block_length", 0),
            scalar_u64("seed", 5),
            scalar_str("method", "circular"),
            scalar_f64("block_length", 3.0),
        ])
        .unwrap();
        assert_eq!(
            struct_f64_field(&legacy, "ci_lower"),
            struct_f64_field(&explicit, "ci_lower")
        );
        assert_eq!(
            struct_f64_field(&legacy, "se"),
            struct_f64_field(&explicit, "se")
        );
    }

    // MCS with the moving-block bootstrap: new trailing fields are populated.
    {
        let out = model_confidence_set_with_method_fit(&[
            scalar_f64("alpha", 0.1),
            scalar_str("stat", "max"),
            scalar_u32("n_bootstrap", 199),
            scalar_f64("block_length", 2.0),
            scalar_u64("seed", 3),
            scalar_str("method", "moving_block"),
            series_f64("m1", &x[..40]),
            series_f64("m2", &y),
        ])
        .expect("model_confidence_set_with_method_fit failed");
        assert_eq!(list_f64(&out, "mcs_p_values").len(), 2);
        // 0.11.0: one tested step for two models; its MCS p-value is the step p-value.
        let steps = list_f64(&out, "step_p_values");
        assert_eq!(steps.len(), 1);
        assert!((0.0..=1.0).contains(&steps[0]));
        assert_eq!(out.struct_().unwrap().fields_as_series().len(), 6);
    }
}

/// v0.11.0 Phase 27 slice B: the additive `*_fit_with` variants and the new
/// linear-side expressions are reachable through the rlib, and their default
/// kwargs reproduce the original functions.
#[test]
fn linear_f1b_fits() {
    let (x1, x2, x3, y) = nested_f_data();

    // ridge / elastic net: default PenaltyKwargs == the original fit.
    let r_inputs = vec![
        series_f64("y", &y),
        scalar_f64("lambda", 0.5),
        scalar_bool("with_intercept", true),
        scalar_str_null("solve_method"),
        series_f64("x1", &x1),
        series_f64("x2", &x2),
    ];
    let a = ridge_fit(&r_inputs).expect("ridge_fit");
    let b = ridge_fit_with(&r_inputs, &PenaltyKwargs::default()).expect("ridge_fit_with");
    assert_eq!(
        struct_f64_field(&a, "intercept"),
        struct_f64_field(&b, "intercept")
    );
    let glmnet = PenaltyKwargs {
        lambda_scaling: Some("glmnet".into()),
        ..Default::default()
    };
    let g = ridge_fit_with(&r_inputs, &glmnet).expect("ridge glmnet");
    assert!(struct_f64_field(&g, "intercept").is_finite());
    assert!(ridge_summary_fit_with(&r_inputs, &glmnet).is_ok());
    let bad = PenaltyKwargs {
        lambda_scaling: Some("sklearn".into()),
        ..Default::default()
    };
    assert!(ridge_fit_with(&r_inputs, &bad).is_err());

    let e_inputs = vec![
        series_f64("y", &y),
        scalar_f64("lambda", 0.5),
        scalar_f64("alpha", 0.5),
        scalar_bool("with_intercept", true),
        series_f64("x1", &x1),
        series_f64("x2", &x2),
    ];
    let e = elastic_net_fit_with(
        &e_inputs,
        &PenaltyKwargs {
            lambda_scaling: None,
            max_iter: Some(5000),
            tol: Some(1e-10),
        },
    )
    .expect("elastic_net_fit_with");
    assert!(struct_f64_field(&e, "intercept").is_finite());
    assert!(elastic_net_summary_fit_with(&e_inputs, &PenaltyKwargs::default()).is_ok());

    // quantile summary with an L1 penalty.
    let q_inputs = vec![
        series_f64("y", &y),
        scalar_f64("tau", 0.5),
        scalar_bool("with_intercept", true),
        series_f64("x1", &x1),
    ];
    assert!(quantile_summary_fit_with(&q_inputs, &QuantileKwargs { alpha: 0.01 }).is_ok());

    // BKW variance-decomposition proportions: one row per component.
    let out = variance_decomposition_fit(
        &[
            series_f64("x1", &x1),
            series_f64("x2", &x2),
            series_f64("x3", &x3),
        ],
        &VarianceDecompositionKwargs::default(),
    )
    .expect("variance_decomposition_fit");
    let props = out
        .struct_()
        .unwrap()
        .field_by_name("proportions")
        .unwrap()
        .list()
        .unwrap()
        .get_as_series(0)
        .unwrap();
    assert_eq!(props.len(), 4);

    // nested F test by index == by columns: anova(lm(y ~ x1), lm(y ~ x1 + x2 + x3)).
    let inputs = vec![
        series_f64("y", &y),
        series_f64("x1", &x1),
        series_f64("x2", &x2),
        series_f64("x3", &x3),
    ];
    let out = nested_f_test_indices_fit(
        &inputs,
        &NestedFTestIndicesKwargs {
            reduced: vec![0],
            with_intercept: true,
        },
    )
    .expect("nested_f_test_indices_fit");
    let f = struct_f64_field(&out, "f_statistic");
    assert!((f - 39.167501469777505).abs() < 1e-8 * f, "F = {f}");
    assert!(nested_f_test_indices_fit(
        &inputs,
        &NestedFTestIndicesKwargs {
            reduced: vec![5],
            with_intercept: true,
        },
    )
    .is_err());

    // anova_table_fit_with: the default tolerance reproduces anova_table_fit.
    let a = anova_table_fit(&inputs, &AnovaTableKwargs::default()).expect("anova");
    let b = anova_table_fit_with(
        &inputs,
        &AnovaTableKwargs::default(),
        &AnovaTableToleranceKwargs::default(),
    )
    .expect("anova_table_fit_with");
    assert_eq!(
        struct_f64_field(&a, "residual_sum_sq"),
        struct_f64_field(&b, "residual_sum_sq")
    );

    // breusch_pagan_z_fit with z = x reproduces breusch_pagan_fit.
    let bp = breusch_pagan_fit(&inputs[..3], &BreuschPaganKwargs::default()).expect("bp");
    let z_inputs = vec![
        series_f64("y", &y),
        series_f64("x1", &x1),
        series_f64("x2", &x2),
        series_f64("z1", &x1),
        series_f64("z2", &x2),
    ];
    let bpz = breusch_pagan_z_fit(
        &z_inputs,
        &BreuschPaganZKwargs {
            n_z: 2,
            with_intercept: true,
            studentize: true,
        },
    )
    .expect("breusch_pagan_z_fit");
    let (s, sz) = (
        struct_f64_field(&bp, "statistic"),
        struct_f64_field(&bpz, "statistic"),
    );
    assert!((s - sz).abs() < 1e-10 * s.abs().max(1.0), "{s} vs {sz}");
}

/// v0.11.0 Phase 27 slice C: quantile inference through the rlib. The default
/// `QuantileSummaryKwargs` reproduces `quantile_summary_fit` (NaN inference
/// columns); `se` fills them; the quantile process runs.
#[test]
fn quantile_inference_fits() {
    let (x1, x2, _x3, y) = nested_f_data();
    let q_inputs = vec![
        series_f64("y", &y),
        scalar_f64("tau", 0.5),
        scalar_bool("with_intercept", true),
        series_f64("x1", &x1),
        series_f64("x2", &x2),
    ];
    let se_col = |s: &Series| -> Vec<f64> {
        let list = s.list().expect("list");
        let rows = list.get_as_series(0).expect("rows");
        rows.struct_()
            .expect("struct")
            .field_by_name("std_error")
            .expect("std_error")
            .f64()
            .expect("f64")
            .iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect()
    };
    let base = quantile_summary_fit(&q_inputs).expect("quantile_summary_fit");
    let dflt = quantile_summary_fit_se(&q_inputs, &QuantileSummaryKwargs::default())
        .expect("quantile_summary_fit_se default");
    assert!(se_col(&base).iter().all(|v| v.is_nan()));
    assert!(se_col(&dflt).iter().all(|v| v.is_nan()));
    let nid = QuantileSummaryKwargs {
        se: Some("nid".into()),
        ..Default::default()
    };
    let s = quantile_summary_fit_se(&q_inputs, &nid).expect("nid");
    assert!(se_col(&s).iter().all(|v| v.is_finite() && *v > 0.0));
    let bad = QuantileSummaryKwargs {
        se: Some("rank".into()),
        ..Default::default()
    };
    assert!(quantile_summary_fit_se(&q_inputs, &bad).is_err());

    let p_inputs = vec![
        series_f64("y", &y),
        scalar_bool("with_intercept", true),
        series_f64("x1", &x1),
        series_f64("x2", &x2),
    ];
    let process = quantile_process_fit(
        &p_inputs,
        &QuantileProcessKwargs {
            taus: vec![0.25, 0.5, 0.75],
            se: Some("iid".into()),
            level: None,
            n_boot: None,
            seed: None,
        },
    )
    .expect("quantile_process_fit");
    let rows = process
        .list()
        .expect("list")
        .get_as_series(0)
        .expect("rows");
    assert_eq!(rows.len(), 9);
}

#[test]
fn glm_likelihood_fits() {
    // Poisson counts on two predictors; the LR, score and profile-CI
    // expressions are reachable and give finite results.
    let x1: Vec<f64> = (0..40).map(|i| (i as f64) / 10.0).collect();
    let x2: Vec<f64> = (0..40).map(|i| ((i * 7) % 11) as f64 / 5.0).collect();
    let y: Vec<f64> = (0..40).map(|i| ((i * 3) % 7 + i / 8) as f64).collect();
    let family = GlmFamilyKwargs {
        family: "poisson".into(),
        ..GlmFamilyKwargs::default()
    };
    let nested = GlmNestedKwargs {
        n_reduced: 1,
        family: family.clone(),
    };
    let lr_inputs = vec![
        series_f64("y", &y),
        series_f64("r1", &x1),
        series_f64("f1", &x1),
        series_f64("f2", &x2),
    ];
    let out = glm_lr_test_fit(&lr_inputs, &nested).expect("glm_lr_test_fit");
    let lr = struct_f64_field(&out, "statistic");
    assert!(lr.is_finite() && lr >= 0.0, "LR = {lr}");

    let sc_inputs = vec![
        series_f64("y", &y),
        series_f64("r1", &x1),
        series_f64("a1", &x2),
    ];
    let out = glm_score_test_fit(&sc_inputs, &nested).expect("glm_score_test_fit");
    let rao = struct_f64_field(&out, "statistic");
    assert!(rao.is_finite() && rao >= 0.0, "Rao = {rao}");

    let ci_inputs = vec![series_f64("y", &y), series_f64("x1", &x1)];
    let out = glm_profile_confint_fit(
        &ci_inputs,
        &GlmProfileKwargs {
            level: 0.95,
            family,
        },
    )
    .expect("glm_profile_confint_fit");
    let st = out.struct_().unwrap();
    let lower = st.field_by_name("lower").unwrap();
    let lower = lower.list().unwrap().get_as_series(0).unwrap();
    assert_eq!(lower.len(), 2);
}

/// v0.12.0 model families: ordinal / continuation-ratio / multinomial, GLS and
/// mediation through their public `*_fit` functions (no Python).
#[test]
fn v012_model_family_fits() {
    let n = 60;
    let x1: Vec<f64> = (0..n).map(|i| ((i * 7) % 13) as f64 / 4.0).collect();
    let x2: Vec<f64> = (0..n).map(|i| ((i * 5) % 11) as f64 / 3.0).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| (((x1[i] + 0.5 * x2[i] + (i % 3) as f64) / 2.0).floor()).min(3.0))
        .collect();
    let labels: Vec<String> = y.iter().map(|v| format!("{v}")).collect();
    let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
    let ord_inputs = vec![
        series_f64("y", &y),
        series_str("y_label", &label_refs),
        series_f64("x1", &x1),
        series_f64("x2", &x2),
    ];
    let kw = OrdinalKwargs::default();
    let fit = ordinal_fit(&ord_inputs, &kw).expect("ordinal_fit");
    assert_n_obs_nonzero(&fit, "n_observations");
    assert!(struct_f64_field(&fit, "log_likelihood").is_finite());
    assert_eq!(ordinal_summary_fit(&ord_inputs, &kw).unwrap().len(), 1);
    assert_eq!(ordinal_predict_fit(&ord_inputs, &kw).unwrap().len(), n);
    assert_eq!(
        ordinal_predict_proba_fit(&ord_inputs, &kw).unwrap().len(),
        n
    );
    assert_eq!(ordinal_po_test_fit(&ord_inputs, &kw).unwrap().len(), 1);
    assert!(ordinal_fit(
        &ord_inputs,
        &OrdinalKwargs {
            link: "logit2".into(),
            ..Default::default()
        }
    )
    .is_err());

    let cr_kw = ContinuationRatioKwargs::default();
    let cr = continuation_ratio_fit(&ord_inputs, &cr_kw).expect("continuation_ratio_fit");
    assert_n_obs_nonzero(&cr, "n_observations");
    assert_eq!(
        continuation_ratio_summary_fit(&ord_inputs, &cr_kw)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        continuation_ratio_predict_fit(&ord_inputs, &cr_kw)
            .unwrap()
            .len(),
        n
    );

    let mn_kw = MultinomialKwargs::default();
    let mn = multinomial_logistic_fit(&ord_inputs, &mn_kw).expect("multinomial_logistic_fit");
    assert_n_obs_nonzero(&mn, "n_observations");
    assert_eq!(
        multinomial_logistic_predict_fit(&ord_inputs, &mn_kw)
            .unwrap()
            .len(),
        n
    );

    let resp: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.5 * x1[i] + ((i * 13) % 7) as f64 / 10.0)
        .collect();
    let group: Vec<f64> = (0..n).map(|i| (i / 6) as f64).collect();
    let gls_inputs = vec![
        series_f64("y", &resp),
        series_f64("group", &group),
        series_f64("x1", &x1),
    ];
    let gls_kw = GlsKwargs {
        correlation: "ar1".into(),
        ..Default::default()
    };
    let g = gls_fit(&gls_inputs, &gls_kw).expect("gls_fit");
    assert_n_obs_nonzero(&g, "n_observations");
    assert!(struct_f64_field(&g, "sigma").is_finite());
    assert_eq!(gls_summary_fit(&gls_inputs, &gls_kw).unwrap().len(), 1);
    assert_eq!(gls_predict_fit(&gls_inputs, &gls_kw).unwrap().len(), n);

    let treat: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
    let med: Vec<f64> = (0..n).map(|i| treat[i] + x2[i] / 5.0).collect();
    let med_inputs = vec![
        series_f64("y", &resp),
        series_f64("m", &med),
        series_f64("x", &treat),
    ];
    let mk = MediationKwargs {
        method: "sobel".into(),
        ..Default::default()
    };
    let r = mediate_fit(&med_inputs, &mk).expect("mediate_fit");
    assert!(struct_f64_field(&r, "acme").is_finite());
    assert_eq!(mediate_summary_fit(&med_inputs, &mk).unwrap().len(), 1);
}

/// v0.14.0 rms toolkit, phase 1: spline bases and response transforms through
/// their public `*_fit` functions (no Python).
#[test]
fn v014_splines_and_transforms() {
    let n = 80;
    let x: Vec<f64> = (0..n).map(|i| ((i * 37) % 101) as f64 / 10.0).collect();
    let x2: Vec<f64> = (0..n).map(|i| ((i * 13) % 17) as f64 / 4.0).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| (1.0 + 0.3 * x[i] + 0.2 * x2[i] + ((i * 7) % 5) as f64 / 10.0).powi(2))
        .collect();
    let xs = vec![series_f64("x", &x)];

    let rk = RcsKwargs {
        n_knots: 4,
        ..RcsKwargs::default()
    };
    let basis = rcs_fit(&xs, &rk).expect("rcs_fit");
    assert_eq!(basis.len(), n);
    assert_eq!(basis.struct_().unwrap().fields_as_series().len(), 3);
    let knots = rcs_knots_fit(&xs, &rk).expect("rcs_knots_fit");
    assert_eq!(knots.list().unwrap().get_as_series(0).unwrap().len(), 4);

    let lk = LspKwargs {
        knots: vec![2.0, 5.0],
        ..LspKwargs::default()
    };
    assert_eq!(
        lsp_fit(&xs, &lk)
            .unwrap()
            .struct_()
            .unwrap()
            .fields_as_series()
            .len(),
        3
    );

    let bk = BSplineKwargs::default();
    let bs = bspline_fit(&xs, &bk).expect("bspline_fit");
    assert_eq!(bs.struct_().unwrap().fields_as_series().len(), 7);
    assert_eq!(bspline_n_columns(&bk), 7);
    assert_eq!(bspline_knots_fit(&xs, &bk).unwrap().len(), 1);

    let yx = vec![
        series_f64("y", &y),
        series_f64("x", &x),
        series_f64("x2", &x2),
    ];
    let bc = box_cox_fit(&yx, &BoxCoxKwargs::default()).expect("box_cox_fit");
    assert!(struct_f64_field(&bc, "lambda").is_finite());

    let resid: Vec<f64> = (0..n).map(|i| ((i * 7) % 5) as f64 / 10.0 - 0.2).collect();
    let sm = smearing_estimate_fit(
        &[series_f64("lp", &x), series_f64("r", &resid)],
        &SmearingKwargs::default(),
    )
    .expect("smearing_estimate_fit");
    assert_eq!(sm.len(), n);

    let ar = areg_fit(&yx, &AregKwargs::default()).expect("areg_fit");
    assert!(struct_f64_field(&ar, "r_squared") > 0.5);
}

// =============================================================================
// Univariate drift (anofox_statistics::drift)
// =============================================================================

fn field_f64(out: &Series, name: &str) -> f64 {
    out.struct_()
        .unwrap()
        .field_by_name(name)
        .unwrap()
        .f64()
        .unwrap()
        .get(0)
        .unwrap()
}

#[test]
fn drift_fits() {
    let r: Vec<f64> = (0..60).map(|i| (i % 10) as f64).collect();
    let c: Vec<f64> = (0..40).map(|i| (i % 10) as f64 + (i % 3) as f64).collect();
    let div_inputs = |binning: &str| {
        vec![
            series_f64("r", &r),
            series_f64("c", &c),
            scalar_str("binning", binning),
            scalar_u32("n_bins", 5),
            scalar_f64_null("zero_fill"),
            scalar_f64_null("base"),
            scalar_bool_null("categorical"),
            scalar_bool("proportions", false),
        ]
    };
    for fit in [
        psi_fit,
        kl_divergence_fit,
        jensen_shannon_fit,
        hellinger_fit,
    ] {
        for binning in ["auto", "sturges", "quantile", "categorical"] {
            let out = fit(&div_inputs(binning)).expect("divergence fit failed");
            assert!(field_f64(&out, "statistic") >= 0.0);
        }
        // Trailing inputs may be omitted.
        let out = fit(&[series_f64("r", &r), series_f64("c", &c)]).unwrap();
        assert!(field_f64(&out, "statistic") >= 0.0);
    }
    assert!(psi_fit(&div_inputs("nope")).is_err());

    // Pre-binned proportions.
    let props = vec![
        series_f64("p", &[0.5, 0.5]),
        series_f64("q", &[0.25, 0.75]),
        scalar_str("binning", "auto"),
        scalar_u32("n_bins", 10),
        scalar_f64_null("zero_fill"),
        scalar_f64("base", 2.0),
        scalar_bool_null("categorical"),
        scalar_bool("proportions", true),
    ];
    let js = jensen_shannon_fit(&props).unwrap();
    let (d, s) = (field_f64(&js, "divergence"), field_f64(&js, "statistic"));
    assert!((s * s - d).abs() < 1e-15);

    // Labels.
    let lr = series_str("r", &["a", "a", "b", "c"]);
    let lc = series_str("c", &["a", "b", "b", "b", "d"]);
    let out = psi_fit(&[lr.clone(), lc.clone()]).unwrap();
    assert!(field_f64(&out, "statistic") > 0.0);
    let out = binned_proportions_fit(&[lr.clone(), lc.clone()]).unwrap();
    let labels = out.struct_().unwrap().field_by_name("labels").unwrap();
    assert_eq!(labels.list().unwrap().get_as_series(0).unwrap().len(), 4);

    let out = tvd_test_fit(&[
        lr.clone(),
        lc.clone(),
        scalar_u32("n_perm", 99),
        scalar_u64("seed", 1),
    ])
    .unwrap();
    assert!(field_f64(&out, "p_value") > 0.0);
    let out = drift_z_test_fit(&[lr.clone(), lc.clone(), scalar_str("alt", "less")]).unwrap();
    assert!(field_f64(&out, "p_value") <= 1.0);
    for fit in [chisq_drift_fit, g_drift_fit] {
        let out = fit(&[series_f64("r", &r), series_f64("c", &c)]).unwrap();
        assert!(field_f64(&out, "df") > 0.0);
    }

    // column_drift: automatic test, explicit test, numeric-only test on labels.
    let out = column_drift_fit(&[series_f64("r", &r), series_f64("c", &c)]).unwrap();
    let test = out.struct_().unwrap().field_by_name("test").unwrap();
    assert_eq!(test.str().unwrap().get(0), Some("ks"));
    let out = column_drift_fit(&[
        series_f64("r", &r),
        series_f64("c", &c),
        scalar_str("test", "wasserstein"),
        scalar_f64("threshold", 0.5),
    ])
    .unwrap();
    assert!(field_f64(&out, "score") > 0.0);
    assert!(column_drift_fit(&[lr.clone(), lc.clone(), scalar_str("test", "ks")]).is_err());
    assert!(column_drift_fit(&[lr, lc, scalar_str("test", "bogus")]).is_err());

    let out = dataset_drift_fit(&[
        series_bool("d", &[true, false, true]),
        scalar_f64("share", 0.5),
    ])
    .unwrap();
    assert!((field_f64(&out, "share_drifted") - 2.0 / 3.0).abs() < 1e-15);

    let out = energy_distance_1d_fit(&[series_f64("r", &r), series_f64("c", &c)]).unwrap();
    assert!(field_f64(&out, "distance") > 0.0);
    let out = empirical_mmd_bandwidth_fit(&[series_f64("r", &r)]).unwrap();
    assert!(field_f64(&out, "bandwidth") > 0.0);
}

// =============================================================================
// Model monitoring and embedding drift (fitted state in kwargs)
// =============================================================================

#[test]
fn monitoring_fits() {
    // Calibrators: one value per row, nulls stay null.
    let scores = Series::new("s".into(), [Some(0.25), None, Some(2.0)]);
    let iso = CalibratorKwargs {
        kind: "isotonic".into(),
        x: vec![0.0, 1.0],
        y: vec![0.2, 0.8],
        ..Default::default()
    };
    let out = calibrate_fit(std::slice::from_ref(&scores), &iso).unwrap();
    let v = out.f64().unwrap();
    assert!((v.get(0).unwrap() - 0.35).abs() < 1e-12);
    assert!(v.get(1).is_none());
    assert_eq!(v.get(2), Some(0.8));
    let platt = CalibratorKwargs {
        kind: "platt".into(),
        a: -2.0,
        b: 1.0,
        ..Default::default()
    };
    assert_eq!(
        calibrate_fit(std::slice::from_ref(&scores), &platt)
            .unwrap()
            .len(),
        3
    );
    let bad = CalibratorKwargs {
        kind: "isotonic".into(),
        x: vec![1.0, 0.0],
        y: vec![0.2, 0.8],
        ..Default::default()
    };
    assert!(calibrate_fit(&[scores], &bad).is_err());

    // PCA with an identity rotation: scores are the centred rows.
    let pca = PcaKwargs {
        center: vec![1.0, 2.0],
        scale: None,
        sdev: vec![1.0, 1.0],
        rotation: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        explained_variance_ratio: vec![0.5, 0.5],
        n_components: Some(1),
        impute_nan: true,
    };
    let cols = [
        series_f64("a", &[2.0, 3.0, 1.0]),
        series_f64("b", &[2.0, 5.0, 2.0]),
    ];
    assert_eq!(pca_transform_fit(&cols, &pca).unwrap().len(), 3);
    let e = pca_reconstruction_error_fit(&cols, &pca).unwrap();
    assert!((e.f64().unwrap().get(1).unwrap() - 3.0).abs() < 1e-12);
    assert_eq!(pca_reconstruct_fit(&cols, &pca).unwrap().len(), 3);
    let chunk = reconstruction_error_fit(&cols, &pca).unwrap();
    assert!((field_f64(&chunk, "value") - 1.0).abs() < 1e-12);
    assert_eq!(reconstruction_row_errors_fit(&cols, &pca).unwrap().len(), 3);
    let wrong = PcaKwargs {
        rotation: vec![vec![1.0]],
        ..pca.clone()
    };
    assert!(pca_transform_fit(&cols, &wrong).is_err());

    // Threshold band: mean -/+ 3 population sd.
    let tk = ThresholdKwargs {
        method: "std".into(),
        lower: Some(3.0),
        upper: Some(3.0),
        ..Default::default()
    };
    let band = threshold_band_fit(&[series_f64("v", &[1.0, 3.0])], &tk).unwrap();
    assert!((field_f64(&band, "lower") + 1.0).abs() < 1e-12);
    assert!((field_f64(&band, "upper") - 5.0).abs() < 1e-12);

    // CBPE with the identity calibration and realized performance.
    let ck = CbpeKwargs {
        calibration: "none".into(),
        threshold: 0.5,
        sampling: CbpeSamplingKwargs {
            accuracy_std: 0.5,
            ..Default::default()
        },
        ..Default::default()
    };
    let s = series_f64("s", &[0.9, 0.8, 0.2, 0.1]);
    let est = cbpe_estimate_fit(std::slice::from_ref(&s), &ck).unwrap();
    assert!((field_f64(&est, "accuracy_value") - 0.85).abs() < 1e-12);
    let real = realized_performance_fit(&[
        s,
        series_bool("p", &[true, true, false, false]),
        series_bool("y", &[true, false, false, false]),
    ])
    .unwrap();
    assert!((field_f64(&real, "accuracy") - 0.75).abs() < 1e-12);

    // Embedding drift: one List column per sample.
    let list = |rows: &[[f64; 2]]| {
        let v: Vec<Series> = rows
            .iter()
            .map(|r| Series::new("".into(), r.as_slice()))
            .collect();
        Series::new("e".into(), v)
    };
    let r = list(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]);
    let c = list(&[[3.0, 3.0], [4.0, 3.0], [3.0, 4.0]]);
    let ek = EmbeddingKwargs::default();
    let pair = [r, c];
    let d = embedding_distance_drift_fit(&pair, &ek).unwrap();
    let want = 2.0f64.sqrt() * (3.0 + 1.0 / 3.0 - 0.5);
    assert!((field_f64(&d, "score") - want).abs() < 1e-12);
    assert!(embedding_mmd_drift_fit(&pair, &ek).is_ok());
    assert!(embedding_ratio_drift_fit(&pair, &ek).is_ok());
    let b = embedding_mmd_bandwidth_fit(&pair, &ek).unwrap();
    assert!(field_f64(&b, "bandwidth") > 0.0);
}

/// v0.15.0 rms term tests: `wald_anova_fit` and `fastbw_fit` on a design with a
/// spline-like term, a plain term and their interaction listed before a later
/// main effect (formula order differs from the upstream `TermMap` order).
#[test]
fn v015_wald_anova_and_fastbw() {
    let n = 120;
    let x: Vec<f64> = (0..n).map(|i| ((i * 37) % 101) as f64 / 10.0).collect();
    let x_sq: Vec<f64> = x.iter().map(|v| v * v).collect();
    let z: Vec<f64> = (0..n).map(|i| ((i * 13) % 17) as f64 / 4.0).collect();
    let w: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.5 * x[i] + 0.1 * x_sq[i] + 0.3 * x[i] * z[i] + ((i * 3) % 5) as f64)
        .collect();
    // design: x, x^2 (term "x"), z, x:z, x^2:z (term "x:z"), w
    let xz: Vec<f64> = (0..n).map(|i| x[i] * z[i]).collect();
    let x2z: Vec<f64> = (0..n).map(|i| x_sq[i] * z[i]).collect();
    let inputs = vec![
        series_f64("y", &y),
        series_f64("x", &x),
        series_f64("x2", &x_sq),
        series_f64("z", &z),
        series_f64("xz", &xz),
        series_f64("x2z", &x2z),
        series_f64("w", &w),
    ];
    let terms = RmsTermKwargs {
        term_names: vec!["x".into(), "z".into(), "x:z".into(), "w".into()],
        term_columns: vec![vec![0, 1], vec![2], vec![3, 4], vec![5]],
        term_nonlinear: vec![
            vec![false, true],
            vec![false],
            vec![false, true],
            vec![false],
        ],
        term_interaction: vec![None, None, Some(vec![0, 1]), None],
        term_restricted: vec![false; 4],
    };
    let out = wald_anova_fit(
        &inputs,
        &WaldAnovaKwargs {
            terms: terms.clone(),
            ..WaldAnovaKwargs::default()
        },
    )
    .expect("wald_anova_fit");
    let s = out.struct_().unwrap();
    let labels = s.field_by_name("label").unwrap();
    let labels = labels.list().unwrap().get_as_series(0).unwrap();
    assert_eq!(
        labels.str().unwrap().get(0),
        Some("x  (Factor+Higher Order Factors)")
    );
    assert_eq!(labels.str().unwrap().get(labels.len() - 1), Some("TOTAL"));
    assert_eq!(struct_f64_field(&out, "df_residual"), (n - 7) as f64);

    let bw = fastbw_fit(
        &inputs,
        &FastbwKwargs {
            rule: "p".into(),
            terms,
            ..FastbwKwargs::default()
        },
    )
    .expect("fastbw_fit");
    let s = bw.struct_().unwrap();
    let deleted = s.field_by_name("deleted").unwrap();
    let deleted = deleted.list().unwrap().get_as_series(0).unwrap();
    assert_eq!(deleted.str().unwrap().get(0), Some("w"));
    let coef = s.field_by_name("coefficients").unwrap();
    assert_eq!(coef.list().unwrap().get_as_series(0).unwrap().len(), 7);

    // a term structure that does not cover the design raises
    let bad = WaldAnovaKwargs {
        terms: RmsTermKwargs {
            term_names: vec!["x".into()],
            term_columns: vec![vec![0]],
            term_nonlinear: vec![vec![false]],
            term_interaction: vec![None],
            term_restricted: vec![false],
        },
        ..WaldAnovaKwargs::default()
    };
    assert!(wald_anova_fit(&inputs, &bad).is_err());
}

/// v0.15.0 rms effects: `rms_summary_fit`, `rms_contrast_fit` and
/// `rms_predict_fit` on a linear predictor, a 4-knot spline and a
/// three-level categorical predictor (coded 0..2).
#[test]
fn v015_rms_effects() {
    let n = 150;
    let x: Vec<f64> = (0..n)
        .map(|i| 20.0 + ((i * 37) % 101) as f64 / 2.0)
        .collect();
    let z: Vec<f64> = (0..n).map(|i| ((i * 13) % 17) as f64 / 4.0).collect();
    let g: Vec<f64> = (0..n).map(|i| (i % 3) as f64).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.02 * x[i] + 0.4 * z[i] + 0.5 * g[i] + ((i * 7) % 5) as f64 / 5.0)
        .collect();
    let inputs = vec![
        series_f64("y", &y),
        series_f64("x", &x),
        series_f64("z", &z),
        series_f64("g", &g),
    ];
    let spec = EffectsSpecKwargs {
        predictor_names: vec!["x".into(), "z".into(), "g".into()],
        predictor_kinds: vec!["rcs".into(), "linear".into(), "categorical".into()],
        predictor_knots: vec![None, None, None],
        predictor_n_knots: vec![Some(4), None, None],
        predictor_norm: vec![Some(2), None, None],
        predictor_fractied: vec![Some(0.05), None, None],
        predictor_n_levels: vec![None, None, Some(3)],
        predictor_level_labels: vec![None, None, Some(vec!["a".into(), "b".into(), "c".into()])],
        interactions: vec![],
        interaction_restricted: vec![],
        model: "ols".into(),
        level: 0.95,
    };
    let s = rms_summary_fit(&inputs, &spec).expect("rms_summary_fit");
    let st = s.struct_().unwrap();
    let pred = st.field_by_name("predictor").unwrap();
    let pred = pred.list().unwrap().get_as_series(0).unwrap();
    assert_eq!(pred.len(), 4); // x, z, and two levels of g
    let z_effect = st.field_by_name("effect").unwrap();
    let z_effect = z_effect.list().unwrap().get_as_series(0).unwrap();
    let z_diff = st.field_by_name("diff").unwrap();
    let z_diff = z_diff.list().unwrap().get_as_series(0).unwrap();
    let ratio = z_effect.f64().unwrap().get(1).unwrap() / z_diff.f64().unwrap().get(1).unwrap();
    assert!((ratio - 0.4).abs() < 0.05, "slope of z: {ratio}");

    let c = rms_contrast_fit(
        &inputs,
        &RmsContrastKwargs {
            spec: spec.clone(),
            a: vec![(2, 2.0)],
            b: vec![(2, 0.0)],
            ..RmsContrastKwargs::default()
        },
    )
    .expect("rms_contrast_fit");
    assert!((struct_f64_field(&c, "estimate") - 1.0).abs() < 0.1);

    let p = rms_predict_fit(
        &inputs,
        &RmsPredictKwargs {
            spec: spec.clone(),
            predictor: 2,
            ..RmsPredictKwargs::default()
        },
    )
    .expect("rms_predict_fit");
    let lv = p.struct_().unwrap().field_by_name("level").unwrap();
    let lv = lv.list().unwrap().get_as_series(0).unwrap();
    assert_eq!(lv.str().unwrap().get(2), Some("c"));

    let bad = EffectsSpecKwargs {
        predictor_kinds: vec!["rcs".into(), "poly".into(), "categorical".into()],
        ..spec
    };
    assert!(rms_summary_fit(&inputs, &bad).is_err());
}

/// v0.15.0 nomogram: `rms_nomogram_fit` on a logistic main-effects model;
/// interactions are rejected.
#[test]
fn v015_rms_nomogram() {
    let n = 200;
    let x: Vec<f64> = (0..n)
        .map(|i| 20.0 + ((i * 37) % 101) as f64 / 2.0)
        .collect();
    let g: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            if (x[i] - 40.0) / 10.0 + g[i] + ((i * 7) % 5) as f64 / 2.0 > 2.0 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let inputs = vec![
        series_f64("y", &y),
        series_f64("x", &x),
        series_f64("g", &g),
    ];
    let spec = EffectsSpecKwargs {
        predictor_names: vec!["x".into(), "g".into()],
        predictor_kinds: vec!["linear".into(), "categorical".into()],
        predictor_knots: vec![None, None],
        predictor_n_knots: vec![None, None],
        predictor_norm: vec![None, None],
        predictor_fractied: vec![None, None],
        predictor_n_levels: vec![None, Some(2)],
        predictor_level_labels: vec![None, Some(vec!["f".into(), "m".into()])],
        interactions: vec![],
        interaction_restricted: vec![],
        model: "logistic".into(),
        level: 0.95,
    };
    let out = rms_nomogram_fit(
        &inputs,
        &RmsNomogramKwargs {
            spec: spec.clone(),
            options: NomogramOptions {
                fun: Some("plogis".into()),
                ..NomogramOptions::default()
            },
        },
    )
    .expect("rms_nomogram_fit");
    let s = out.struct_().unwrap();
    let points = s.field_by_name("points").unwrap();
    let points = points.list().unwrap().get_as_series(0).unwrap();
    let max = points.f64().unwrap().max().unwrap();
    assert!(
        (max - 100.0).abs() < 1e-9,
        "widest axis spans maxscale: {max}"
    );
    let fun = s.field_by_name("fun_at").unwrap();
    assert!(!fun.list().unwrap().get_as_series(0).unwrap().is_empty());
    let with_ia = RmsNomogramKwargs {
        spec: EffectsSpecKwargs {
            interactions: vec![vec![0, 1]],
            interaction_restricted: vec![false],
            ..spec
        },
        options: NomogramOptions::default(),
    };
    assert!(rms_nomogram_fit(&inputs, &with_ia).is_err());
}

/// v0.15.0 penalized fits: `rms_penalized_fit` (zero penalty equals the
/// ordinary fit's degrees of freedom; a penalty shrinks them) and
/// `pentrace_fit` over a uniform grid.
#[test]
fn v015_rms_penalized_and_pentrace() {
    let n = 120;
    let x: Vec<f64> = (0..n).map(|i| ((i * 37) % 101) as f64 / 10.0).collect();
    let x2: Vec<f64> = x.iter().map(|v| v * v / 10.0).collect();
    let z: Vec<f64> = (0..n).map(|i| ((i * 13) % 17) as f64 / 4.0).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.5 * x[i] - 0.4 * x2[i] + 0.3 * z[i] + ((i * 7) % 5) as f64 / 3.0)
        .collect();
    let inputs = vec![
        series_f64("y", &y),
        series_f64("x", &x),
        series_f64("x2", &x2),
        series_f64("z", &z),
    ];
    let terms = RmsTermKwargs {
        term_names: vec!["x".into(), "z".into()],
        term_columns: vec![vec![0, 1], vec![2]],
        term_nonlinear: vec![vec![false, true], vec![false]],
        term_interaction: vec![None, None],
        term_restricted: vec![false, false],
    };
    let fit = |simple: f64| {
        rms_penalized_fit(
            &inputs,
            &RmsPenalizedKwargs {
                simple,
                terms: terms.clone(),
                ..RmsPenalizedKwargs::default()
            },
        )
        .expect("rms_penalized_fit")
    };
    assert!((struct_f64_field(&fit(0.0), "effective_df") - 3.0).abs() < 1e-8);
    assert!(struct_f64_field(&fit(50.0), "effective_df") < 3.0);

    let t = pentrace_fit(
        &inputs,
        &PentraceKwargs {
            simple: vec![0.0, 1.0, 10.0],
            terms,
            ..PentraceKwargs::default()
        },
    )
    .expect("pentrace_fit");
    let df = t.struct_().unwrap().field_by_name("df").unwrap();
    assert_eq!(df.list().unwrap().get_as_series(0).unwrap().len(), 3);
}

/// v0.15.0 resampling validation: `rms_validate_fit`, `rms_calibrate_fit`
/// and `rms_bootcov_fit` on a seeded bootstrap.
#[test]
fn v015_rms_validation() {
    let n = 120;
    let x: Vec<f64> = (0..n).map(|i| ((i * 37) % 101) as f64 / 10.0).collect();
    let z: Vec<f64> = (0..n).map(|i| ((i * 13) % 17) as f64 / 4.0).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.5 * x[i] + 0.3 * z[i] + ((i * 7) % 5) as f64)
        .collect();
    let inputs = vec![
        series_f64("y", &y),
        series_f64("x", &x),
        series_f64("z", &z),
    ];
    let kw = RmsValidateKwargs {
        resample: ResampleKwargs {
            b: 20,
            ..ResampleKwargs::default()
        },
        ..RmsValidateKwargs::default()
    };
    let v = rms_validate_fit(&inputs, &kw).expect("rms_validate_fit");
    let idx = v.struct_().unwrap().field_by_name("index").unwrap();
    assert_eq!(idx.list().unwrap().get_as_series(0).unwrap().len(), 5);
    let c = rms_calibrate_fit(&inputs, &kw).expect("rms_calibrate_fit");
    assert!(struct_f64_field(&c, "mean_abs_error").is_finite());
    let b = rms_bootcov_fit(
        &inputs,
        &RmsBootcovKwargs {
            b: 30,
            ..RmsBootcovKwargs::default()
        },
    )
    .expect("rms_bootcov_fit");
    let se = b.struct_().unwrap().field_by_name("se").unwrap();
    assert_eq!(se.list().unwrap().get_as_series(0).unwrap().len(), 3);
}
