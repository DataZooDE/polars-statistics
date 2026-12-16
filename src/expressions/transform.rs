//! Response-transformation expressions (RMS Ch 16), backed by
//! `anofox_regression::transform`:
//!
//! * `ps.box_cox` — Box–Cox profile likelihood of `λ` with its
//!   likelihood-ratio interval (`MASS::boxcox(lm(y ~ x))`);
//! * `ps.smearing_estimate` — Duan's smearing estimate of the mean /
//!   median / a quantile of `Y` on the original scale from a model of
//!   `log Y` or a Box–Cox transform of `Y` (`Hmisc::smearingEst`);
//! * `ps.areg` — additive regression with optimal transformations of both
//!   sides (`Hmisc::areg`).

use faer::{Col, Mat};
use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use anofox_regression::transform::{
    areg, box_cox, box_cox_inverse, smearing_estimate, Areg, AregBasis, AregOptions, AregType,
    BoxCoxOptions, BoxCoxProfile, Smearing,
};

fn f64_values(s: &Series) -> PolarsResult<Vec<f64>> {
    let ca = super::inputs::as_f64(s)?;
    Ok(ca.iter().map(|v| v.unwrap_or(f64::NAN)).collect())
}

fn list_f64(name: &str, v: &[f64]) -> Series {
    Series::new(name.into(), &[Series::new("item".into(), v)])
}

fn list_u32(name: &str, v: &[u32]) -> Series {
    Series::new(name.into(), &[Series::new("item".into(), v)])
}

/// Complete rows of `[y, *x]` (every value finite): `(y, x)` with `x` an
/// `n × p` matrix.
fn complete_rows(inputs: &[Series]) -> PolarsResult<(Vec<f64>, Mat<f64>)> {
    let cols = inputs
        .iter()
        .map(f64_values)
        .collect::<PolarsResult<Vec<_>>>()?;
    let n = cols.first().map_or(0, |c| c.len());
    let keep: Vec<usize> = (0..n)
        .filter(|&i| cols.iter().all(|c| c[i].is_finite()))
        .collect();
    let y: Vec<f64> = keep.iter().map(|&i| cols[0][i]).collect();
    let p = cols.len() - 1;
    let x = Mat::from_fn(keep.len(), p, |i, j| cols[j + 1][keep[i]]);
    Ok((y, x))
}

// ---------------------------------------------------------------------------
// Box–Cox profile
// ---------------------------------------------------------------------------

/// Named kwargs of `ps.box_cox`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct BoxCoxKwargs {
    /// The `λ` grid (default MASS `seq(-2, 2, 0.1)`).
    pub lambdas: Option<Vec<f64>>,
    /// Fit the model with an intercept.
    pub with_intercept: bool,
    /// Level of the likelihood-ratio interval of `λ`.
    pub conf_level: f64,
}

impl Default for BoxCoxKwargs {
    fn default() -> Self {
        Self {
            lambdas: None,
            with_intercept: true,
            conf_level: 0.95,
        }
    }
}

const BOX_COX_SCALARS: [&str; 4] = ["lambda", "max_log_likelihood", "ci_lower", "ci_upper"];

/// Output schema of `pl_box_cox`.
pub fn box_cox_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields: Vec<Field> = BOX_COX_SCALARS
        .iter()
        .map(|n| Field::new((*n).into(), DataType::Float64))
        .collect();
    for n in ["lambdas", "log_likelihood"] {
        fields.push(Field::new(
            n.into(),
            DataType::List(Box::new(DataType::Float64)),
        ));
    }
    fields.push(Field::new("n_observations".into(), DataType::UInt32));
    Ok(Field::new("box_cox".into(), DataType::Struct(fields)))
}

/// Run the Box–Cox profile on the complete rows of `[y, *x]`.
pub fn box_cox_profile(inputs: &[Series], kwargs: &BoxCoxKwargs) -> PolarsResult<BoxCoxProfile> {
    let (y, x) = complete_rows(inputs)?;
    let mut options = BoxCoxOptions::default()
        .with_intercept(kwargs.with_intercept)
        .confidence_level(kwargs.conf_level);
    if let Some(l) = &kwargs.lambdas {
        options = options.lambdas(l.clone());
    }
    let y = Col::from_fn(y.len(), |i| y[i]);
    box_cox(&x, &y, &options).map_err(|e| polars_err!(ComputeError: "box_cox: {}", e))
}

/// Public Rust-callable variant of `ps.box_cox`: `lambda` (the maximising
/// `λ̂`), `max_log_likelihood`, the likelihood-ratio interval `ci_lower` /
/// `ci_upper` (NaN when the profile stays above the cut to the grid end),
/// the grid `lambdas` with its profile `log_likelihood`, and the complete
/// rows used.
pub fn box_cox_fit(inputs: &[Series], kwargs: &BoxCoxKwargs) -> PolarsResult<Series> {
    let n = complete_rows(inputs)?.0.len();
    let p = box_cox_profile(inputs, kwargs)?;
    let scalars = [
        p.lambda_hat,
        p.max_log_likelihood,
        p.ci_lower.unwrap_or(f64::NAN),
        p.ci_upper.unwrap_or(f64::NAN),
    ];
    let mut cols: Vec<Series> = BOX_COX_SCALARS
        .iter()
        .zip(scalars)
        .map(|(n, v)| Series::new((*n).into(), &[v]))
        .collect();
    cols.push(list_f64("lambdas", &p.lambdas));
    cols.push(list_f64("log_likelihood", &p.log_likelihood));
    cols.push(Series::new("n_observations".into(), &[n as u32]));
    StructChunked::from_series("box_cox".into(), 1, cols.iter()).map(|ca| ca.into_series())
}

/// Box–Cox profile expression (`ps.box_cox`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=box_cox_output_dtype)]
fn pl_box_cox(inputs: &[Series], kwargs: BoxCoxKwargs) -> PolarsResult<Series> {
    box_cox_fit(inputs, &kwargs)
}

// ---------------------------------------------------------------------------
// Smearing
// ---------------------------------------------------------------------------

/// Named kwargs of `ps.smearing_estimate`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct SmearingKwargs {
    /// The model's transform of `Y`: `"log"`, `"box_cox"`, `"sqrt"` or
    /// `"identity"`.
    pub transform: String,
    /// `λ` of a `"box_cox"` transform.
    pub lambda_: f64,
    /// `"mean"` (Duan's smearing), `"median"`, `"quantile"` or `"fitted"`.
    pub statistic: String,
    /// Quantile of the residuals for `statistic="quantile"`.
    pub q: f64,
}

impl Default for SmearingKwargs {
    fn default() -> Self {
        Self {
            transform: "log".to_string(),
            lambda_: 0.0,
            statistic: "mean".to_string(),
            q: 0.5,
        }
    }
}

/// The inverse transform `g⁻¹` of a smearing transform name.
pub fn smearing_inverse(transform: &str, lambda: f64) -> PolarsResult<Box<dyn Fn(f64) -> f64>> {
    Ok(match transform.to_ascii_lowercase().as_str() {
        "log" => Box::new(f64::exp),
        "sqrt" => Box::new(|z: f64| z * z),
        "identity" => Box::new(|z: f64| z),
        "box_cox" | "boxcox" => {
            if !lambda.is_finite() {
                polars_bail!(ComputeError: "smearing_estimate: lambda_ must be finite");
            }
            Box::new(move |z: f64| box_cox_inverse(z, lambda))
        }
        other => polars_bail!(
            ComputeError: "smearing_estimate: transform must be \"log\", \"box_cox\", \"sqrt\" \
            or \"identity\", got \"{}\"",
            other
        ),
    })
}

fn parse_smearing(statistic: &str, q: f64) -> PolarsResult<Smearing> {
    Ok(match statistic.to_ascii_lowercase().as_str() {
        "mean" => Smearing::Mean,
        "median" => Smearing::Median,
        "quantile" => Smearing::Quantile(q),
        "fitted" => Smearing::Fitted,
        other => polars_bail!(
            ComputeError: "smearing_estimate: statistic must be \"mean\", \"median\", \
            \"quantile\" or \"fitted\", got \"{}\"",
            other
        ),
    })
}

/// Public Rust-callable variant of `ps.smearing_estimate`. `inputs` are
/// `[lp, residuals]`: every row's linear predictor (on the transformed
/// scale) is back-transformed using all finite residuals of the group.
/// A null `lp` row gives null.
pub fn smearing_estimate_fit(inputs: &[Series], kwargs: &SmearingKwargs) -> PolarsResult<Series> {
    let lp_ca = super::inputs::as_f64(&inputs[0])?;
    let lp_opt: Vec<Option<f64>> = lp_ca.iter().collect();
    let residuals: Vec<f64> = f64_values(&inputs[1])?
        .into_iter()
        .filter(|v| v.is_finite())
        .collect();
    let inverse = smearing_inverse(&kwargs.transform, kwargs.lambda_)?;
    let statistic = parse_smearing(&kwargs.statistic, kwargs.q)?;
    let lp: Vec<f64> = lp_opt.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let est = smearing_estimate(&lp, &residuals, inverse, statistic)
        .map_err(|e| polars_err!(ComputeError: "smearing_estimate: {}", e))?;
    let out: Vec<Option<f64>> = lp_opt.iter().zip(est).map(|(l, e)| l.map(|_| e)).collect();
    Ok(Series::new(inputs[0].name().clone(), out))
}

/// Output schema of `pl_smearing_estimate`.
pub fn smearing_output_dtype(input_fields: &[Field]) -> PolarsResult<Field> {
    let name = input_fields
        .first()
        .map_or_else(|| "smearing".into(), |f| f.name().clone());
    Ok(Field::new(name, DataType::Float64))
}

/// Smearing back-transformation expression (`ps.smearing_estimate`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=smearing_output_dtype)]
fn pl_smearing_estimate(inputs: &[Series], kwargs: SmearingKwargs) -> PolarsResult<Series> {
    smearing_estimate_fit(inputs, &kwargs)
}

// ---------------------------------------------------------------------------
// areg
// ---------------------------------------------------------------------------

/// Named kwargs of `ps.areg`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct AregKwargs {
    /// Number of spline knots (0 makes every spline linear).
    pub nk: usize,
    /// Type per predictor: `"s"` spline, `"l"` linear, `"c"` categorical
    /// (default all `"s"`).
    pub x_types: Option<Vec<String>>,
    /// Type of the response.
    pub y_type: String,
}

impl Default for AregKwargs {
    fn default() -> Self {
        Self {
            nk: 4,
            x_types: None,
            y_type: "s".to_string(),
        }
    }
}

/// Parse an `areg` variable type (`"s"`, `"l"`, `"c"` or the long names).
pub fn parse_areg_type(s: &str) -> Result<AregType, String> {
    match s.to_ascii_lowercase().as_str() {
        "s" | "spline" => Ok(AregType::Spline),
        "l" | "linear" => Ok(AregType::Linear),
        "c" | "categorical" => Ok(AregType::Categorical),
        other => Err(format!(
            "areg: type must be \"s\" (spline), \"l\" (linear) or \"c\" (categorical), got \
             \"{other}\""
        )),
    }
}

/// Build [`AregOptions`] from the `areg` parameters.
pub fn areg_options(
    nk: usize,
    x_types: Option<&[String]>,
    y_type: &str,
) -> Result<AregOptions, String> {
    let x_types = x_types
        .map(|v| {
            v.iter()
                .map(|s| parse_areg_type(s))
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    Ok(AregOptions::default()
        .nk(nk)
        .x_types(x_types)
        .y_type(parse_areg_type(y_type)?))
}

/// Knots of a spline basis, empty otherwise.
pub fn areg_basis_knots(b: &AregBasis) -> Vec<f64> {
    match b {
        AregBasis::Spline { knots } => knots.clone(),
        AregBasis::Categorical { levels } => levels.clone(),
        _ => Vec::new(),
    }
}

const AREG_SCALARS: [&str; 3] = ["r_squared", "mad", "med"];
const AREG_LISTS: [&str; 3] = ["x_coefficients", "y_coefficients", "y_knots"];

/// Output schema of `pl_areg`.
pub fn areg_output_dtype(_input_fields: &[Field]) -> PolarsResult<Field> {
    let mut fields: Vec<Field> = AREG_SCALARS
        .iter()
        .map(|n| Field::new((*n).into(), DataType::Float64))
        .collect();
    for n in AREG_LISTS {
        fields.push(Field::new(
            n.into(),
            DataType::List(Box::new(DataType::Float64)),
        ));
    }
    fields.push(Field::new(
        "x_df".into(),
        DataType::List(Box::new(DataType::UInt32)),
    ));
    fields.push(Field::new("y_df".into(), DataType::UInt32));
    fields.push(Field::new("n_observations".into(), DataType::UInt32));
    Ok(Field::new("areg".into(), DataType::Struct(fields)))
}

/// Fit `areg` on the complete rows of `[y, *x]`.
pub fn areg_model(inputs: &[Series], kwargs: &AregKwargs) -> PolarsResult<(Areg, usize)> {
    if inputs.len() < 2 {
        polars_bail!(ComputeError: "areg: at least one predictor is required");
    }
    let options = areg_options(kwargs.nk, kwargs.x_types.as_deref(), &kwargs.y_type)
        .map_err(|e| polars_err!(ComputeError: "{}", e))?;
    let (y, x) = complete_rows(inputs)?;
    let fit = areg(&x, &y, &options).map_err(|e| polars_err!(ComputeError: "areg: {}", e))?;
    Ok((fit, y.len()))
}

/// Public Rust-callable variant of `ps.areg`: `r_squared`, `mad` / `med`
/// (mean / median `|y − ŷ|`, NaN when the response transformation is not
/// monotone), the coefficient lists (`x_coefficients`, `y_coefficients`,
/// each led by the intercept), the response knots `y_knots` (empty unless
/// the response is a spline), the basis widths `x_df` / `y_df` and the
/// complete rows used.
pub fn areg_fit(inputs: &[Series], kwargs: &AregKwargs) -> PolarsResult<Series> {
    let (fit, n) = areg_model(inputs, kwargs)?;
    let scalars = [
        fit.r_squared,
        fit.mad.unwrap_or(f64::NAN),
        fit.med.unwrap_or(f64::NAN),
    ];
    let mut cols: Vec<Series> = AREG_SCALARS
        .iter()
        .zip(scalars)
        .map(|(n, v)| Series::new((*n).into(), &[v]))
        .collect();
    let xc: Vec<f64> = fit.x_coefficients.iter().copied().collect();
    let yc: Vec<f64> = fit.y_coefficients.iter().copied().collect();
    cols.push(list_f64("x_coefficients", &xc));
    cols.push(list_f64("y_coefficients", &yc));
    cols.push(list_f64("y_knots", fit.y_knots().unwrap_or(&[])));
    let xdf: Vec<u32> = fit.x_df.iter().map(|&d| d as u32).collect();
    cols.push(list_u32("x_df", &xdf));
    cols.push(Series::new("y_df".into(), &[fit.y_df as u32]));
    cols.push(Series::new("n_observations".into(), &[n as u32]));
    StructChunked::from_series("areg".into(), 1, cols.iter()).map(|ca| ca.into_series())
}

/// Additive regression with optimal transformations expression (`ps.areg`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=areg_output_dtype)]
fn pl_areg(inputs: &[Series], kwargs: AregKwargs) -> PolarsResult<Series> {
    areg_fit(inputs, &kwargs)
}
