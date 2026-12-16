//! Regression-spline basis expressions (`ps.rcs`, `ps.lsp`, `ps.bspline`
//! and the knot helpers `ps.rcs_knots`, `ps.bspline_knots`), backed by
//! `anofox_regression::splines`:
//!
//! * [`Rcs`] — restricted (natural) cubic spline, `rms::rcs` /
//!   `Hmisc::rcspline.eval(inclx = TRUE)`, default knots by
//!   [`rcs_default_knots_with`] (RMS Table 2.3 quantiles);
//! * [`Lsp`] — linear spline, `rms::lsp`;
//! * [`BSpline`] — B-spline basis, scikit-learn `SplineTransformer`.
//!
//! The basis expressions are length-preserving: one struct row per input
//! row, one field per basis column. Data-driven knots are computed from the
//! finite values of the group (or the whole column outside `group_by` /
//! `over`). A null input row gives null basis fields; a NaN row gives NaN.

use polars::prelude::*;
#[cfg(feature = "python")]
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use anofox_regression::splines::{
    rcs_default_knots_with, BSpline, Basis, KnotPlacement, Lsp, Rcs, RcsNorm, SplineExtrapolation,
};

/// Named kwargs of `ps.rcs` / `ps.rcs_knots`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct RcsKwargs {
    /// Base name of the basis columns (default: the input column's name).
    pub name: Option<String>,
    /// Explicit knots (sorted and de-duplicated); `None` places
    /// `n_knots` default knots from the data.
    pub knots: Option<Vec<f64>>,
    /// Number of default knots (3–7 usual; rms default 5).
    pub n_knots: usize,
    /// Normalisation of the nonlinear terms: 0 none, 1 last interval,
    /// 2 `(t_k − t_1)^2` (rms default).
    pub norm: u8,
    /// `fractied` of `rcspline.eval` (tied-extreme fraction).
    pub fractied: f64,
}

impl Default for RcsKwargs {
    fn default() -> Self {
        Self {
            name: None,
            knots: None,
            n_knots: 5,
            norm: 2,
            fractied: 0.05,
        }
    }
}

/// Named kwargs of `ps.lsp`.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct LspKwargs {
    /// Base name of the basis columns (default: the input column's name).
    pub name: Option<String>,
    /// The knots (sorted and de-duplicated).
    pub knots: Vec<f64>,
}

/// Named kwargs of `ps.bspline` / `ps.bspline_knots`.
#[derive(Deserialize, Clone, Debug)]
#[serde(default)]
pub struct BSplineKwargs {
    /// Base name of the basis columns (default: the input column's name).
    pub name: Option<String>,
    /// Explicit base knots (strictly increasing); `None` places `n_knots`
    /// base knots on the data.
    pub knots: Option<Vec<f64>>,
    /// Number of base knots placed on the data (>= 2).
    pub n_knots: usize,
    /// Polynomial degree.
    pub degree: usize,
    /// `"uniform"` (default) or `"quantile"` knot placement.
    pub knot_placement: String,
    /// `"constant"` (default), `"linear"`, `"continue"`, `"periodic"` or
    /// `"error"`.
    pub extrapolation: String,
    /// Keep the last spline (sklearn `include_bias`).
    pub include_bias: bool,
}

impl Default for BSplineKwargs {
    fn default() -> Self {
        Self {
            name: None,
            knots: None,
            n_knots: 5,
            degree: 3,
            knot_placement: "uniform".to_string(),
            extrapolation: "constant".to_string(),
            include_bias: true,
        }
    }
}

fn parse_norm(norm: u8) -> PolarsResult<RcsNorm> {
    match norm {
        0 => Ok(RcsNorm::None),
        1 => Ok(RcsNorm::LastInterval),
        2 => Ok(RcsNorm::Range),
        other => polars_bail!(ComputeError: "rcs: norm must be 0, 1 or 2, got {}", other),
    }
}

fn parse_placement(s: &str) -> PolarsResult<KnotPlacement> {
    match s.to_ascii_lowercase().as_str() {
        "uniform" => Ok(KnotPlacement::Uniform),
        "quantile" => Ok(KnotPlacement::Quantile),
        other => polars_bail!(
            ComputeError: "bspline: knot_placement must be \"uniform\" or \"quantile\", got \"{}\"",
            other
        ),
    }
}

fn parse_extrapolation(s: &str) -> PolarsResult<SplineExtrapolation> {
    match s.to_ascii_lowercase().as_str() {
        "constant" => Ok(SplineExtrapolation::Constant),
        "linear" => Ok(SplineExtrapolation::Linear),
        "continue" => Ok(SplineExtrapolation::Continue),
        "periodic" => Ok(SplineExtrapolation::Periodic),
        "error" => Ok(SplineExtrapolation::Error),
        other => polars_bail!(
            ComputeError: "bspline: extrapolation must be one of \"constant\", \"linear\", \
            \"continue\", \"periodic\", \"error\"; got \"{}\"",
            other
        ),
    }
}

/// Sorted, de-duplicated copy (the knot normalisation of `Rcs::new`).
fn sorted_unique(v: &[f64]) -> Vec<f64> {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v.dedup();
    v
}

/// Number of basis columns `ps.rcs` returns for these kwargs.
pub fn rcs_n_columns(kwargs: &RcsKwargs) -> usize {
    match &kwargs.knots {
        Some(k) => sorted_unique(k).len().saturating_sub(1),
        None => kwargs.n_knots.saturating_sub(1),
    }
}

/// Number of basis columns `ps.bspline` returns for these kwargs.
pub fn bspline_n_columns(kwargs: &BSplineKwargs) -> usize {
    let m = kwargs.knots.as_ref().map_or(kwargs.n_knots, |k| k.len());
    let periodic = kwargs.extrapolation.eq_ignore_ascii_case("periodic");
    let ns = if periodic {
        m.saturating_sub(1)
    } else {
        (m + kwargs.degree).saturating_sub(1)
    };
    ns.saturating_sub(usize::from(!kwargs.include_bias))
}

/// rms column names: `x`, `x'`, `x''`, ...
fn primed(name: &str, j: usize) -> String {
    format!("{name}{}", "'".repeat(j))
}

fn struct_dtype(names: Vec<String>) -> DataType {
    DataType::Struct(
        names
            .into_iter()
            .map(|n| Field::new(n.into(), DataType::Float64))
            .collect(),
    )
}

fn input_name(input_fields: &[Field]) -> String {
    input_fields
        .first()
        .map_or_else(|| "x".to_string(), |f| f.name().to_string())
}

/// Output schema of `pl_rcs`: `n_columns` Float64 fields `x`, `x'`, ...
pub fn rcs_output_dtype(input_fields: &[Field], kwargs: RcsKwargs) -> PolarsResult<Field> {
    let name = kwargs
        .name
        .clone()
        .unwrap_or_else(|| input_name(input_fields));
    let names = (0..rcs_n_columns(&kwargs))
        .map(|j| primed(&name, j))
        .collect();
    Ok(Field::new(name.into(), struct_dtype(names)))
}

/// Output schema of `pl_lsp`: `len(knots) + 1` fields `x`, `x'`, ...
pub fn lsp_output_dtype(input_fields: &[Field], kwargs: LspKwargs) -> PolarsResult<Field> {
    let name = kwargs
        .name
        .clone()
        .unwrap_or_else(|| input_name(input_fields));
    let m = sorted_unique(&kwargs.knots).len() + 1;
    let names = (0..m).map(|j| primed(&name, j)).collect();
    Ok(Field::new(name.into(), struct_dtype(names)))
}

/// Output schema of `pl_bspline`: fields `x_sp_0`, `x_sp_1`, ...
pub fn bspline_output_dtype(input_fields: &[Field], kwargs: BSplineKwargs) -> PolarsResult<Field> {
    let name = kwargs
        .name
        .clone()
        .unwrap_or_else(|| input_name(input_fields));
    let names = (0..bspline_n_columns(&kwargs))
        .map(|j| format!("{name}_sp_{j}"))
        .collect();
    Ok(Field::new(name.into(), struct_dtype(names)))
}

/// Output schema of the knot helpers: `List(Float64)`.
pub fn knots_output_dtype(input_fields: &[Field]) -> PolarsResult<Field> {
    let name = input_name(input_fields);
    Ok(Field::new(
        name.into(),
        DataType::List(Box::new(DataType::Float64)),
    ))
}

/// Base name of the basis columns: the `name` kwarg, else the input's name
/// (else `x`; inside `over` the input name can be empty).
fn basis_name(s: &Series, name: Option<&str>) -> String {
    match name {
        Some(n) => n.to_string(),
        None if s.name().is_empty() => "x".to_string(),
        None => s.name().to_string(),
    }
}

/// The input as `Option<f64>` per row, and as `f64` (null → NaN).
fn read_x(s: &Series) -> PolarsResult<(Vec<Option<f64>>, Vec<f64>)> {
    let ca = super::inputs::as_f64(s)?;
    let opt: Vec<Option<f64>> = ca.iter().collect();
    let vals = opt.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    Ok((opt, vals))
}

/// The basis as a struct series (null fields where the input is null).
fn basis_to_struct(name: &str, basis: &Basis, null_rows: &[Option<f64>]) -> PolarsResult<Series> {
    let n = basis.columns.nrows();
    let cols: Vec<Series> = (0..basis.columns.ncols())
        .map(|j| {
            let vals: Vec<Option<f64>> = (0..n)
                .map(|i| null_rows[i].map(|_| basis.columns[(i, j)]))
                .collect();
            Series::new(basis.names[j].as_str().into(), vals)
        })
        .collect();
    Ok(StructChunked::from_series(name.into(), n, cols.iter())?.into_series())
}

/// The restricted cubic spline of these kwargs (explicit or default
/// knots from the finite values of `x`).
pub fn rcs_spline(x: &[f64], kwargs: &RcsKwargs) -> PolarsResult<Rcs> {
    let norm = parse_norm(kwargs.norm)?;
    let knots = match &kwargs.knots {
        Some(k) => k.clone(),
        None => rcs_default_knots_with(x, kwargs.n_knots, kwargs.fractied)
            .map_err(|e| polars_err!(ComputeError: "rcs: {}", e))?,
    };
    Rcs::new(&knots)
        .map(|r| r.with_norm(norm))
        .map_err(|e| polars_err!(ComputeError: "rcs: {}", e))
}

/// Public Rust-callable variant of `ps.rcs`: the restricted cubic spline
/// basis `[x, x', x'', ...]` of `inputs[0]`, one struct row per input row.
/// Errors when default knots collapse to fewer than `n_knots` (few distinct
/// values): the struct width is fixed by `n_knots`.
pub fn rcs_fit(inputs: &[Series], kwargs: &RcsKwargs) -> PolarsResult<Series> {
    let s = &inputs[0];
    let (opt, x) = read_x(s)?;
    let rcs = rcs_spline(&x, kwargs)?;
    let want = rcs_n_columns(kwargs);
    if rcs.n_columns() != want {
        polars_bail!(
            ComputeError: "rcs: only {} distinct knots could be placed for n_knots={} \
            (few distinct values); use n_knots={} or explicit knots",
            rcs.knots().len(), kwargs.n_knots, rcs.knots().len()
        );
    }
    let name = basis_name(s, kwargs.name.as_deref());
    basis_to_struct(&name, &rcs.basis(&x, &name), &opt)
}

/// Public Rust-callable variant of `ps.rcs_knots`: the knots `ps.rcs` uses
/// (`Hmisc::rcspline.eval(x, nk, knots.only = TRUE)`), as one list.
pub fn rcs_knots_fit(inputs: &[Series], kwargs: &RcsKwargs) -> PolarsResult<Series> {
    let s = &inputs[0];
    let (_, x) = read_x(s)?;
    let rcs = rcs_spline(&x, kwargs)?;
    Ok(Series::new(
        s.name().clone(),
        &[Series::new("item".into(), rcs.knots())],
    ))
}

/// Public Rust-callable variant of `ps.lsp`: the linear spline basis
/// `[x, (x − t1)+, (x − t2)+, ...]` (`rms::lsp`).
pub fn lsp_fit(inputs: &[Series], kwargs: &LspKwargs) -> PolarsResult<Series> {
    let s = &inputs[0];
    let (opt, x) = read_x(s)?;
    if kwargs.knots.is_empty() {
        polars_bail!(ComputeError: "lsp: at least one knot is required");
    }
    let lsp = Lsp::new(&kwargs.knots).map_err(|e| polars_err!(ComputeError: "lsp: {}", e))?;
    let name = basis_name(s, kwargs.name.as_deref());
    basis_to_struct(&name, &lsp.basis(&x, &name), &opt)
}

/// The B-spline of these kwargs (explicit or data-placed base knots).
pub fn bspline_spline(x: &[f64], kwargs: &BSplineKwargs) -> PolarsResult<BSpline> {
    let extrapolation = parse_extrapolation(&kwargs.extrapolation)?;
    let spline = match &kwargs.knots {
        Some(k) => BSpline::new(k, kwargs.degree),
        None => BSpline::from_data(
            x,
            kwargs.n_knots,
            kwargs.degree,
            parse_placement(&kwargs.knot_placement)?,
        ),
    }
    .map_err(|e| polars_err!(ComputeError: "bspline: {}", e))?;
    Ok(spline
        .with_extrapolation(extrapolation)
        .with_bias(kwargs.include_bias))
}

/// Public Rust-callable variant of `ps.bspline`: the B-spline basis
/// (scikit-learn `SplineTransformer`), fields `x_sp_0, x_sp_1, ...`.
pub fn bspline_fit(inputs: &[Series], kwargs: &BSplineKwargs) -> PolarsResult<Series> {
    let s = &inputs[0];
    let (opt, x) = read_x(s)?;
    let spline = bspline_spline(&x, kwargs)?;
    let name = basis_name(s, kwargs.name.as_deref());
    let basis = spline
        .basis(&x, &name)
        .map_err(|e| polars_err!(ComputeError: "bspline: {}", e))?;
    basis_to_struct(&name, &basis, &opt)
}

/// Public Rust-callable variant of `ps.bspline_knots`: the base knots
/// `ps.bspline` uses, as one list.
pub fn bspline_knots_fit(inputs: &[Series], kwargs: &BSplineKwargs) -> PolarsResult<Series> {
    let s = &inputs[0];
    let (_, x) = read_x(s)?;
    let spline = bspline_spline(&x, kwargs)?;
    Ok(Series::new(
        s.name().clone(),
        &[Series::new("item".into(), spline.base_knots())],
    ))
}

/// Restricted cubic spline basis expression (`ps.rcs`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=rcs_output_dtype)]
fn pl_rcs(inputs: &[Series], kwargs: RcsKwargs) -> PolarsResult<Series> {
    rcs_fit(inputs, &kwargs)
}

/// Default restricted-cubic-spline knots expression (`ps.rcs_knots`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=knots_output_dtype)]
fn pl_rcs_knots(inputs: &[Series], kwargs: RcsKwargs) -> PolarsResult<Series> {
    rcs_knots_fit(inputs, &kwargs)
}

/// Linear spline basis expression (`ps.lsp`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=lsp_output_dtype)]
fn pl_lsp(inputs: &[Series], kwargs: LspKwargs) -> PolarsResult<Series> {
    lsp_fit(inputs, &kwargs)
}

/// B-spline basis expression (`ps.bspline`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func_with_kwargs=bspline_output_dtype)]
fn pl_bspline(inputs: &[Series], kwargs: BSplineKwargs) -> PolarsResult<Series> {
    bspline_fit(inputs, &kwargs)
}

/// B-spline base knots expression (`ps.bspline_knots`).
#[cfg(feature = "python")]
#[polars_expr(output_type_func=knots_output_dtype)]
fn pl_bspline_knots(inputs: &[Series], kwargs: BSplineKwargs) -> PolarsResult<Series> {
    bspline_knots_fit(inputs, &kwargs)
}
