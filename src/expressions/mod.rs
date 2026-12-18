//! Polars expression functions for statistical tests and regression.
//!
//! These functions use the #[polars_expr] macro to create expressions
//! that work with group_by and over operations.

mod accuracy;
mod aft;
mod categorical;
mod correlation;
mod cox;
mod distributional;
mod drift;
mod embedding;
mod evaluation;
mod forecast;
mod glm_likelihood;
mod gls;
mod inputs;
mod mediation;
mod modern;
mod monitoring;
mod nonparametric;
mod ordinal;
mod output_types;
mod parametric;
mod penalized_glm;
mod posthoc;
mod regression;
mod regression_surface;
mod resampling;
mod rms;
mod rms_effects;
mod rms_penalty;
mod rms_validation;
mod shrinkage;
mod splines;
mod survival;
mod timeseries;
mod tost;
mod transform;

// Re-exports for polars plugin FFI - these are used via Python
#[allow(unused_imports)]
pub use accuracy::*;
#[allow(unused_imports)]
pub use aft::*;
#[allow(unused_imports)]
pub use categorical::*;
#[allow(unused_imports)]
pub use correlation::*;
#[allow(unused_imports)]
pub use cox::*;
#[allow(unused_imports)]
pub use distributional::*;
#[allow(unused_imports)]
pub use drift::*;
#[allow(unused_imports)]
pub use embedding::*;
#[allow(unused_imports)]
pub use evaluation::*;
#[allow(unused_imports)]
pub use forecast::*;
#[allow(unused_imports)]
pub use glm_likelihood::*;
#[allow(unused_imports)]
pub use gls::*;
#[allow(unused_imports)]
pub use mediation::*;
#[allow(unused_imports)]
pub use modern::*;
#[allow(unused_imports)]
pub use monitoring::*;
#[allow(unused_imports)]
pub use nonparametric::*;
#[allow(unused_imports)]
pub use ordinal::*;
#[allow(unused_imports)]
pub use output_types::*;
#[allow(unused_imports)]
pub use parametric::*;
#[allow(unused_imports)]
pub use penalized_glm::*;
#[allow(unused_imports)]
pub use posthoc::*;
#[allow(unused_imports)]
pub use regression::*;
#[allow(unused_imports)]
pub use regression_surface::*;
#[allow(unused_imports)]
pub use resampling::*;
#[allow(unused_imports)]
pub use rms::*;
#[allow(unused_imports)]
pub use rms_effects::*;
#[allow(unused_imports)]
pub use rms_penalty::*;
#[allow(unused_imports)]
pub use rms_validation::*;
#[allow(unused_imports)]
pub use shrinkage::*;
#[allow(unused_imports)]
pub use splines::*;
#[allow(unused_imports)]
pub use survival::*;
#[allow(unused_imports)]
pub use timeseries::*;
#[allow(unused_imports)]
pub use tost::*;
#[allow(unused_imports)]
pub use transform::*;
