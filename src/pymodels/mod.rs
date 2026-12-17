//! Python-facing model wrappers using PyO3.

// Shared result-ergonomics helpers (to_dict / __repr__ / summary).
pub(crate) mod ergonomics;

// Shared contextual error constructors (not-fitted / shape validation).
pub(crate) mod errors;

// Shared `broom::augment`-style per-observation diagnostics helper.
pub(crate) mod augment;

// Shared phase-22 inference / diagnostics helpers (predict_se, vcov, ...).
pub(crate) mod surface;

// Shared classic-GLM accessors (vcov / offset / family).
pub(crate) mod glm_common;

// Shared `ModelInfo` -> dict helper (UPST-09).
pub(crate) mod model_info;

// Shared `na_action` (R na.action) parsing and na.exclude padding.
pub(crate) mod na_action;

// Shared input / persistence helpers of the monitoring classes.
pub(crate) mod monitoring_common;

// Regression models
mod py_aid;
mod py_alm;
mod py_ard;
mod py_bayesian_ridge;
mod py_bls;
mod py_bootstrap;
mod py_cloglog;
mod py_elastic_net;
mod py_gamma;
mod py_glmm;
mod py_huber;
mod py_isotonic;
mod py_lars;
mod py_lm_dynamic;
mod py_logistic;
mod py_logistic_regression;
mod py_moment_accumulator;
mod py_negative_binomial;
mod py_ols;
mod py_passive_aggressive;
mod py_penalized_glm;
mod py_pls;
mod py_poisson;
mod py_probit;
mod py_pspline;
mod py_quantile;
mod py_ransac;
mod py_ridge;
mod py_rls;
mod py_theil_sen;
mod py_tweedie;
mod py_wls;

// Survival models
mod py_aft;
mod py_areg;
mod py_continuation_ratio;
mod py_cox;
mod py_gls;
mod py_mediation;
mod py_multinomial_logistic;
mod py_ordinal;
pub(crate) mod py_rms;
pub(crate) mod py_splines;

// Monitoring models (calibrators, PCA, reconstruction drift, CBPE)
mod py_cbpe;
mod py_isotonic_calibrator;
mod py_pca;
mod py_platt_calibrator;
mod py_reconstruction_drift;

// Statistical test models
mod py_brown_forsythe;
mod py_brunner_munzel;
mod py_dagostino;
mod py_kruskal_wallis;
mod py_mann_whitney;
mod py_shapiro_wilk;
mod py_ttest_ind;
mod py_ttest_paired;
mod py_wilcoxon;
mod py_yuen_test;

// Regression model exports
pub use py_aid::{PyAid, PyAidResult};
pub use py_alm::PyALM;
pub use py_ard::PyARD;
pub use py_bayesian_ridge::PyBayesianRidge;
pub use py_bls::PyBLS;
pub use py_bootstrap::{PyCircularBlockBootstrap, PyMovingBlockBootstrap, PyStationaryBootstrap};
pub use py_cloglog::PyCloglog;
pub use py_elastic_net::PyElasticNet;
pub use py_gamma::PyGamma;
pub use py_glmm::PyGLMM;
pub use py_huber::PyHuber;
pub use py_isotonic::PyIsotonic;
pub use py_lars::PyLARS;
pub use py_lm_dynamic::PyLmDynamic;
pub use py_logistic::PyLogistic;
pub use py_logistic_regression::PyLogisticRegression;
pub use py_moment_accumulator::PyMomentAccumulator;
pub use py_negative_binomial::PyNegativeBinomial;
pub use py_ols::PyOLS;
pub use py_passive_aggressive::PyPassiveAggressive;
pub use py_penalized_glm::PyPenalizedGLM;
pub use py_pls::PyPls;
pub use py_poisson::PyPoisson;
pub use py_probit::PyProbit;
pub use py_pspline::PyPSpline;
pub use py_quantile::PyQuantile;
pub use py_ransac::PyRANSAC;
pub use py_ridge::PyRidge;
pub use py_rls::PyRLS;
pub use py_theil_sen::PyTheilSen;
pub use py_tweedie::PyTweedie;
pub use py_wls::PyWLS;

// Survival model exports
pub use py_aft::PyAFT;
pub use py_cox::PyCoxPH;

// Ordinal / multi-class, GLS and mediation exports
pub use py_areg::PyAreg;
pub use py_continuation_ratio::PyContinuationRatio;
pub use py_gls::PyGLS;
pub use py_mediation::PyMediation;
pub use py_multinomial_logistic::PyMultinomialLogistic;
pub use py_ordinal::PyOrdinal;

// Monitoring model exports
pub use py_cbpe::PyCBPE;
pub use py_isotonic_calibrator::PyIsotonicCalibrator;
pub use py_pca::PyPCA;
pub use py_platt_calibrator::PyPlattCalibrator;
pub use py_reconstruction_drift::PyReconstructionDrift;

// Statistical test model exports
pub use py_brown_forsythe::PyBrownForsythe;
pub use py_brunner_munzel::PyBrunnerMunzel;
pub use py_dagostino::PyDAgostino;
pub use py_kruskal_wallis::PyKruskalWallis;
pub use py_mann_whitney::PyMannWhitneyU;
pub use py_shapiro_wilk::PyShapiroWilk;
pub use py_ttest_ind::PyTTestInd;
pub use py_ttest_paired::PyTTestPaired;
pub use py_wilcoxon::PyWilcoxonSignedRank;
pub use py_yuen_test::PyYuenTest;
