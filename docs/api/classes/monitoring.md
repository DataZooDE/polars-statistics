# Monitoring Classes

Fit a monitoring reference once, then apply it to new data, either directly on numpy
arrays or inside Polars through the expressions on [Model Monitoring](../tests/monitoring.md).
New in 0.14.0.

Every class accepts lists, numpy arrays (any numeric or boolean dtype), Polars Series and,
for matrices, Polars DataFrames. Labels and predictions are bool, or numbers where
non-zero is positive. Each class has `is_fitted()`, `summary()`, `to_dict()` and the
static method `from_dict(d)`: `to_dict()` is the complete fitted state (plain numbers and
arrays), so a model can be saved and rebuilt without refitting, and any expression's
`model=` takes either the object or its dict.

## IsotonicCalibrator

Isotonic calibration of classifier scores (pool-adjacent-violators, then linear
interpolation between the knots, clipped to the end knots), as scikit-learn's
`IsotonicRegression(out_of_bounds="clip")`.

```text
from polars_statistics import IsotonicCalibrator

cal = IsotonicCalibrator().fit(scores, labels)
cal.calibrate(new_scores)          # numpy array of probabilities
cal.x, cal.y                       # knots: increasing scores, non-decreasing probabilities
cal.n_knots
IsotonicCalibrator.from_parts(x, y)
```

## PlattCalibrator

Platt (sigmoid) calibration `p = 1 / (1 + exp(a * score + b))`, fitted on Platt's
smoothed targets as scikit-learn's `_sigmoid_calibration`.

```text
from polars_statistics import PlattCalibrator

cal = PlattCalibrator().fit(scores, labels)
cal.calibrate(new_scores)
cal.a, cal.b
PlattCalibrator.from_parts(a, b)
```

## PCA

Principal component analysis, as R `prcomp` (centred; with `scale=True` also scaled to unit
variance). Loadings are signed so their largest-magnitude entry is positive.

```text
from polars_statistics import PCA

pca = PCA(scale=False).fit(X)                  # X: (n_samples, n_features)
pca.transform(X, n_components=None)            # scores, (n_samples, k)
pca.reconstruct(X, n_components=None)          # rows rebuilt from k components
pca.reconstruction_error(X, n_components=None) # per-row error on the standardised scale
pca.n_components_for_variance(0.9)             # fewest components above 90 % of the variance
```

| Property | Meaning |
|---|---|
| `center` | column means |
| `scale` | column standard deviations (`None` without scaling) |
| `sdev` | component standard deviations (R `sdev`) |
| `rotation` | loadings, `(n_features, n_components)` (R `rotation`) |
| `explained_variance_ratio` | share of the total variance per component |
| `n_components`, `n_features` | `min(n_samples - 1, n_features)` components |

## ReconstructionDrift

Multivariate drift by PCA reconstruction error, NannyML's
`DataReconstructionDriftCalculator`: impute missing values with the reference means,
standardise (population standard deviation), keep the leading components and measure how
well they reconstruct new rows.

```text
from polars_statistics import ReconstructionDrift

drift = ReconstructionDrift(
    n_components=None,   # float in (0, 1): variance share (None = NannyML's 0.65); int: fixed
    scale=True,
    impute_nan=True,
)
drift.fit(reference)                 # (n_samples, n_features), NaN allowed
drift.row_errors(X)                  # per-row reconstruction errors
drift.chunk_error(X)                 # {"n", "value", "std", "sampling_error",
                                     #  "lower_confidence", "upper_confidence"}
drift.thresholds(reference_chunk_values, method="std", lower=3.0, upper=3.0)
                                     # {"lower", "upper"}; a lower bound below 0 is None
```

Properties: `n_components` (components kept), `n_features`, `impute_nan`, `center`,
`scale`, `sdev`, `rotation`, `explained_variance_ratio`.

## CBPE

Confidence-based performance estimation of a binary classifier, NannyML's CBPE: estimate
ROC AUC, F1, precision, recall, specificity, accuracy and the confusion counts of chunks
whose labels are not known yet.

```text
from polars_statistics import CBPE

cbpe = CBPE(calibration="isotonic", threshold=0.5)   # "isotonic", "platt", "none"
cbpe.fit(ref_scores, ref_labels, predictions=None)    # both classes must occur
cbpe.estimate(scores, predictions=None)   # dict: n and <metric>_value, _sampling_error,
                                          # _lower_confidence, _upper_confidence
cbpe.realized(scores, labels, predictions=None)  # dict: n and the realized metrics
cbpe.calibrate(scores)                    # calibrated probabilities
```

`predictions` defaults to `score >= threshold`. Properties: `calibration`, `threshold`,
`isotonic_x` / `isotonic_y` (isotonic) or `platt_a` / `platt_b` (Platt), and `sampling`,
the 15 reference sampling components (per-metric standard deviations and population
fractions) behind the sampling errors.
