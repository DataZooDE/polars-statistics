# Model Monitoring

Tools to monitor a model in production after it has been checked on a reference
period. New in 0.14.0. They wrap the calibrators, the PCA and the `monitoring` module of
`anofox-statistics` 0.10.1, validated against NannyML 0.13.1, scikit-learn and R
`prcomp`:

- **Score calibration**: isotonic and Platt calibrators.
- **Principal components**: scores, reconstructions and reconstruction errors.
- **Multivariate drift**: NannyML's `DataReconstructionDriftCalculator`, the PCA
  reconstruction error of each chunk.
- **Alert thresholds**: NannyML's standard-deviation, constant and relative bands.
- **Performance estimation without labels**: NannyML's CBPE (confidence-based
  performance estimation) for binary classifiers, and the realized performance once the
  labels arrive.
- **Embedding drift**: distance, ratio and MMD drift of vector columns.

## Fitted reference

Monitoring compares new data with a reference. The reference model is fitted once by a
class (see [Monitoring Classes](../classes/monitoring.md)):
`IsotonicCalibrator`, `PlattCalibrator`, `PCA`, `ReconstructionDrift` or `CBPE`. The
expressions on this page take that fitted model through `model=`. Its fitted state is a
handful of numbers, which travel into the plugin with the expression, so one reference
serves every group:

```python
import polars as pl
import polars_statistics as ps

cbpe = ps.CBPE().fit(reference["score"], reference["label"])

analysis.group_by("chunk").agg(ps.cbpe_estimate("score", model=cbpe).alias("est"))
```

`model=` also accepts the class's `to_dict()` output, so a model saved as JSON works
without refitting.

Data that leaves a result undefined (an empty chunk, a non-finite value) gives NaN or
null rather than an error, so one bad group does not fail a `group_by`.

**Matrices.** PCA and reconstruction drift take the feature columns as a list of numeric
columns in the order the model was fitted on, or as one `List(f64)` / `Array(f64, d)`
column.

## Calibration

### `calibrate`

Calibrated probabilities of classifier scores, one value per row.

```python
ps.calibrate(scores, model) -> pl.Expr   # Float64 per row
```

| Model | Mapping |
|---|---|
| `IsotonicCalibrator` | linear interpolation between the isotonic knots, clipped to the end knots (scikit-learn `IsotonicRegression(out_of_bounds="clip")`) |
| `PlattCalibrator` | `1 / (1 + exp(a * score + b))` (scikit-learn `_sigmoid_calibration`) |
| `CBPE` | the calibrator the CBPE model was fitted with |

```python
cal = ps.IsotonicCalibrator().fit(train["score"], train["label"])
df.with_columns(prob=ps.calibrate("score", model=cal))
```

A null score gives null.

## Principal components

### `pca_transform`, `pca_reconstruct`, `pca_reconstruction_error`

Per-row principal component scores, reconstructions and reconstruction errors from a
fitted `PCA`.

```python
ps.pca_transform(columns, model, n_components=None) -> pl.Expr            # List(Float64)
ps.pca_reconstruct(columns, model, n_components=None) -> pl.Expr          # List(Float64)
ps.pca_reconstruction_error(columns, model, n_components=None) -> pl.Expr # Float64
```

- `pca_transform`: `((x - center) / scale) @ rotation[:, :k]`, as R
  `predict(prcomp(...))`.
- `pca_reconstruct`: the row rebuilt from its first `k` components, on the original
  scale.
- `pca_reconstruction_error`: the Euclidean distance between the standardised row and
  its reconstruction.

`n_components=None` uses every component. A row with a missing or non-finite value gives
null.

```python
pca = ps.PCA(scale=True).fit(train.select(cols).to_numpy())
df.with_columns(pc=ps.pca_transform(cols, model=pca, n_components=2))
```

## Reconstruction drift

Multivariate drift: when the joint distribution of the features changes, the reference
principal components reconstruct the rows worse, even if every single feature looks
unchanged.

### `reconstruction_error`

The reconstruction error of one chunk (an aggregation).

```python
ps.reconstruction_error(columns, model) -> pl.Expr
```

**Returns:** `Struct{n: u32, value, std, sampling_error, lower_confidence,
upper_confidence: f64}`. `value` is the mean row error, `std` the sample standard
deviation of the row errors, `sampling_error = std / sqrt(n)`, and the confidence band is
`value -/+ 3 sampling_error` (lower bound clipped at 0). With `impute_nan=True`
(default) missing values are replaced by the reference means.

### `reconstruction_row_errors`

The reconstruction error of each row.

```python
ps.reconstruction_row_errors(columns, model) -> pl.Expr   # Float64 per row
```

### Example: NannyML's workflow

```python
cols = ["car_value", "salary", "loan_length", "debt_to_income"]
drift = ps.ReconstructionDrift().fit(reference.select(cols).to_numpy())

def chunks(df):
    return (
        df.with_row_index()
        .group_by(pl.col("index") // 1000)
        .agg(ps.reconstruction_error(cols, model=drift).alias("e"))
        .unnest("e")
    )

ref_chunks = chunks(reference)
band = drift.thresholds(ref_chunks["value"].to_numpy())   # {"lower": ..., "upper": ...}

chunks(analysis).with_columns(
    alert=ps.threshold_alert("value", band["lower"], band["upper"])
)
```

`drift.thresholds(...)` is `threshold_band(values, clamp_lower=0.0,
override_with_none=True)`: NannyML drops a lower bound below 0.

## Thresholds

### `threshold_band`

Alert thresholds from reference values, typically one metric value per reference chunk
(an aggregation).

```python
ps.threshold_band(values, method="std", lower=3.0, upper=3.0, *, clamp_lower=None,
                  clamp_upper=None, override_with_none=False) -> pl.Expr
```

| `method` | Lower bound | Upper bound |
|---|---|---|
| `"std"` (NannyML's default) | `mean - lower * sd` | `mean + upper * sd` |
| `"constant"` | `lower` | `upper` |
| `"relative"` | `mean - lower * abs(mean)` | `mean + upper * abs(mean)` |

`sd` is the population standard deviation (`np.std`, NannyML). NaN values are ignored.
`lower=None` or `upper=None` gives no bound on that side. `clamp_lower` / `clamp_upper`
are the value limits of the metric (0 and 1 for a rate): a bound beyond its limit is
replaced by the limit, or by null with `override_with_none=True`.

**Returns:** `Struct{lower, upper: f64}`, null where there is no bound.

### `threshold_alert`

Whether a value lies outside a band, in pure Polars: `value < lower` or `value > upper`.
A null bound never alerts, and a null value does not alert.

```python
ps.threshold_alert(value, lower=None, upper=None) -> pl.Expr   # Boolean "alert"
```

## Performance estimation

### `cbpe_estimate`

Estimated performance of one unlabelled chunk (an aggregation), NannyML's CBPE. The
scores of the chunk are calibrated with the calibrator fitted on the reference, which
gives the expected confusion matrix. The metrics follow from it, and each sampling error
comes from the reference.

```python
ps.cbpe_estimate(scores, model, predictions=None) -> pl.Expr
```

`predictions` is the model's predicted label (bool or 0/1). Without it the prediction is
`score >= model.threshold`.

**Returns:** a flat struct: `n` (u32) and, for each metric `roc_auc`, `f1`, `precision`,
`recall`, `specificity`, `accuracy`, `true_positive`, `false_positive`,
`false_negative`, `true_negative`, the fields `<metric>_value`,
`<metric>_sampling_error`, `<metric>_lower_confidence` and `<metric>_upper_confidence`.
Confidence bounds are `value -/+ 3 sampling_error`, clipped to [0, 1] for the rates and
at 0 for the counts.

### `realized_performance`

The realized performance of a labelled chunk (an aggregation): the metrics CBPE
estimates, without sampling errors.

```python
ps.realized_performance(scores, labels, predictions=None, *, threshold=0.5) -> pl.Expr
```

**Returns:** `Struct{n: u32, roc_auc, f1, precision, recall, specificity, accuracy,
true_positive, false_positive, false_negative, true_negative: f64}`. A metric that is
undefined in the chunk (one class only) is NaN.

### Example: CBPE with NannyML's alert bands

```python
cbpe = ps.CBPE().fit(reference["score"], reference["label"])

# Bands from the realized performance of the reference chunks
ref_perf = (
    reference.group_by("chunk")
    .agg(ps.realized_performance("score", "label").alias("r"))
    .unnest("r")
)
band = ref_perf.select(
    ps.threshold_band("roc_auc", clamp_lower=0.0, clamp_upper=1.0).alias("b")
).unnest("b")

est = (
    analysis.group_by("chunk")
    .agg(ps.cbpe_estimate("score", model=cbpe).alias("e"))
    .unnest("e")
    .with_columns(
        alert=ps.threshold_alert("roc_auc_value", band["lower"][0], band["upper"][0])
    )
)
```

## Embedding drift

Drift of embedding (vector) columns between a reference and a current sample, a port of
evidently's `embeddings_drift`. The samples use the layouts of
[Data Drift](drift.md): two columns (or two lists of columns) of any lengths, or one
sample plus `is_reference=`. Each sample is one `List(f64)` / `Array(f64, d)` column
or a list of `d` numeric columns. Rows with a missing or NaN value are dropped.

```python
ps.embedding_distance_drift(reference, current=None, *, is_reference=None,
                            metric="euclidean", threshold=0.2, n_bootstrap=100,
                            quantile=0.95, seed=None) -> pl.Expr
ps.embedding_ratio_drift(reference, current=None, *, is_reference=None,
                         component_test="wasserstein", component_threshold=None,
                         threshold=0.2, seed=None) -> pl.Expr
ps.embedding_mmd_drift(reference, current=None, *, is_reference=None, threshold=0.015,
                       n_bootstrap=100, quantile=0.05, seed=None) -> pl.Expr
ps.embedding_mmd_bandwidth(reference, current=None, *, is_reference=None) -> pl.Expr
```

| Function | Score | Drift when |
|---|---|---|
| `embedding_distance_drift` | distance between the two mean embeddings (`"euclidean"`, `"cosine"`, `"cityblock"`, `"chebyshev"`, scipy's definitions) | score > threshold |
| `embedding_ratio_drift` | share of components that drift under `column_drift(component_test, component_threshold)` | score > threshold |
| `embedding_mmd_drift` | unbiased squared MMD, Gaussian kernel with the median-heuristic bandwidth (negative estimates reported as 0) | MMD² > threshold |

`threshold="bootstrap"` (distance and MMD) replaces the fixed threshold by the
`quantile` of the statistic between two resamples of the reference (sizes `m² / (m + n)`
and `m n / (m + n)`), over `n_bootstrap` resamples. Pass `seed` for reproducible
results.

**Returns:** `Struct{method: str, score, threshold: f64, drifted: bool}`;
`embedding_mmd_bandwidth` returns `Struct{bandwidth: f64}`, which is
`sqrt(median(d)² / 2)` over the reference-to-current distances. Invalid data gives a
NaN score and a null decision.

```python
df.group_by("model_version").agg(
    ps.embedding_mmd_drift("embedding", is_reference=pl.col("period") == "ref")
    .alias("mmd")
)
```

## Validation

Every result is checked against references in `tests/test_monitoring.py`, using the
tolerances of the upstream tests:

| Area | Reference |
|---|---|
| Isotonic calibrator | scikit-learn `IsotonicRegression` (ties), R `isoreg`; 1e-12 |
| Platt calibrator | R `glm` on Platt's targets (1e-9), scikit-learn `_sigmoid_calibration` (1e-5) |
| CBPE | NannyML 0.13.1 `CBPE` on its synthetic dataset and continuous scores: values 1e-9, sampling errors and bounds 1e-10 (ROC AUC 2e-4 on the synthetic data), realized performance 1e-12, thresholds and alerts |
| Reconstruction drift | NannyML 0.13.1 `DataReconstructionDriftCalculator` on the car-loan data: variance share 0.65, two fixed components and missing values; chunk values, bounds, thresholds and alerts 1e-9 |
| PCA | R `prcomp(scale. = TRUE)` for tall and wide data (rotation 1e-8), reconstructions and errors 1e-10 |
| Thresholds | NannyML `StandardDeviationThreshold` with and without value limits; 1e-12 |
| Embedding drift | R: mean-embedding distances 1e-12, component share, MMD² 1e-14, bandwidth 1e-12 |
