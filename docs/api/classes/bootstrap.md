# Bootstrap Classes

Bootstrap resampling methods for time series and dependent data.

## StationaryBootstrap

Stationary bootstrap with random block lengths (Politis & Romano, 1994).

```python
from polars_statistics import StationaryBootstrap

bootstrap = StationaryBootstrap(
    expected_block_length: float = 5.0,
    seed: int | None = None,
)

samples = bootstrap.samples(data, n_samples=1000)
```

Block lengths are drawn from a geometric distribution with mean `expected_block_length`.

---

## CircularBlockBootstrap

Circular block bootstrap with fixed block length.

```python
from polars_statistics import CircularBlockBootstrap

bootstrap = CircularBlockBootstrap(
    block_length: int = 10,
    seed: int | None = None,
)

samples = bootstrap.samples(data, n_samples=1000)
```

---

## MovingBlockBootstrap

Moving (non-circular) block bootstrap with fixed block length (Kuensch, 1989). New in 0.10.0.

```python
from polars_statistics import MovingBlockBootstrap

bootstrap = MovingBlockBootstrap(
    block_length: int,
    seed: int | None = None,
)

sample = bootstrap.sample(data)                     # one resample, same length as data
samples = bootstrap.samples(data, n_samples=1000)   # shape (1000, len(data))
```

Each block starts uniformly at one of the `n - block_length + 1` positions that keep it inside
the series (no wrap-around, unlike `CircularBlockBootstrap`); `ceil(length / block_length)`
blocks are concatenated and truncated. This is the scheme of R's `MCS::MCSprocedure` and of
`ps.model_confidence_set(bootstrap_method="moving_block")`. A block length of 1 is the IID
bootstrap.

---

## Bootstrap indices: `sample_indices`

New in 0.11.0. All three classes have

```python
bootstrap.sample_indices(n: int, length: int | None = None) -> np.ndarray  # int64
```

which returns the resampled positions instead of the resampled values: `length` (default `n`)
indices in `[0, n)`, drawn with the class's block scheme. Use them to resample several aligned
arrays (or DataFrame rows) with the same blocks, e.g. `df[idx]`.

| Class | Index structure |
|-------|-----------------|
| `StationaryBootstrap` | after each index, with probability `1 / expected_block_length` a new uniform start, else the next index (wrapping from `n - 1` to 0) |
| `CircularBlockBootstrap` | blocks of `block_length` consecutive indices from a uniform start, wrapping modulo `n`; the last block is truncated |
| `MovingBlockBootstrap` | blocks of `min(block_length, n)` consecutive indices that start in `[0, n - block_length]` and never wrap; the last block is truncated |

`sample_indices` draws from the same random stream as `sample` / `samples`: each call advances
it (repeated calls give new indices), and two objects with the same seed give
`a.sample(data, length) == data[b.sample_indices(len(data), length)]`. `n == 0` or
`length == 0` gives an empty array.

```python
import numpy as np
import polars as pl
from polars_statistics import MovingBlockBootstrap

df = pl.DataFrame({"y": np.random.randn(60), "x": np.random.randn(60)})
mbb = MovingBlockBootstrap(block_length=5, seed=1)
idx = mbb.sample_indices(df.height)       # 60 positions, 12 blocks of 5
resampled = df[idx]                       # rows of y and x stay paired
```

**Validation:** the bootstrap standard error of the mean computed from 20000 index draws
matches the exact moving- and circular-block values (R, checked against
`boot::tsboot(sim = "fixed", endcorr = FALSE / TRUE)`) and the stationary `boot::tsboot(sim =
"geom")` values within 3 %.

---

## Example

```python
import numpy as np
from polars_statistics import StationaryBootstrap

# Time series data
np.random.seed(42)
data = np.cumsum(np.random.randn(100))  # Random walk

# Generate bootstrap samples
bootstrap = StationaryBootstrap(expected_block_length=5.0, seed=42)
samples = bootstrap.samples(data, n_samples=1000)

# Compute bootstrap confidence interval for mean
means = [s.mean() for s in samples]
ci_lower = np.percentile(means, 2.5)
ci_upper = np.percentile(means, 97.5)
print(f"95% CI for mean: [{ci_lower:.2f}, {ci_upper:.2f}]")
```

---

## Choosing Block Length

| Data Characteristics | Recommendation |
|---------------------|----------------|
| Low autocorrelation | Shorter blocks (3-5) |
| High autocorrelation | Longer blocks (10-20) |
| Seasonal patterns | Block length >= season length |

---

## See Also

- [TOST Bootstrap](../tests/tost.md#tost_bootstrap) - Bootstrap equivalence test
- [Forecast Tests](../tests/forecast.md) - Tests using block bootstrap
- [Bootstrap CIs](../tests/effect-sizes.md#bootstrap_mean_ci) - `bootstrap_mean_ci` / `bootstrap_ci` with `method=` (iid, stationary, circular, moving block)
