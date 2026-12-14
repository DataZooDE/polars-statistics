#!/usr/bin/env Rscript
# R reference values for the v0.11.0 categorical and modern-test gaps (Phase 26,
# part 2) where the upstream anofox-statistics v0.10.1 fixtures have none. Read by
# tests/test_stats_gaps_v011_categorical_modern.py.
#
# Run from the repository root (R 4.6; needs the `psych` package):
#   Rscript tests/fixtures/stats_gaps_v011_categorical_modern_reference.R \
#       > tests/fixtures/stats_gaps_v011_categorical_modern_reference.csv
# then update the sha256 pin of the CSV in the Python test.
#
# Output: long CSV `case,field,index,value` (same layout as
# stats_gaps_v011_reference.R). `index` is the 0-based position within a vector
# (row-major `i * ncol + j` for matrices). Values are printed with 17 significant
# digits. Inputs are deterministic and emitted as `in_*` fields, so the Python test
# reads them from the CSV.

suppressPackageStartupMessages(library(psych))

cat("case,field,index,value\n")
emit <- function(case, field, v) {
  v <- as.numeric(v)
  s <- ifelse(is.na(v) & !is.nan(v), "NA",
       ifelse(is.nan(v), "NaN",
       ifelse(is.infinite(v), ifelse(v > 0, "Inf", "-Inf"), sprintf("%.17g", v))))
  cat(sprintf("%s,%s,%d,%s\n", case, field, seq_along(v) - 1L, s), sep = "")
}
rowmajor <- function(m) as.numeric(t(m))

# ===========================================================================
# categorical: chisq_test expected / residuals  (stats::chisq.test)
# ===========================================================================
tables <- list(
  t2 = matrix(c(12, 5, 7, 16), 2, byrow = TRUE),
  t3 = matrix(c(20, 5, 0, 10, 30, 5, 0, 5, 25), 3, byrow = TRUE),
  t24 = matrix(c(15, 22, 9, 30, 25, 11, 14, 8), 2, byrow = TRUE)
)
for (nm in names(tables)) {
  m <- tables[[nm]]
  for (corr in c(FALSE, TRUE)) {
    if (corr && !all(dim(m) == 2)) next
    case <- sprintf("chisq_%s_%s", nm, if (corr) "yates" else "plain")
    r <- suppressWarnings(chisq.test(m, correct = corr))
    emit(case, "in_table", rowmajor(m))
    emit(case, "in_dim", dim(m))
    emit(case, "statistic", r$statistic)
    emit(case, "p_value", r$p.value)
    emit(case, "expected", rowmajor(r$expected))
    emit(case, "residuals", rowmajor(r$residuals))
  }
  # G-test of independence, by hand: G = 2 sum o log(o / e) over o > 0.
  case <- sprintf("gtest_%s", nm)
  e <- suppressWarnings(chisq.test(m))$expected
  g <- 2 * sum(ifelse(m > 0, m * log(m / e), 0))
  df <- (nrow(m) - 1) * (ncol(m) - 1)
  emit(case, "in_table", rowmajor(m))
  emit(case, "in_dim", dim(m))
  emit(case, "statistic", g)
  emit(case, "p_value", pchisq(g, df, lower.tail = FALSE))
  emit(case, "expected", rowmajor(e))
}

# ===========================================================================
# categorical: chisq_goodness_of_fit expected / residuals  (chisq.test(x, p = p))
# ===========================================================================
gof <- list(
  uniform = list(x = c(18, 22, 16, 19, 24, 21), p = rep(1 / 6, 6)),
  custom = list(x = c(30, 50, 20), p = c(0.25, 0.5, 0.25))
)
for (nm in names(gof)) {
  r <- chisq.test(gof[[nm]]$x, p = gof[[nm]]$p)
  case <- sprintf("gof_%s", nm)
  emit(case, "in_x", gof[[nm]]$x)
  emit(case, "in_p", gof[[nm]]$p)
  emit(case, "statistic", r$statistic)
  emit(case, "p_value", r$p.value)
  emit(case, "expected", r$expected)
  emit(case, "residuals", r$residuals)
}

# ===========================================================================
# categorical: cohen_kappa  (psych::cohen.kappa)
# kappa = unweighted kappa; kappa_linear = weighted kappa with linear
# disagreement weights |i - j| (upstream's weights 1 - |i - j| / (k - 1) in
# agreement form); se = sqrt(var.kappa), the Fleiss, Cohen & Everitt (1969)
# large-sample SE (upstream uses a different approximation; see the test).
# ===========================================================================
kappa_tables <- list(
  k2 = matrix(c(30, 10, 5, 55), 2, byrow = TRUE),
  k3 = tables$t3,
  k4 = matrix(c(22, 4, 1, 0, 5, 18, 3, 1, 1, 4, 20, 3, 0, 1, 2, 15), 4, byrow = TRUE)
)
for (nm in names(kappa_tables)) {
  m <- kappa_tables[[nm]]
  k <- nrow(m)
  ck <- suppressWarnings(cohen.kappa(m))
  ckw <- suppressWarnings(cohen.kappa(m, w = abs(outer(1:k, 1:k, "-"))))
  case <- sprintf("kappa_%s", nm)
  emit(case, "in_table", rowmajor(m))
  emit(case, "in_k", k)
  emit(case, "kappa", ck$kappa)
  emit(case, "se", sqrt(ck$var.kappa))
  emit(case, "kappa_linear", ckw$weighted.kappa)
}

# ===========================================================================
# categorical: cramers_v / phi_coefficient / contingency_coef  (by hand from
# chisq.test(correct = FALSE)$statistic)
# ===========================================================================
for (nm in names(tables)) {
  m <- tables[[nm]]
  x2 <- unname(suppressWarnings(chisq.test(m, correct = FALSE))$statistic)
  n <- sum(m)
  case <- sprintf("assoc_%s", nm)
  emit(case, "in_table", rowmajor(m))
  emit(case, "in_dim", dim(m))
  emit(case, "cramers_v", sqrt(x2 / (n * (min(dim(m)) - 1))))
  emit(case, "contingency_coef", sqrt(x2 / (x2 + n)))
  if (all(dim(m) == 2)) {
    emit(case, "phi", (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]) /
           sqrt(prod(rowSums(m)) * prod(colSums(m))))
  }
}

# ===========================================================================
# modern: mmd_test / mmd_test_nd kernels  (unbiased MMD^2 by hand)
# Kernels on rows a, b: gaussian exp(-|a-b|_2^2 / (2 h^2)), laplacian
# exp(-|a-b|_1 / h), linear a.b, polynomial (scale a.b + offset)^degree.
# The median-heuristic bandwidth is max(median(dist(rbind(X, Y))), 0.01).
# ===========================================================================
mmd2 <- function(X, Y, kern) {
  X <- as.matrix(X); Y <- as.matrix(Y)
  m <- nrow(X); n <- nrow(Y)
  kxx <- kern(X, X); kyy <- kern(Y, Y); kxy <- kern(X, Y)
  (sum(kxx) - sum(diag(kxx))) / (m * (m - 1)) +
    (sum(kyy) - sum(diag(kyy))) / (n * (n - 1)) - 2 * sum(kxy) / (m * n)
}
cross_dist <- function(A, B, method) {
  D <- as.matrix(dist(rbind(A, B), method = method))
  D[seq_len(nrow(A)), nrow(A) + seq_len(nrow(B)), drop = FALSE]
}
k_gauss <- function(h) function(A, B) exp(-cross_dist(A, B, "euclidean")^2 / (2 * h^2))
k_lap <- function(h) function(A, B) exp(-cross_dist(A, B, "manhattan") / h)
k_lin <- function(A, B) A %*% t(B)
k_poly <- function(deg, sc, off) function(A, B) (sc * (A %*% t(B)) + off)^deg
median_bw <- function(X, Y) max(median(dist(rbind(as.matrix(X), as.matrix(Y)))), 0.01)

emit_mmd <- function(case, X, Y) {
  bw <- median_bw(X, Y)
  emit(case, "bandwidth_median", bw)
  emit(case, "gaussian_median", mmd2(X, Y, k_gauss(bw)))
  emit(case, "gaussian_h0.7", mmd2(X, Y, k_gauss(0.7)))
  emit(case, "laplacian_median", mmd2(X, Y, k_lap(bw)))
  emit(case, "laplacian_h1.5", mmd2(X, Y, k_lap(1.5)))
  emit(case, "linear", mmd2(X, Y, k_lin))
  emit(case, "polynomial_d2_s1_o1", mmd2(X, Y, k_poly(2, 1, 1)))
  emit(case, "polynomial_d3_s0.5_o2", mmd2(X, Y, k_poly(3, 0.5, 2)))
}

mx <- 1.3 * sin(0.9 * (1:30)); my <- cos(0.7 * (1:24)) + 0.4
emit("mmd1d", "in_x", mx); emit("mmd1d", "in_y", my)
emit_mmd("mmd1d", matrix(mx), matrix(my))

X3 <- cbind(sin(0.5 * (1:20)), cos(0.31 * (1:20)), 0.5 * sin(1.7 * (1:20)))
Y3 <- cbind(sin(0.5 * (1:16)) + 0.6, cos(0.29 * (1:16)), 0.5 * cos(1.3 * (1:16)) - 0.2)
emit("mmd3d", "in_x", rowmajor(X3)); emit("mmd3d", "in_y", rowmajor(Y3))
emit("mmd3d", "in_dim", 3)
emit_mmd("mmd3d", X3, Y3)
