#!/usr/bin/env Rscript
# R reference values for the v0.12.0 multinomial logistic regression
# (`MultinomialLogistic`, `ps.multinomial_logistic*`). Upstream anofox-regression
# v0.12.2 validates its multinomial solver against scikit-learn only
# (tests/issue307_multinomial_logistic.rs), so the unpenalized fit (C = inf) is
# checked here against nnet::multinom, whose maximum-likelihood class probabilities
# and log-likelihood it must reproduce (the softmax coefficients themselves are only
# identified up to a per-feature shift, so they are not compared). Read by
# tests/test_model_families_v012.py.
#
# Run from the repository root (R 4.6, nnet 7.3, MASS 7.3):
#   Rscript tests/fixtures/multinomial_v012_reference.R \
#       > tests/fixtures/multinomial_v012_reference.csv
# then update the sha256 pin of the CSV in the Python test.
#
# Output: long CSV `case,field,index,value` (layout of survival_v011_reference.R).
# `index` is the 0-based position within a vector; matrices are row-major. Values
# are printed with 17 significant digits. Inputs are emitted as `in_*` fields.
#
# Cases (MASS::housing, 72 rows: satisfaction Sat ~ Infl + Type + Cont, the
# classic multinom example; the predictors are the 6 treatment-coded dummy columns
# of model.matrix(~ Infl + Type + Cont), emitted as in_x, row-major n x 6):
#   housing3  Sat with 3 classes. `in_y` is the R factor code 0..2 (Low, Medium,
#             High); `in_y_alpha` the code in alphabetical label order (High, Low,
#             Medium), which is how a String outcome is coded. Fitted unweighted
#             (`prob`, `loglik`) and with the case weights w = Freq (`prob_w`,
#             `loglik_w`). `prob` columns are in R's factor order.
#   housing2  the Low / High rows only (2 classes): the binary parameterisation
#             (one coefficient row), weighted by Freq.

suppressPackageStartupMessages({
  library(nnet)
  library(MASS)
})

cat("case,field,index,value\n")
emit <- function(case, field, v) {
  v <- as.numeric(v)
  s <- ifelse(is.na(v) & !is.nan(v), "NA",
       ifelse(is.nan(v), "NaN",
       ifelse(is.infinite(v), ifelse(v > 0, "Inf", "-Inf"), sprintf("%.17g", v))))
  cat(sprintf("%s,%s,%d,%s\n", case, field, seq_along(v) - 1L, s), sep = "")
}
fit_mn <- function(X, y, w = NULL) {
  d <- data.frame(y = y, X)
  multinom(y ~ ., data = d, weights = w,
           maxit = 10000, reltol = 1e-16, abstol = 1e-300, trace = FALSE)
}
probs <- function(f) {
  p <- fitted(f)
  if (is.null(dim(p)) || ncol(p) == 1) p <- cbind(1 - p, p)  # two classes
  as.vector(t(p))
}

h <- housing
X <- model.matrix(~ Infl + Type + Cont, data = h)[, -1]
emit("housing3", "in_x", as.vector(t(X)))
emit("housing3", "in_y", as.integer(h$Sat) - 1L)
emit("housing3", "in_y_alpha", match(as.character(h$Sat), sort(levels(h$Sat))) - 1L)
emit("housing3", "in_w", h$Freq)
f <- fit_mn(X, h$Sat)
emit("housing3", "prob", probs(f))
emit("housing3", "loglik", as.numeric(logLik(f)))
fw <- fit_mn(X, h$Sat, h$Freq)
emit("housing3", "prob_w", probs(fw))
emit("housing3", "loglik_w", as.numeric(logLik(fw)))

keep <- h$Sat != "Medium"
h2 <- droplevels(h[keep, ])
X2 <- X[keep, ]
emit("housing2", "in_x", as.vector(t(X2)))
emit("housing2", "in_y", as.integer(h2$Sat) - 1L)
emit("housing2", "in_w", h2$Freq)
f2 <- fit_mn(X2, h2$Sat, h2$Freq)
emit("housing2", "prob", probs(f2))
emit("housing2", "loglik", as.numeric(logLik(f2)))
