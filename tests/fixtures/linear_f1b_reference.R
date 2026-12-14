# R references for the v0.11.0 linear / robust-side options and accessors
# (Phase 27, slice B): WLS fit statistics, Ridge vcov and glmnet lambda
# scaling, elastic-net glmnet scaling and n_nonzero, LARS paths, bounded least
# squares with per-coefficient bounds, Huber IRLS weights, weighted isotonic
# regression, PLS loadings / scores, ALM vcov, generalized VIF terms, BKW
# variance-decomposition proportions, nested F tests by column index and the
# Breusch-Pagan test with custom auxiliary regressors.
#
# Regenerate (R >= 4.3 with MASS, glmnet, lars, bvls, Iso, pls, greybox, car,
# olsrr, lmtest):
#   Rscript tests/fixtures/linear_f1b_reference.R
# Writes tests/fixtures/linear_f1b_reference.csv in long format
# (case, quantity, i, value); `i` is the 0-based element index, and a
# matrix is stored row-major.
#
# Reference package versions used for the committed CSV: R 4.6.1, MASS 7.3-65,
# glmnet 5.2, lars 1.3, bvls 1.4, Iso 0.0-21, pls 2.9.0, greybox 2.0.9,
# car 3.1-5, olsrr 0.7.0, lmtest 0.9-40.

suppressPackageStartupMessages({
  library(MASS)
  library(glmnet)
  library(lars)
  library(bvls)
  library(Iso)
  library(pls)
  library(greybox)
  library(car)
  library(olsrr)
  library(lmtest)
})

out <- list()
put <- function(case, quantity, v) {
  v <- as.numeric(if (is.matrix(v)) t(v) else v)
  if (length(v) == 0) stop("empty: ", case, " ", quantity)
  out[[length(out) + 1]] <<- data.frame(
    case = case, quantity = quantity, i = seq_along(v) - 1L, value = v
  )
}

# ---------------------------------------------------------------- data
set.seed(20261215)
n <- 50
x1 <- round(rnorm(n), 3)
x2 <- round(runif(n, -1, 1), 3)
x3 <- round(0.6 * x1 + rnorm(n, sd = 0.5), 3)
x4 <- round(rnorm(n), 3)
w <- round(runif(n, 0.3, 3), 2)
y <- round(1 + 1.5 * x1 - 0.8 * x2 + 0.4 * x4 + rnorm(n, sd = 0.6 * (1 + abs(x3))), 4)
y_out <- y
y_out[c(5, 17, 33)] <- y_out[c(5, 17, 33)] + c(6, -7, 5)
d <- data.frame(x1, x2, x3, x4, w, y, y_out)
for (nm in names(d)) put("data", nm, d[[nm]])
X <- cbind(x1, x2, x3, x4)

# ---------------------------------------------------------------- WLS
f <- lm(y ~ x1 + x2 + x3, weights = w)
s <- summary(f)
put("wls", "coef", coef(f))
put("wls", "residuals", residuals(f))
put("wls", "fitted", fitted(f))
put("wls", "stats", c(s$r.squared, s$adj.r.squared, s$sigma^2, s$sigma,
                      s$fstatistic[1], pf(s$fstatistic[1], s$fstatistic[2],
                                          s$fstatistic[3], lower.tail = FALSE),
                      AIC(f), BIC(f), as.numeric(logLik(f)), nobs(f)))

# ---------------------------------------------------------------- Ridge
f0 <- lm(y ~ x1 + x2 + x3)
put("ridge0", "vcov", vcov(f0))
# glmnet scaling: ||y - Xb||^2 + n * lambda * ||b||^2 (intercept unpenalised)
lam <- 0.2
Xc <- scale(cbind(x1, x2, x3), scale = FALSE)
b <- solve(crossprod(Xc) + n * lam * diag(3), crossprod(Xc, y - mean(y)))
put("ridge_glmnet", "coef", c(mean(y) - sum(colMeans(cbind(x1, x2, x3)) * b), b))

# ---------------------------------------------------------------- Elastic net / lasso (glmnet)
e <- glmnet(cbind(x1, x2, x3, x4), y, alpha = 0.5, lambda = 0.1, standardize = FALSE,
            control = list(thresh = 1e-20, maxit = 1e7))
put("enet_glmnet", "coef", c(as.numeric(e$a0), as.numeric(e$beta)))
l <- glmnet(cbind(x1, x2, x3, x4), y, alpha = 1, lambda = 0.25, standardize = FALSE,
            control = list(thresh = 1e-20, maxit = 1e7))
put("lasso_glmnet", "coef", c(as.numeric(l$a0), as.numeric(l$beta)))
put("lasso_glmnet", "df", l$df)

# ---------------------------------------------------------------- LARS
active_set <- function(actions) {
  a <- integer(0)
  for (s in unlist(actions)) {
    if (s > 0) a <- c(a, s) else a <- a[a != -s]
  }
  a - 1L
}
for (ty in c("lar", "lasso")) {
  fl <- lars(X, y, type = ty, normalize = FALSE, intercept = TRUE)
  put(paste0("lars_", ty), "beta", fl$beta) # one row per step, step 0 = zeros
  put(paste0("lars_", ty), "lambda", fl$lambda)
  put(paste0("lars_", ty), "active", active_set(fl$actions))
}

# ---------------------------------------------------------------- BLS (per-coefficient bounds)
A <- cbind(1, x1, x2, x3)
bl <- c(-1e6, 0.2, -0.5, -0.1)
bu <- c(1e6, 1.2, 0.5, 0.1)
put("bls", "coef", bvls(A, y, bl = bl, bu = bu)$x)
put("bls_noint", "coef", bvls(cbind(x1, x2, x3), y, bl = c(0, -1e6, 0), bu = c(1, 0, 1e6))$x)

# ---------------------------------------------------------------- Huber IRLS weights
h <- rlm(y_out ~ x1 + x2, psi = psi.huber, k = 1.35, scale.est = "MAD",
         acc = 1e-14, maxit = 500)
put("huber", "coef", coef(h))
put("huber", "weights", h$w)
put("huber", "scale", h$s)

# ---------------------------------------------------------------- Weighted isotonic regression
xi <- sort(round(runif(30, 0, 10), 2))
yi <- round(0.5 * xi + rnorm(30), 3)
wi <- round(runif(30, 0.5, 4), 2)
put("isotonic", "x", xi)
put("isotonic", "y", yi)
put("isotonic", "w", wi)
put("isotonic", "fitted", pava(yi, wi))
put("isotonic", "fitted_dec", -pava(-yi, wi))

# ---------------------------------------------------------------- PLS (SIMPLS)
p <- plsr(y ~ X, ncomp = 2, method = "simpls", scale = FALSE)
put("pls", "weights", unclass(p$projection)) # SIMPLS weights: scores = Xc %*% projection
put("pls", "x_loadings", unclass(p$loadings))
put("pls", "y_loadings", as.numeric(p$Yloadings))
put("pls", "scores", unclass(p$scores))
put("pls", "x_means", p$Xmeans)
put("pls", "y_mean", p$Ymeans)
put("pls", "coef", c(coef(p, ncomp = 2, intercept = TRUE)))

# ---------------------------------------------------------------- ALM vcov (greybox)
tight <- function(...) alm(..., xtol_rel = 1e-14, ftol_rel = 1e-14, maxeval = 1e5)
ypos <- round(exp(0.3 + 0.4 * x1 + rnorm(n, sd = 0.3)), 4)
ycnt <- rpois(n, exp(0.8 + 0.3 * x1))
put("data", "ypos", ypos)
put("data", "ycnt", ycnt)
alm_ref <- function(tag, fit) {
  put(tag, "coef", coef(fit))
  put(tag, "vcov", vcov(fit))
  ci <- confint(fit, level = 0.95) # columns: S.E., 2.5%, 97.5%
  put(tag, "ci_lower", ci[, "2.5%"])
  put(tag, "ci_upper", ci[, "97.5%"])
}
alm_ref("alm_normal", tight(y ~ x1 + x2, data = d, distribution = "dnorm"))
alm_ref("alm_laplace", tight(y ~ x1 + x2, data = d, distribution = "dlaplace"))
alm_ref("alm_poisson", tight(ycnt ~ x1, data = data.frame(ycnt, x1), distribution = "dpois"))
alm_ref("alm_lognormal", tight(ypos ~ x1, data = data.frame(ypos, x1), distribution = "dlnorm"))

# ---------------------------------------------------------------- GVIF terms (car::vif)
g <- factor(rep(c("a", "b", "c"), length.out = n))
gb <- as.numeric(g == "b")
gc <- as.numeric(g == "c")
put("data", "gb", gb)
put("data", "gc", gc)
v <- vif(lm(y ~ x1 + x3 + g))
put("gvif", "gvif", v[, 1])
put("gvif", "df", v[, 2])
put("gvif", "adjusted", v[, 3])

# ---------------------------------------------------------------- BKW (olsrr, mtcars)
m <- mtcars
for (nm in c("mpg", "wt", "hp", "disp", "drat")) put("mtcars", nm, m[[nm]])
ec <- ols_eigen_cindex(lm(mpg ~ wt + hp + disp + drat, data = m))
put("bkw", "eigenvalue", ec[, 1])
put("bkw", "condition_index", ec[, 2])
put("bkw", "proportions", as.matrix(ec[, 3:7])) # row = component, col = coefficient

# ---------------------------------------------------------------- nested F test by index
a <- anova(lm(y ~ x1 + x3), lm(y ~ x1 + x2 + x3 + x4))
put("nested_f", "stats", c(a$F[2], a$Df[2], a$Res.Df[2], a$`Pr(>F)`[2], a$RSS))
a0 <- anova(lm(y ~ 1), lm(y ~ x1 + x2 + x3 + x4))
put("nested_f0", "stats", c(a0$F[2], a0$Df[2], a0$Res.Df[2], a0$`Pr(>F)`[2], a0$RSS))

# ---------------------------------------------------------------- Breusch-Pagan with z
fm <- lm(y ~ x1 + x2)
bp1 <- bptest(fm, varformula = ~ x3)
bp2 <- bptest(fm, varformula = ~ x3 + x4, studentize = FALSE)
put("bp_z", "koenker", c(bp1$statistic, bp1$parameter, bp1$p.value))
put("bp_z", "classic", c(bp2$statistic, bp2$parameter, bp2$p.value))

res <- do.call(rbind, out)
write.csv(res, file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))),
                         "linear_f1b_reference.csv"), row.names = FALSE)
