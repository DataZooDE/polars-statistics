# R references for the v0.11.0 GLM-side options and accessors (Phase 27,
# slice A): offsets, binomial prior weights, GLM vcov / residuals, Poisson
# identity / sqrt links, Gamma link powers, negative-binomial extras, Tweedie
# link power, sklearn-style logistic inference, GLMM accessors, AFT residuals
# and PenalizedGLM augment.
#
# Regenerate (R >= 4.3 with MASS, statmod, lme4, survival):
#   Rscript tests/fixtures/glm_f1a_reference.R
# Writes tests/fixtures/glm_f1a_reference.csv in long format
# (case, quantity, i, value); `i` is the 0-based element index, and a
# matrix is stored row-major.
#
# Reference package versions used for the committed CSV: R 4.6, MASS 7.3-65,
# statmod 1.5.2, lme4 2.0.1, survival 3.8-6.

suppressPackageStartupMessages({
  library(MASS)
  library(statmod)
  library(lme4)
  library(survival)
})

out <- list()
put <- function(case, quantity, v) {
  v <- as.numeric(if (is.matrix(v)) t(v) else v)
  out[[length(out) + 1]] <<- data.frame(
    case = case, quantity = quantity, i = seq_along(v) - 1L, value = v
  )
}

ctl <- glm.control(epsilon = 1e-14, maxit = 200)

# ---------------------------------------------------------------- data
set.seed(20261214)
n <- 60
x1 <- round(rnorm(n), 3)
x2 <- round(runif(n, -1, 1), 3)
off <- round(log(runif(n, 0.5, 2)), 4)
w <- round(runif(n, 0.5, 3), 2)
trials <- sample(1:8, n, replace = TRUE)
p <- plogis(-0.3 + 0.8 * x1 - 0.6 * x2 + off)
succ <- rbinom(n, trials, p)
prop <- succ / trials
y_pois <- rpois(n, exp(0.4 + 0.3 * x1 - 0.5 * x2 + off))
y_pos <- rpois(n, 3 + 2 * x2) + 1 # for identity / sqrt Poisson links
y_nb <- rnbinom(n, size = 2, mu = exp(0.5 + 0.4 * x1 - 0.3 * x2 + off))
y_gamma <- round(rgamma(n, shape = 3, rate = 3 / exp(0.6 + 0.4 * x1 - 0.5 * x2 + off)), 4)
y_tw <- y_gamma * rbinom(n, 1, 0.8)
y_bin01 <- rbinom(n, 1, plogis(0.2 + 0.9 * x1 - 0.7 * x2))

new_x1 <- c(-1, -0.25, 0, 0.5, 1.2)
new_x2 <- c(0.5, -0.8, 0, 0.25, -0.1)
new_off <- c(0.1, -0.3, 0, 0.4, -0.2)
nd <- data.frame(x1 = new_x1, x2 = new_x2, off = new_off)

d <- data.frame(x1, x2, off, w, trials, prop, y_pois, y_pos, y_nb, y_gamma, y_tw, y_bin01)
for (nm in names(d)) put("data", nm, d[[nm]])
for (nm in names(nd)) put("newdata", nm, nd[[nm]])

glm_refs <- function(case, fit, link_pred = TRUE) {
  put(case, "coef", coef(fit))
  put(case, "vcov", vcov(fit))
  put(case, "pearson", residuals(fit, type = "pearson"))
  put(case, "deviance_resid", residuals(fit, type = "deviance"))
  put(case, "working", residuals(fit, type = "working"))
  put(case, "pred_mu", predict(fit, newdata = nd, type = "response"))
  if (link_pred) put(case, "pred_eta", predict(fit, newdata = nd, type = "link"))
}

# ------------------------------------------- binomial: weights + offset
for (lk in c("logit", "probit", "cloglog")) {
  f <- glm(prop ~ x1 + x2 + offset(off), family = binomial(link = lk),
           weights = trials, data = d, control = ctl)
  glm_refs(paste0("binomial_", lk), f)
}

# --------------------------------------------- poisson: weights + offset
f <- glm(y_pois ~ x1 + x2 + offset(off), family = poisson, weights = w,
         data = d, control = ctl)
glm_refs("poisson_offset", f)

# ----------------------------------------------- poisson identity / sqrt
for (lk in c("identity", "sqrt")) {
  f <- glm(y_pos ~ x1 + x2, family = poisson(link = lk), data = d,
           control = ctl, start = if (lk == "identity") c(4, 0, 2) else c(2, 0, 0.5))
  stopifnot(f$converged)
  put(paste0("poisson_", lk), "coef", coef(f))
  put(paste0("poisson_", lk), "vcov", vcov(f))
}

# ------------------------------------------------ negative binomial + offset
f <- glm.nb(y_nb ~ x1 + x2 + offset(off), data = d,
            control = glm.control(epsilon = 1e-12, maxit = 200))
glm_refs("negbin_offset", f)
put("negbin_offset", "theta", f$theta)
put("negbin_offset", "overdispersion_ratio", 1 + mean(fitted(f)) / f$theta)

# NB without offset: predict SEs for the `negative_binomial_predict(se=)`
# expression (training rows).
f <- glm.nb(y_nb ~ x1 + x2, data = d, control = glm.control(epsilon = 1e-12, maxit = 200))
pr <- predict(f, type = "response", se.fit = TRUE)
put("negbin_plain", "fit", pr$fit)
put("negbin_plain", "se_fit", pr$se.fit)

# ------------------------------------------------- gamma: weights + offset
f <- glm(y_gamma ~ x1 + x2 + offset(off), family = Gamma(link = "log"),
         weights = w, data = d, control = ctl)
glm_refs("gamma_offset", f)

# gamma with the canonical inverse link (link_power = -1)
f <- glm(y_gamma ~ x1 + x2, family = Gamma(link = "inverse"), data = d,
         control = ctl)
put("gamma_inverse", "coef", coef(f))
put("gamma_inverse", "vcov", vcov(f))

# gamma(log), no offset: the ps.gamma / gamma_summary / gamma_predict expressions
f <- glm(y_gamma ~ x1 + x2, family = Gamma(link = "log"), data = d, control = ctl)
s <- coef(summary(f))
put("gamma_plain", "coef", s[, 1])
put("gamma_plain", "se", s[, 2])
put("gamma_plain", "t", s[, 3])
put("gamma_plain", "p", s[, 4])
pr <- predict(f, type = "response", se.fit = TRUE)
put("gamma_plain", "fit", pr$fit)
put("gamma_plain", "se_fit", pr$se.fit)
put("gamma_plain", "aic", AIC(f))

# ------------------------------------------------ tweedie 1.5, log, offset
f <- glm(y_tw ~ x1 + x2 + offset(off),
         family = tweedie(var.power = 1.5, link.power = 0), weights = w,
         data = d, control = ctl)
glm_refs("tweedie_offset", f)

# tweedie 1.5 with the log link (expression link_power = 0; the default is
# the canonical 1 - var_power)
f <- glm(y_tw ~ x1 + x2, family = tweedie(var.power = 1.5, link.power = 0),
         data = d, control = ctl)
stopifnot(f$converged)
put("tweedie_log", "coef", coef(f))
put("tweedie_log", "se", sqrt(diag(vcov(f))))

# ---------------------------------- sklearn-style logistic, no penalty
f <- glm(y_bin01 ~ x1 + x2, family = binomial, data = d, control = ctl)
s <- coef(summary(f))
put("logreg", "coef", s[, 1])
put("logreg", "se", s[, 2])
put("logreg", "z", s[, 3])
put("logreg", "p", s[, 4])
ci <- confint.default(f, level = 0.9)
put("logreg", "ci90_lower", ci[, 1])
put("logreg", "ci90_upper", ci[, 2])
put("logreg", "vcov", vcov(f))

# ----------------------------- PenalizedGLM augment (Poisson with offset)
f <- glm(y_pois ~ x1 + x2 + offset(off), family = poisson, data = d, control = ctl)
put("augment_poisson", "fitted", fitted(f))
put("augment_poisson", "resid", residuals(f, type = "deviance"))
put("augment_poisson", "rstandard", rstandard(f))
put("augment_poisson", "rstudent", rstudent(f))
put("augment_poisson", "hat", hatvalues(f))
put("augment_poisson", "cooks", cooks.distance(f))

# ------------------------------------------------------------------ GLMM
set.seed(7)
ng <- 15
m <- 8
g <- rep(seq_len(ng) - 1L, each = m)
gx1 <- round(rnorm(ng * m), 3)
gx2 <- round(runif(ng * m, -1, 1), 3)
b <- rnorm(ng, sd = 0.7)
gy_lin <- round(1 + 0.5 * gx1 - 0.8 * gx2 + b[g + 1] + rnorm(ng * m, sd = 0.6), 4)
gy_pois <- rpois(ng * m, exp(0.3 + 0.4 * gx1 - 0.5 * gx2 + 0.5 * b[g + 1]))
gd <- data.frame(g = factor(g), gx1, gx2, gy_lin, gy_pois)
put("glmm_data", "g", g)
put("glmm_data", "x1", gx1)
put("glmm_data", "x2", gx2)
put("glmm_data", "y_lin", gy_lin)
put("glmm_data", "y_pois", gy_pois)

glmm_refs <- function(case, f) {
  put(case, "fixef", fixef(f))
  put(case, "fitted", fitted(f))
  put(case, "fitted_population", predict(f, re.form = NA, type = "response"))
  put(case, "residuals", residuals(f, type = "response"))
  put(case, "pearson", residuals(f, type = "pearson") * if (isLMM(f)) 1 else 1)
  put(case, "df_residual", df.residual(f))
  put(case, "nobs", nobs(f))
  put(case, "n_parameters", attr(logLik(f), "df"))
  put(case, "aic", AIC(f))
  put(case, "bic", BIC(f))
  vc <- as.data.frame(VarCorr(f))
  put(case, "var_random", vc$vcov[1])
  put(case, "sd_random", vc$sdcor[1])
  re <- ranef(f, condVar = TRUE)$g
  se <- sqrt(attr(re, "postVar")[1, 1, ])
  z <- qnorm(0.95)
  put(case, "re_lower90", re[, 1] - z * se)
  put(case, "re_upper90", re[, 1] + z * se)
}

f <- lmer(gy_lin ~ gx1 + gx2 + (1 | g), data = gd, REML = TRUE,
          control = lmerControl(optimizer = "bobyqa"))
glmm_refs("lmm", f)
# lme4's Pearson residuals of an LMM are divided by sigma; the crate's are not.
put("lmm", "sigma", sigma(f))

f <- glmer(gy_pois ~ gx1 + gx2 + (1 | g), data = gd, family = poisson, nAGQ = 0)
glmm_refs("glmm_poisson_nagq0", f)

# ------------------------------------------------------------------- AFT
set.seed(11)
na <- 80
ax1 <- round(rnorm(na), 3)
ax2 <- round(runif(na, -1, 1), 3)
at <- round(rweibull(na, shape = 1.6, scale = exp(1 + 0.4 * ax1 - 0.3 * ax2)), 4)
ac <- round(rexp(na, 0.15), 4)
aev <- as.numeric(at <= ac)
atime <- pmin(at, ac)
put("aft_data", "x1", ax1)
put("aft_data", "x2", ax2)
put("aft_data", "time", atime)
put("aft_data", "event", aev)
f <- survreg(Surv(atime, aev) ~ ax1 + ax2, dist = "weibull",
             control = survreg.control(rel.tolerance = 1e-12, maxiter = 500))
lp <- f$linear.predictors
z <- (log(atime) - lp) / f$scale
put("aft_weibull", "standardized", z)
put("aft_weibull", "cox_snell", -log(1 - psurvreg(atime, lp, f$scale, "weibull")))
fr <- survreg(Surv(atime, aev) ~ ax1 + ax2, dist = "weibull", robust = TRUE,
              control = survreg.control(rel.tolerance = 1e-12, maxiter = 500))
put("aft_weibull", "robust_vcov", fr$var)
put("aft_weibull", "naive_vcov", f$var)

res <- do.call(rbind, out)
write.csv(res, file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))),
                         "glm_f1a_reference.csv"), row.names = FALSE)
