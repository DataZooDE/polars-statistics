#!/usr/bin/env Rscript
# R reference values for the phase-22 regression surface where the
# anofox-regression v0.12.2 fixtures have none:
#   * nested-model F test:  anova(lm(reduced), lm(full)) + summary()$adj.r.squared
#   * ANOVA tables:         anova(lm(...)) (type I), car::Anova(fit, type = 2)
#   * Poisson / Tweedie predict_se: predict.glm(se.fit = TRUE, type = ...)
#   * GLMM (Gaussian):      lmerTest Satterthwaite df, vcov(), ranef(condVar = TRUE)
#   * exact separation:     detectseparation::detect_separation
#
# Run from the repository root:
#   Rscript tests/fixtures/regression_surface_reference.R \
#       > tests/fixtures/regression_surface_reference.csv
#
# Output: long CSV `name,index,value` (0-based index within each vector,
# values printed with 17 significant digits, Inf/-Inf/NaN spelled out).

suppressPackageStartupMessages({
  library(car)
  library(lme4)
  library(lmerTest)
  library(statmod)
  library(detectseparation)
})

cat("name,index,value\n")
emit <- function(name, v) {
  v <- as.numeric(v)
  s <- ifelse(is.nan(v), "NaN",
       ifelse(is.infinite(v), ifelse(v > 0, "Inf", "-Inf"), sprintf("%.17g", v)))
  cat(sprintf("%s,%d,%s\n", name, seq_along(v) - 1L, s), sep = "")
}

# ---------------------------------------------------------------------------
# Nested F test / ANOVA table (12-point data of anofox-regression's
# r_validation_nested_f.rs / generate_anova_table_validation.R)
# ---------------------------------------------------------------------------
x1 <- c(1.2, 2.5, 3.1, 4.8, 5.0, 6.7, 7.3, 8.1, 9.6, 10.2, 11.5, 12.9)
x2 <- c(0.5, -1.2, 2.3, 0.8, -0.4, 1.9, -2.1, 0.3, 1.1, -0.7, 2.6, -1.5)
x3 <- c(3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0, 5.0, 8.0)
y  <- c(2.9, 4.1, 7.8, 8.2, 9.1, 14.0, 10.9, 14.6, 17.9, 17.1, 23.0, 20.4)
x4 <- 2 * x1 - x2
emit("NF_X1", x1); emit("NF_X2", x2); emit("NF_X3", x3); emit("NF_Y", y)

nested <- function(tag, reduced, full) {
  a <- anova(reduced, full)
  emit(paste0(tag, "_F"), a$F[2])
  emit(paste0(tag, "_DF1"), a$Df[2])
  emit(paste0(tag, "_DF2"), a$Res.Df[2])
  emit(paste0(tag, "_P"), a$`Pr(>F)`[2])
  emit(paste0(tag, "_RSS"), c(a$RSS[1], a$RSS[2]))
  adj <- function(m) if (length(coef(m)) == 0 || (length(coef(m)) == 1 && names(coef(m))[1] == "(Intercept)")) 0 else summary(m)$adj.r.squared
  emit(paste0(tag, "_ADJR2"), c(adj(reduced), adj(full)))
}
nested("NF_A", lm(y ~ x1), lm(y ~ x1 + x2 + x3))
nested("NF_B", lm(y ~ 1), lm(y ~ x1 + x2))
nested("NF_C", lm(y ~ x1 + x2), lm(y ~ x1 + x2 + x4 + x3))
nested("NF_D", lm(y ~ 0 + x1), lm(y ~ 0 + x1 + x2 + x3))

table_rows <- function(tag, tab) {
  rows <- rownames(tab) != "Residuals"
  ss <- if ("Sum Sq" %in% names(tab)) tab$`Sum Sq` else tab$`Sum of Sq`
  emit(paste0(tag, "_DF"), tab$Df[rows])
  emit(paste0(tag, "_SS"), ss[rows])
  emit(paste0(tag, "_F"), tab$`F value`[rows])
  emit(paste0(tag, "_P"), tab$`Pr(>F)`[rows])
  emit(paste0(tag, "_RES"), c(tab$Df[!rows], ss[!rows]))
}
f <- lm(y ~ x1 + x2 + x3)
table_rows("AT_I", anova(f))
table_rows("AT_II", Anova(f, type = 2))
f0 <- lm(y ~ 0 + x1 + x2 + x3)
table_rows("AT_I0", anova(f0))
table_rows("AT_II0", Anova(f0, type = 2))
fa <- lm(y ~ x1 + x2 + x4 + x3)
table_rows("AT_IALIAS", anova(fa))  # R drops the aliased x4 row

mt <- mtcars
emit("MT_MPG", mt$mpg); emit("MT_WT", mt$wt); emit("MT_HP", mt$hp)
emit("MT_CYL6", as.numeric(mt$cyl == 6)); emit("MT_CYL8", as.numeric(mt$cyl == 8))
fm <- lm(mpg ~ wt + factor(cyl) + hp, data = mt)
table_rows("AT_MT_I", anova(fm))
table_rows("AT_MT_II", Anova(fm, type = 2))

# ---------------------------------------------------------------------------
# Poisson / Tweedie predict_se (predict.glm), no offset
# ---------------------------------------------------------------------------
set.seed(2222)
n <- 50
gx1 <- round(rnorm(n), 3)
gx2 <- round(runif(n, -1, 1), 3)
mu <- exp(0.4 + 0.5 * gx1 - 0.3 * gx2)
gy_pois <- rpois(n, mu)
gy_tw <- round(ifelse(runif(n) < 0.25, 0, rgamma(n, shape = 2, scale = mu / 2)), 4)
emit("G_X1", gx1); emit("G_X2", gx2); emit("G_Y_POIS", gy_pois); emit("G_Y_TW", gy_tw)
nd <- data.frame(gx1 = c(-1.5, -0.3, 0, 0.7, 2.1), gx2 = c(0.5, -0.8, 0, 0.25, -0.1))
emit("G_NEW_X1", nd$gx1); emit("G_NEW_X2", nd$gx2)
ctl <- glm.control(epsilon = 1e-14, maxit = 200)
glm_pred <- function(tag, m) {
  pl <- predict(m, nd, type = "link", se.fit = TRUE)
  pr <- predict(m, nd, type = "response", se.fit = TRUE)
  z <- qnorm(0.975); li <- family(m)$linkinv
  emit(paste0(tag, "_ETA"), pl$fit); emit(paste0(tag, "_SE_ETA"), pl$se.fit)
  emit(paste0(tag, "_MU"), pr$fit); emit(paste0(tag, "_SE_MU"), pr$se.fit)
  emit(paste0(tag, "_MU_LWR"), li(pl$fit - z * pl$se.fit))
  emit(paste0(tag, "_MU_UPR"), li(pl$fit + z * pl$se.fit))
}
glm_pred("PSE_POIS", glm(gy_pois ~ gx1 + gx2, family = poisson, control = ctl))
glm_pred("PSE_TW", glm(gy_tw ~ gx1 + gx2,
                       family = tweedie(var.power = 1.5, link.power = 0), control = ctl))

# ---------------------------------------------------------------------------
# Gaussian GLMM: lmerTest (REML) Satterthwaite df, vcov, conditional SEs
# ---------------------------------------------------------------------------
set.seed(3333)
ng <- 8; per <- 7
g <- rep(seq_len(ng), each = per)
mx1 <- round(rnorm(ng * per), 3)
mx2 <- round(runif(ng * per), 3)
u <- rnorm(ng, sd = 0.8)[g]
my <- round(1 + 0.6 * mx1 - 0.9 * mx2 + u + rnorm(ng * per, sd = 0.5), 4)
emit("MM_X1", mx1); emit("MM_X2", mx2); emit("MM_G", g - 1); emit("MM_Y", my)
mm <- lmer(my ~ mx1 + mx2 + (1 | g), REML = TRUE,
           control = lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))
s <- summary(mm, ddf = "Satterthwaite")$coefficients
emit("MM_FIXEF", fixef(mm))
emit("MM_SE", s[, "Std. Error"])
emit("MM_DF", s[, "df"])
emit("MM_T", s[, "t value"])
emit("MM_P", s[, "Pr(>|t|)"])
emit("MM_VCOV", t(as.matrix(vcov(mm))))
re <- ranef(mm, condVar = TRUE)
emit("MM_RANEF", re$g[, 1])
emit("MM_RANEF_SE", sqrt(attr(re$g, "postVar")[1, 1, ]))

# ---------------------------------------------------------------------------
# Exact separation (detectseparation, Konis 2007 LP)
# ---------------------------------------------------------------------------
# Separated by x1 + x2 > 0 but by neither column alone.
sx1 <- c(-2.0, -1.0, 0.5, 1.5, -0.5, 2.0, -1.5, 1.0, 0.0, -0.8)
sx2 <- c(1.0, 0.5, -1.0, -2.0, 1.5, -1.0, 2.5, 0.5, 0.8, 0.2)
sy <- as.numeric(sx1 + sx2 > 0)
emit("SEP_X1", sx1); emit("SEP_X2", sx2); emit("SEP_Y", sy)
d <- glm(sy ~ sx1 + sx2, family = binomial, method = "detect_separation")
emit("SEP_OUTCOME", d$outcome)
emit("SEP_COEF", d$coefficients)
# Overlapping classes: no separation.
ny <- c(0, 1, 0, 1, 1, 0, 1, 0, 0, 1)
emit("NOSEP_Y", ny)
d2 <- glm(ny ~ sx1 + sx2, family = binomial, method = "detect_separation")
emit("NOSEP_OUTCOME", d2$outcome)
emit("NOSEP_COEF", d2$coefficients)
