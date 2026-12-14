#!/usr/bin/env Rscript
# R reference values for the v0.11.0 statistics output-field gaps (Phase 26)
# where the upstream anofox-statistics v0.10.1 fixtures have none. Read by
# tests/test_stats_gaps_v011.py.
#
# Run from the repository root (R 4.6; needs the `car` package):
#   Rscript tests/fixtures/stats_gaps_v011_reference.R \
#       > tests/fixtures/stats_gaps_v011_reference.csv
# then update the sha256 pin of the CSV in tests/test_stats_gaps_v011.py.
#
# Output: long CSV `case,field,index,value`. `index` is the 0-based position
# within a vector (0 for scalars; row-major `i * ncol + j` for matrices).
# Values are printed with 17 significant digits; Inf/-Inf/NaN/NA spelled out.
# Input data are deterministic literal vectors defined below and are also
# emitted (fields prefixed `in_`), so the Python test reads its inputs from the
# CSV instead of repeating them.
#
# Extending: later slices add a section with their own `case` prefix below
# (one section per function group, mirroring the section comments of the
# Python test), regenerate the CSV with the command above and re-pin it.
# Never change existing cases' data, so earlier tests keep passing.

suppressPackageStartupMessages({
  library(car)
})

cat("case,field,index,value\n")
emit <- function(case, field, v) {
  v <- as.numeric(v)
  s <- ifelse(is.na(v) & !is.nan(v), "NA",
       ifelse(is.nan(v), "NaN",
       ifelse(is.infinite(v), ifelse(v > 0, "Inf", "-Inf"), sprintf("%.17g", v))))
  cat(sprintf("%s,%s,%d,%s\n", case, field, seq_along(v) - 1L, s), sep = "")
}

# ===========================================================================
# parametric: ttest_ind / ttest_paired  (stats::t.test)
# Fields: df = parameter, mean_x / mean_y = estimate (paired: mean difference,
# mean_y absent -> NaN), ci_lower / ci_upper = conf.int.
# ===========================================================================
tx <- c(5.1, 4.9, 6.2, 5.8, 6.05, 5.5, 5.3, 6.1, 4.7, 5.9, 6.4, 5.0)
ty <- c(6.5, 7.1, 6.8, 7.4, 6.0, 7.9, 6.6, 7.2, 6.9, 7.05)
tpx <- c(10.2, 9.8, 11.5, 12.1, 8.9, 10.7, 11.0, 9.5, 10.4, 12.6)
tpy <- c(10.9, 10.1, 11.2, 12.9, 9.6, 11.5, 11.3, 10.2, 10.1, 13.4)
emit("ttest", "in_x", tx); emit("ttest", "in_y", ty)
emit("ttest", "in_xp", tpx); emit("ttest", "in_yp", tpy)

emit_t <- function(case, r, paired = FALSE) {
  emit(case, "statistic", r$statistic)
  emit(case, "p_value", r$p.value)
  emit(case, "df", r$parameter)
  emit(case, "mean_x", r$estimate[1])
  emit(case, "mean_y", if (paired) NaN else r$estimate[2])
  emit(case, "ci_lower", r$conf.int[1])
  emit(case, "ci_upper", r$conf.int[2])
}
# case name: ttest_<kind>_<alternative>_<conf_level>_mu<mu>
emit_t("ttest_welch_two-sided_0.95_mu0.3",
       t.test(tx, ty, var.equal = FALSE, mu = 0.3, conf.level = 0.95))
emit_t("ttest_student_less_0.9_mu0",
       t.test(tx, ty, var.equal = TRUE, alternative = "less", conf.level = 0.9))
emit_t("ttest_welch_greater_0.99_mu-1",
       t.test(tx, ty, var.equal = FALSE, alternative = "greater", mu = -1, conf.level = 0.99))
emit_t("ttest_paired_two-sided_0.95_mu0",
       t.test(tpx, tpy, paired = TRUE, conf.level = 0.95), paired = TRUE)
emit_t("ttest_paired_greater_0.9_mu0.2",
       t.test(tpx, tpy, paired = TRUE, alternative = "greater", mu = 0.2, conf.level = 0.9),
       paired = TRUE)

# ===========================================================================
# parametric: yuen_test  (Yuen 1974, by hand as WRS2::yuen, which is not
# installed: g = floor(tr * n), h = n - 2g, trimmed mean = mean(x, trim = tr),
# d = (n - 1) * winvar / (h (h - 1)), t = diff / sqrt(dx + dy),
# df = (dx + dy)^2 / (dx^2 / (hx - 1) + dy^2 / (hy - 1)), two-sided CI
# diff +- qt(1 - alpha / 2, df) sqrt(dx + dy) for every alternative.)
# ===========================================================================
yx <- c(2.1, 3.4, 1.9, 5.6, 2.8, 3.3, 4.1, 2.2, 3.9, 30.0, 2.7, 3.1, 4.4)
yy <- c(4.2, 5.1, 3.8, 6.0, 4.9, 5.5, -12.0, 4.4, 5.8, 6.3, 4.7)
emit("yuen", "in_x", yx); emit("yuen", "in_y", yy)

winvar <- function(x, tr) {
  y <- sort(x); n <- length(x); g <- floor(tr * n)
  if (g > 0) { y[1:g] <- y[g + 1]; y[(n - g + 1):n] <- y[n - g] }
  var(y)
}
yuen_ref <- function(case, x, y, tr, alternative, conf_level) {
  hx <- length(x) - 2 * floor(tr * length(x))
  hy <- length(y) - 2 * floor(tr * length(y))
  dx <- (length(x) - 1) * winvar(x, tr) / (hx * (hx - 1))
  dy <- (length(y) - 1) * winvar(y, tr) / (hy * (hy - 1))
  mx <- mean(x, trim = tr); my <- mean(y, trim = tr)
  diff <- mx - my; se <- sqrt(dx + dy); t <- diff / se
  df <- (dx + dy)^2 / (dx^2 / (hx - 1) + dy^2 / (hy - 1))
  p <- switch(alternative,
              "two-sided" = 2 * pt(abs(t), df, lower.tail = FALSE),
              "less" = pt(t, df),
              "greater" = pt(t, df, lower.tail = FALSE))
  q <- qt(1 - (1 - conf_level) / 2, df)
  emit(case, "statistic", t); emit(case, "p_value", p); emit(case, "df", df)
  emit(case, "diff", diff)
  emit(case, "trimmed_mean_x", mx); emit(case, "trimmed_mean_y", my)
  emit(case, "ci_lower", diff - q * se); emit(case, "ci_upper", diff + q * se)
}
# case name: yuen_<trim>_<alternative>_<conf_level>
yuen_ref("yuen_0.2_two-sided_0.95", yx, yy, 0.2, "two-sided", 0.95)
yuen_ref("yuen_0.1_greater_0.9", yx, yy, 0.1, "greater", 0.9)

# ===========================================================================
# parametric: brown_forsythe  (car::leveneTest(center = median))
# ===========================================================================
bx <- c(3.1, 4.5, 2.2, 5.9, 3.8, 4.1, 6.7, 2.9, 3.3)
by <- c(5.0, 9.8, 1.2, 7.5, 3.9, 11.4, 0.6, 6.2, 8.8, 2.4, 10.1)
emit("bf", "in_x", bx); emit("bf", "in_y", by)
lt <- leveneTest(c(bx, by) ~ factor(rep(c("x", "y"), c(length(bx), length(by)))),
                 center = median)
emit("bf", "statistic", lt$`F value`[1]); emit("bf", "p_value", lt$`Pr(>F)`[1])
emit("bf", "df1", lt$Df[1]); emit("bf", "df2", lt$Df[2])

# ===========================================================================
# parametric: one_way_anova  (stats::aov; group sizes / means via tapply;
# ss_total = sum((y - mean(y))^2) = total SS of the aov table)
# ===========================================================================
oa <- c(4.2, 5.1, 3.8, 4.9, 5.5, 4.4)
ob <- c(6.1, 5.8, 7.2, 6.6, 5.9, 7.0, 6.3, 6.8)
oc <- c(5.0, 4.6, 5.9, 5.3, 4.8)
emit("oneway", "in_a", oa); emit("oneway", "in_b", ob); emit("oneway", "in_c", oc)
ov <- c(oa, ob, oc)
og <- factor(rep(c("a", "b", "c"), c(length(oa), length(ob), length(oc))))
tab <- summary(aov(ov ~ og))[[1]]
emit("oneway_fisher", "statistic", tab$`F value`[1])
emit("oneway_fisher", "p_value", tab$`Pr(>F)`[1])
emit("oneway_fisher", "group_sizes", as.numeric(table(og)))
emit("oneway_fisher", "group_means", tapply(ov, og, mean))
emit("oneway_fisher", "grand_mean", mean(ov))
emit("oneway_fisher", "ss_total", sum(tab$`Sum Sq`))
w <- oneway.test(ov ~ og, var.equal = FALSE)
emit("oneway_welch", "statistic", w$statistic)
emit("oneway_welch", "df_within", w$parameter[2])
emit("oneway_welch", "group_sizes", as.numeric(table(og)))
emit("oneway_welch", "group_means", tapply(ov, og, mean))

# ===========================================================================
# parametric: two_way_anova  (unbalanced 2 x 3 design; car::Anova type III
# with contr.sum for the effect rows; total row = sum((y - mean(y))^2), n - 1;
# cell / marginal means via tapply, levels in sorted-label order)
# ===========================================================================
tw_v <- c(11.2, 10.4, 12.1, 9.8, 13.5, 14.2, 12.9, 15.1, 14.4, 10.9, 11.7,
          16.2, 15.8, 17.1, 12.4, 13.0, 18.3, 17.6, 19.0, 16.9)
tw_a <- c("a1", "a1", "a1", "a1", "a1", "a1", "a1", "a1", "a1", "a1", "a1",
          "a2", "a2", "a2", "a2", "a2", "a2", "a2", "a2", "a2")
tw_b <- c("b1", "b1", "b1", "b2", "b2", "b2", "b3", "b3", "b3", "b1", "b2",
          "b1", "b1", "b2", "b2", "b2", "b3", "b3", "b3", "b3")
emit("twoway", "in_value", tw_v)
emit("twoway", "in_a", as.integer(factor(tw_a)) - 1L)
emit("twoway", "in_b", as.integer(factor(tw_b)) - 1L)
fa <- factor(tw_a); fb <- factor(tw_b)
fit2 <- lm(tw_v ~ fa * fb, contrasts = list(fa = contr.sum, fb = contr.sum))
a3 <- Anova(fit2, type = 3)
emit("twoway", "a_f", a3["fa", "F value"]); emit("twoway", "ab_f", a3["fa:fb", "F value"])
emit("twoway", "levels_a", nlevels(fa)); emit("twoway", "levels_b", nlevels(fb))
emit("twoway", "total_ss", sum((tw_v - mean(tw_v))^2))
emit("twoway", "total_df", length(tw_v) - 1)
emit("twoway", "total_ms", var(tw_v))
emit("twoway", "cell_means", t(tapply(tw_v, list(fa, fb), mean)))  # row-major a x b
emit("twoway", "cell_means_dims", c(nlevels(fa), nlevels(fb)))
emit("twoway", "marginal_means_a", tapply(tw_v, fa, mean))
emit("twoway", "marginal_means_b", tapply(tw_v, fb, mean))

# ===========================================================================
# parametric: repeated_measures_anova  (8 subjects x 4 conditions)
# Subjects row: subject stratum of aov(value ~ cond + Error(subj / cond)).
# Mauchly: W from stats::mauchly.test; chi-square as in stats:::mauchly.test.SSD,
#   z = -nu * rho * log(W), nu = n - 1, p = k - 1,
#   rho = 1 - (2 p^2 + p + 2) / (6 p nu), df = p (p + 1) / 2 - 1.
# Corrections: car::Anova(mlm, idata, idesign) GG / HF epsilons; corrected dfs
#   = eps * (k - 1) and eps * (n - 1)(k - 1), HF epsilon capped at 1 (as the
#   p-value of car / afex).
# Condition / subject means: colMeans / rowMeans (sorted-label order).
# ===========================================================================
rm_y <- matrix(c(
  4.2, 5.1, 6.3, 6.0,
  3.8, 4.9, 5.2, 9.1,
  5.5, 5.4, 7.0, 7.9,
  2.9, 4.4, 4.1, 3.6,
  4.7, 6.2, 6.9, 6.4,
  3.5, 3.9, 5.8, 10.7,
  5.1, 6.6, 6.2, 8.3,
  4.0, 4.3, 5.5, 3.9
), nrow = 8, byrow = TRUE)
n <- nrow(rm_y); k <- ncol(rm_y)
emit("rm", "in_data", t(rm_y))  # row-major subjects x conditions
emit("rm", "dims", c(n, k))
long <- data.frame(value = as.vector(t(rm_y)),
                   subj = factor(rep(sprintf("s%d", 1:n), each = k)),
                   cond = factor(rep(sprintf("c%d", 1:k), n)))
st <- summary(aov(value ~ cond + Error(subj / cond), data = long))
subj_tab <- st[["Error: subj"]][[1]]
within_tab <- st[["Error: subj:cond"]][[1]]
emit("rm", "ws_f", within_tab$`F value`[1])
emit("rm", "subjects_ss", subj_tab$`Sum Sq`[1])
emit("rm", "subjects_df", subj_tab$Df[1])
emit("rm", "subjects_ms", subj_tab$`Mean Sq`[1])
mfit <- lm(rm_y ~ 1)
mt <- mauchly.test(mfit, X = ~1)
p <- k - 1; nu <- n - 1
rho <- 1 - (2 * p^2 + p + 2) / (6 * p * nu)
emit("rm", "mauchly_w", mt$statistic)
emit("rm", "mauchly_p_value", mt$p.value)
emit("rm", "mauchly_chi_square", -nu * rho * log(mt$statistic))
emit("rm", "mauchly_df", p * (p + 1) / 2 - 1)
idata <- data.frame(cond = factor(sprintf("c%d", 1:k)))
adj <- suppressWarnings(
  summary(Anova(mfit, idata = idata, idesign = ~cond), multivariate = FALSE)
)$pval.adjustments
gg <- adj["cond", "GG eps"]; hf <- min(1, adj["cond", "HF eps"])
emit("rm", "gg_epsilon", gg); emit("rm", "hf_epsilon", hf)
emit("rm", "gg_df_num", gg * (k - 1)); emit("rm", "gg_df_den", gg * (n - 1) * (k - 1))
emit("rm", "hf_df_num", hf * (k - 1)); emit("rm", "hf_df_den", hf * (n - 1) * (k - 1))
emit("rm", "condition_means", colMeans(rm_y))
emit("rm", "subject_means", rowMeans(rm_y))
emit("rm", "grand_mean", mean(rm_y))

# ===========================================================================
# correlation: distance_cor  (energy::dcor / energy::dcov definitions by hand;
# `energy` is not installed). Szekely, Rizzo & Bakirov (2007): double-centred
# distance matrices A, B; V-statistics dCov^2 = mean(A * B),
# dVar^2(x) = mean(A * A). energy::dcov(x, y) returns sqrt(dCov^2) (and
# dcov(x, x) = dVar(x)), energy::dcor = sqrt(dCov^2 / sqrt(dVar^2_x dVar^2_y)),
# and the dcor.test / dcov.test statistic is n * dCov^2.
# ===========================================================================
dx <- c(-2.3, -1.7, -1.1, -0.8, -0.35, 0.05, 0.4, 0.9, 1.25, 1.6, 2.1, 2.6, -0.1, 0.7)
dy <- c(5.1, 2.8, 1.5, 0.9, 0.2, 0.1, 0.3, 0.6, 1.8, 2.4, 4.6, 6.9, 0.05, 0.7)
emit("dcor", "in_x", dx); emit("dcor", "in_y", dy)
dcent <- function(v) {
  a <- as.matrix(dist(v))
  a - outer(rowMeans(a), colMeans(a), "+") + mean(a)
}
dA <- dcent(dx); dB <- dcent(dy)
dcov2 <- mean(dA * dB); dvx2 <- mean(dA * dA); dvy2 <- mean(dB * dB)
emit("dcor", "estimate", sqrt(dcov2 / sqrt(dvx2 * dvy2)))
emit("dcor", "statistic", length(dx) * dcov2)
emit("dcor", "dcov", sqrt(dcov2))
emit("dcor", "dvar_x", sqrt(dvx2)); emit("dcor", "dvar_y", sqrt(dvy2))

# ===========================================================================
# tost: one-sided component tests of the 10 TOST expressions
# Fields: lower_statistic / lower_p_value = test of H0: effect <= bound_lower
# (alternative "greater"), upper_* = H0: effect >= bound_upper ("less"),
# df = degrees of freedom (NaN where the test has none). Equivalent R calls
# (`TOSTER` is not installed; TOSTER::t_TOST / wilcox_TOST shift mu the same way):
#   t-tests (one-sample, two-sample Welch / Student, paired): stats::t.test
#     with mu shifted to the bound;
#   Yuen: the Yuen (1974) t on trimmed means as in the yuen section above;
#   correlation: Fisher z (atanh(r) - atanh(bound + rho_null)) * sqrt(n - 3),
#     normal p-values; df = n - 3 as upstream reports it;
#   proportions: Wald z with the unpooled SE of the observed proportion(s);
#   Wilcoxon: stats::wilcox.test(mu = bound, exact = FALSE, correct = TRUE),
#     statistic V (paired) / W (two-sample);
#   bootstrap: not reproducible in R (ChaCha8 RNG), tested for consistency only.
# case name: tost_<function>_<variant>; the parameters are in the Python test.
# ===========================================================================
emit_tost <- function(case, lo, up, df = NaN) {
  emit(case, "lower_statistic", lo$statistic); emit(case, "lower_p_value", lo$p.value)
  emit(case, "upper_statistic", up$statistic); emit(case, "upper_p_value", up$p.value)
  emit(case, "df", df)
}
emit_tost_t <- function(case, lo, up) emit_tost(case, lo, up, lo$parameter)

ox <- c(5.12, 4.87, 5.36, 5.05, 4.71, 5.28, 4.95, 5.44, 4.83, 5.19, 5.02, 4.68, 5.31, 4.99)
emit("tost", "in_ox", ox)
# one-sample, mu = 5, symmetric delta 0.3
emit_tost_t("tost_one_sample_sym",
            t.test(ox, mu = 5 - 0.3, alternative = "greater"),
            t.test(ox, mu = 5 + 0.3, alternative = "less"))
# one-sample, mu = 4.9, raw bounds (-0.1, 0.4)
emit_tost_t("tost_one_sample_raw",
            t.test(ox, mu = 4.9 - 0.1, alternative = "greater"),
            t.test(ox, mu = 4.9 + 0.4, alternative = "less"))

tx2 <- c(10.4, 11.2, 9.8, 10.9, 10.1, 11.5, 10.6, 9.9, 10.8, 11.0, 10.3)
ty2 <- c(10.7, 10.2, 11.9, 9.6, 10.5, 11.3, 12.0, 9.4, 10.0, 11.6, 10.9, 9.8, 11.1)
emit("tost", "in_tx", tx2); emit("tost", "in_ty", ty2)
# two-sample, symmetric delta 0.8, Welch and Student
emit_tost_t("tost_two_sample_welch",
            t.test(tx2, ty2, mu = -0.8, alternative = "greater"),
            t.test(tx2, ty2, mu = 0.8, alternative = "less"))
emit_tost_t("tost_two_sample_pooled",
            t.test(tx2, ty2, mu = -0.8, alternative = "greater", var.equal = TRUE),
            t.test(tx2, ty2, mu = 0.8, alternative = "less", var.equal = TRUE))

px2 <- c(20.1, 19.4, 21.3, 18.8, 20.6, 22.0, 19.9, 20.4, 21.1, 19.2, 20.8, 21.6)
py2 <- c(20.3, 19.1, 21.0, 19.5, 20.2, 21.4, 20.5, 20.1, 21.5, 19.0, 20.0, 21.9)
emit("tost", "in_px", px2); emit("tost", "in_py", py2)
# paired, raw bounds (-0.4, 0.5)
emit_tost_t("tost_paired_raw",
            t.test(px2, py2, paired = TRUE, mu = -0.4, alternative = "greater"),
            t.test(px2, py2, paired = TRUE, mu = 0.5, alternative = "less"))

# correlation (Fisher z)
cx2 <- c(1.2, 2.5, 3.1, 4.8, 5.0, 6.3, 7.7, 8.1, 9.4, 10.2, 11.9, 12.4, 13.8, 14.1,
         15.6, 16.0, 17.5, 18.2, 19.9, 20.3)
cy2 <- c(3.4, 2.2, 5.1, 4.0, 7.3, 5.9, 6.8, 9.9, 8.2, 7.1, 10.5, 9.0, 12.8, 11.1,
         10.2, 13.9, 12.5, 15.0, 13.3, 16.4)
emit("tost", "in_cx", cx2); emit("tost", "in_cy", cy2)
tost_cor_ref <- function(case, r, n, rho0, lo, up) {
  se <- 1 / sqrt(n - 3)
  zl <- (atanh(r) - atanh(lo + rho0)) / se
  zu <- (atanh(r) - atanh(up + rho0)) / se
  emit_tost(case,
            list(statistic = zl, p.value = pnorm(zl, lower.tail = FALSE)),
            list(statistic = zu, p.value = pnorm(zu)),
            n - 3)
}
# pearson, rho_null 0.9, symmetric delta 0.08
tost_cor_ref("tost_correlation_pearson", cor(cx2, cy2), length(cx2), 0.9, -0.08, 0.08)
# spearman, rho_null 0.85, raw bounds (-0.1, 0.12)
tost_cor_ref("tost_correlation_spearman", cor(cx2, cy2, method = "spearman"),
             length(cx2), 0.85, -0.1, 0.12)

# proportions (Wald z, unpooled)
tost_wald <- function(case, est, se, lo, up) {
  zl <- (est - lo) / se; zu <- (est - up) / se
  emit_tost(case,
            list(statistic = zl, p.value = pnorm(zl, lower.tail = FALSE)),
            list(statistic = zu, p.value = pnorm(zu)))
}
# one proportion: 46 / 90, p0 = 0.5, symmetric delta 0.15
tost_wald("tost_prop_one", 46 / 90 - 0.5, sqrt((46 / 90) * (1 - 46 / 90) / 90), -0.15, 0.15)
# two proportions: 52 / 120 vs 47 / 110, raw bounds (-0.12, 0.1)
tp1 <- 52 / 120; tp2 <- 47 / 110
tost_wald("tost_prop_two", tp1 - tp2,
          sqrt(tp1 * (1 - tp1) / 120 + tp2 * (1 - tp2) / 110), -0.12, 0.1)

# Wilcoxon (normal approximation with continuity and tie correction). The data
# and bounds (half-cent two-sample bounds) are chosen so that no shifted
# difference is zero or tied only by rounding.
wx <- c(3.12, 2.87, 3.55, 3.04, 2.66, 3.31, 2.93, 3.48, 2.79, 3.22, 3.01, 2.58, 3.37, 3.15)
wy <- c(3.05, 2.98, 3.41, 3.20, 2.71, 3.12, 3.06, 3.33, 2.95, 3.09, 3.18, 2.69, 3.24, 3.02)
wz <- c(2.91, 3.44, 3.07, 2.62, 3.29, 3.53, 2.84, 3.16, 2.73, 3.38, 3.11)
emit("tost", "in_wx", wx); emit("tost", "in_wy", wy); emit("tost", "in_wz", wz)
emit_tost("tost_wilcoxon_paired",
          wilcox.test(wx, wy, paired = TRUE, mu = -0.1, alternative = "greater",
                      exact = FALSE, correct = TRUE),
          wilcox.test(wx, wy, paired = TRUE, mu = 0.12, alternative = "less",
                      exact = FALSE, correct = TRUE))
emit_tost("tost_wilcoxon_two_sample",
          wilcox.test(wx, wz, mu = -0.215, alternative = "greater",
                      exact = FALSE, correct = TRUE),
          wilcox.test(wx, wz, mu = 0.305, alternative = "less",
                      exact = FALSE, correct = TRUE))

# Yuen TOST on the yuen section's data, trim 0.2, symmetric delta 1.5
yuen_tost_ref <- function(case, x, y, tr, lo, up) {
  hx <- length(x) - 2 * floor(tr * length(x))
  hy <- length(y) - 2 * floor(tr * length(y))
  dx_ <- (length(x) - 1) * winvar(x, tr) / (hx * (hx - 1))
  dy_ <- (length(y) - 1) * winvar(y, tr) / (hy * (hy - 1))
  diff <- mean(x, trim = tr) - mean(y, trim = tr); se <- sqrt(dx_ + dy_)
  df <- (dx_ + dy_)^2 / (dx_^2 / (hx - 1) + dy_^2 / (hy - 1))
  tl <- (diff - lo) / se; tu <- (diff - up) / se
  emit_tost(case,
            list(statistic = tl, p.value = pt(tl, df, lower.tail = FALSE)),
            list(statistic = tu, p.value = pt(tu, df)), df)
}
yuen_tost_ref("tost_yuen", yx, yy, 0.2, -1.5, 1.5)

# ===========================================================================
# bootstrap classes: sample_indices  (exact block-bootstrap variance of the mean)
# The bootstrap indices themselves come from upstream's ChaCha8 RNG, which R
# cannot reproduce, so the reference is the exact bootstrap variance of the
# resampled mean, which the test estimates from many sample_indices draws.
# With n a multiple of the block length k, a resample of length n is b = n / k
# independent blocks whose starts are uniform over the admissible positions,
# so Var*(mean) = (mean(m_s^2) - mean(m_s)^2) / b, m_s = mean of the block
# starting at s. Moving block (Kuensch 1989; boot::tsboot(sim = "fixed",
# endcorr = FALSE)): s in 1..n-k+1, no wrap. Circular block (Politis & Romano
# 1992; tsboot(sim = "fixed") with its default endcorr = TRUE): s in 1..n,
# indices wrap. The tsboot Monte-Carlo SEs (B = 20000, seed 11) are emitted as
# a cross-check of the formula (field mc_se, within about 1 % of se).
# ===========================================================================
suppressPackageStartupMessages(library(boot))
bz <- c(0.42, 0.95, 1.31, 0.88, 0.17, -0.36, -0.81, -0.52, 0.04, 0.63,
        1.12, 1.47, 1.05, 0.39, -0.22, -0.74, -1.08, -0.66, -0.13, 0.51,
        0.97, 1.36, 0.82, 0.26, -0.31, -0.69, -0.95, -0.41, 0.12, 0.58)
emit("boot_idx", "in_x", bz)
block_means <- function(x, k, circular) {
  n <- length(x)
  starts <- if (circular) seq_len(n) else seq_len(n - k + 1)
  vapply(starts, function(s) mean(x[((s - 1 + 0:(k - 1)) %% n) + 1]), 0)
}
for (k in c(3, 5)) {
  for (circ in c(FALSE, TRUE)) {
    m <- block_means(bz, k, circ)
    v <- (mean(m^2) - mean(m)^2) / (length(bz) / k)
    set.seed(11)
    mc <- sd(tsboot(bz, mean, R = 20000, l = k, sim = "fixed", endcorr = circ)$t)
    case <- sprintf("boot_idx_%s_k%d", if (circ) "circular" else "moving", k)
    emit(case, "se", sqrt(v))
    emit(case, "mc_se", mc)
  }
}
