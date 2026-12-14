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
