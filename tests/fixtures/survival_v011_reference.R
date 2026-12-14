#!/usr/bin/env Rscript
# R reference values for the v0.11.0 survival expressions (Phase 26, part 3) beyond
# the upstream anofox-statistics v0.10.1 fixture (curves_ts_surv_reference.csv, which
# covers survfit with the three conf types at 0.95 / 0.9 and survdiff). Read by
# tests/test_survival_v011.py.
#
# Run from the repository root (R 4.6, survival 3.8):
#   Rscript tests/fixtures/survival_v011_reference.R \
#       > tests/fixtures/survival_v011_reference.csv
# then update the sha256 pin of the CSV in the Python test.
#
# Output: long CSV `case,field,index,value` (layout of stats_gaps_v011_reference.R).
# `index` is the 0-based position within a vector. Values are printed with 17
# significant digits; R's NA is "NA". Inputs are emitted as `in_*` fields.
#
# Cases:
#   vet            survival::veteran (137 rows, 4 cell types, 2 treatments):
#                  survfit for each conf type at conf.int 0.99 and 0.8, survdiff by
#                  celltype (4 string groups).
#   vet_<trt>      per-treatment survfit (log, 0.95) and survdiff by celltype, for the
#                  group_by / over paths.
#   zero_exp       survdiff where one group is censored before the first event (its
#                  expected count is 0, so it drops out of df).
#   ties           heavy ties of events and censorings at the same times, three
#                  groups: survfit for each conf type at 0.95, survdiff.

suppressPackageStartupMessages(library(survival))

cat("case,field,index,value\n")
emit <- function(case, field, v) {
  v <- as.numeric(v)
  s <- ifelse(is.na(v) & !is.nan(v), "NA",
       ifelse(is.nan(v), "NaN",
       ifelse(is.infinite(v), ifelse(v > 0, "Inf", "-Inf"), sprintf("%.17g", v))))
  cat(sprintf("%s,%s,%d,%s\n", case, field, seq_along(v) - 1L, s), sep = "")
}
emit_km <- function(case, tm, ev, conf_types, levels) {
  for (ct in conf_types) for (cl in levels) {
    f <- survfit(Surv(tm, ev) ~ 1, conf.type = ct, conf.int = cl)
    key <- sprintf("km_%s_%g", ct, cl)
    emit(case, paste0(key, "_time"), f$time)
    emit(case, paste0(key, "_n_risk"), f$n.risk)
    emit(case, paste0(key, "_n_event"), f$n.event)
    emit(case, paste0(key, "_n_censor"), f$n.censor)
    emit(case, paste0(key, "_surv"), f$surv)
    emit(case, paste0(key, "_std_err"), summary(f, censored = TRUE)$std.err)
    emit(case, paste0(key, "_std_err_log"), f$std.err)
    emit(case, paste0(key, "_low"), f$lower)
    emit(case, paste0(key, "_high"), f$upper)
  }
}
emit_lr <- function(case, tm, ev, gr) {
  sd <- survdiff(Surv(tm, ev) ~ gr)
  df <- sum(sd$exp > 0) - 1
  emit(case, "lr_obs", sd$obs)
  emit(case, "lr_exp", sd$exp)
  emit(case, "lr_n", sd$n)
  emit(case, "lr_stat", c(sd$chisq, df, sd$pvalue))
}
ct_all <- c("log", "log-log", "plain")

# --------------------------------------------------------------------- veteran
vet <- survival::veteran
vet_group <- as.character(vet$celltype)
emit("vet", "in_time", vet$time)
emit("vet", "in_event", vet$status)
emit("vet", "in_trt", vet$trt)
# celltype as level codes in sorted-label order: adeno, large, smallcell, squamous.
lv <- sort(unique(vet_group))
emit("vet", "in_group_code", match(vet_group, lv) - 1L)
emit_km("vet", vet$time, vet$status, ct_all, c(0.99, 0.8))
emit_lr("vet", vet$time, vet$status, vet_group)
for (trt in sort(unique(vet$trt))) {
  s <- vet$trt == trt
  case <- sprintf("vet_%d", trt)
  emit_km(case, vet$time[s], vet$status[s], "log", 0.95)
  emit_lr(case, vet$time[s], vet$status[s], vet_group[s])
}

# -------------------------------------------------------------------- zero_exp
zt <- c(0.5, 0.5, 1, 2, 2, 3, 4, 4, 5, 6, 7, 8)
ze <- c(0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0)
zg <- c("c", "c", "a", "b", "a", "b", "a", "b", "a", "b", "a", "b")
emit("zero_exp", "in_time", zt)
emit("zero_exp", "in_event", ze)
emit("zero_exp", "in_group_code", match(zg, sort(unique(zg))) - 1L)
emit_lr("zero_exp", zt, ze, zg)

# ------------------------------------------------------------------------ ties
tt <- c(2, 2, 2, 2, 3, 3, 3, 5, 5, 5, 5, 5, 8, 8, 8, 9, 9, 12, 12, 12, 12, 15, 15, 15)
te <- c(1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1)
tg <- c("x", "y", "z", "x", "y", "z", "x", "y", "z", "x", "y", "z",
        "x", "y", "z", "x", "y", "z", "x", "y", "z", "x", "y", "z")
emit("ties", "in_time", tt)
emit("ties", "in_event", te)
emit("ties", "in_group_code", match(tg, sort(unique(tg))) - 1L)
emit_km("ties", tt, te, ct_all, 0.95)
emit_lr("ties", tt, te, tg)
