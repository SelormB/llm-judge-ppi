# Monte Carlo evaluation on the real MathDial labels.
#
# Every dialogue already has a teacher label, so each estimand's true value is known. In each
# replicate we pretend only some dialogues were labeled by humans, let the judges score all of
# them, and check each method's 95% interval against the truth. 1,000 replicates per budget n.
#
# Estimands (all nonparametric: means and a difference of means, no model)
#   solved_rate      share of dialogues solved without the answer being revealed
#   telling_share    share of teacher turns that are "telling" moves (dialogue = sampling unit)
#   long_short_gap   solved rate in longer dialogues (more teacher turns than the median)
#                    minus solved rate in shorter ones
#
# Methods (same expected number n of human labels)
#   classical        human labels only (Wald interval with finite-population correction)
#   classical-bet    human labels only, finite-sample betting interval (solved_rate)
#   PPI / PPI++      one judge's score as the prediction (difference estimator, lambda = 1 / tuned)
#   PPI-bet          PPI with a finite-sample betting interval (solved_rate)
#   isotonic-CF      one judge, calibrated by cross-fitted isotonic regression
#   forest-CF        all judges + dialogue length + session position, cross-fitted random forest
#   active forest    as forest-CF, more labels where the judges are unsure (known probabilities)
#
# Usage: Rscript R/02_monte_carlo.R [reps]
suppressPackageStartupMessages({ library(data.table); library(parallel) })
args <- commandArgs(FALSE); here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
source(file.path(here, "np_core.R"))
root <- normalizePath(file.path(here, ".."))
reps <- as.integer(commandArgs(TRUE)[1]); if (is.na(reps)) reps <- 1000
NS <- c(50, 100, 200, 400)
cores <- as.integer(Sys.getenv("SLURM_NTASKS", unset = max(1, detectCores() - 1)))

# ---------------------------------------------------------------- data
d <- fread(file.path(root, "data", "dialogues.csv"))[!is.na(outcome) & outcome != ""]
mv <- fread(file.path(root, "data", "moves.csv"))
jfiles <- list.files(file.path(root, "results", "judge"), "^outcome_.*\\.csv$")
tags <- sub("^outcome_(.*)\\.csv$", "\\1", jfiles)
tags <- tags[!grepl("limit", tags) & file.exists(file.path(root, "results", "judge", paste0("move_", tags, ".csv")))]
cat("judges:", tags, "\n")

a <- d[, .(dialogue_id, y = as.numeric(outcome == "solved"), turns = n_teacher_turns, scenario)]
b <- mv[, .(t = sum(move == "telling"), size = .N), by = dialogue_id]
for (tg in tags) {
  jo <- fread(file.path(root, "results", "judge", paste0("outcome_", tg, ".csv")))[, .(dialogue_id, p_solved)]
  setnames(jo, "p_solved", paste0("f_", tg)); a <- merge(a, jo, by = "dialogue_id")
  jm <- fread(file.path(root, "results", "judge", paste0("move_", tg, ".csv")))
  g <- jm[, .(f = sum(p_telling), v = sum(p_telling * (1 - p_telling))), by = dialogue_id]
  setnames(g, c("f", "v"), paste0(c("f_", "v_"), tg)); b <- merge(b, g, by = "dialogue_id")
}
setorder(a, dialogue_id); setorder(b, dialogue_id)
a[, long := as.integer(turns > median(turns))]
fa <- paste0("f_", tags)
Wa <- as.matrix(a[, c(fa, "turns", "scenario"), with = FALSE])
Wb <- as.matrix(b[, c(fa, "size"), with = FALSE])
pbar <- rowMeans(as.matrix(a[, ..fa])); sd_a <- sqrt(pbar * (1 - pbar))
sd_b <- sqrt(rowMeans(as.matrix(b[, paste0("v_", tags), with = FALSE])))
Ma <- nrow(a); Mb <- nrow(b); mbar <- mean(b$size)
y <- a$y; tt <- b$t; gl <- a$long

truth <- c(solved_rate = mean(y), telling_share = sum(tt) / sum(b$size),
           long_short_gap = mean(y[gl == 1]) - mean(y[gl == 0]))
naive <- rbindlist(lapply(tags, function(tg) {
  f <- a[[paste0("f_", tg)]]; h <- b[[paste0("f_", tg)]]
  data.table(judge = tg, estimand = names(truth), truth = truth,
             naive = c(mean(f), sum(h) / sum(b$size), mean(f[gl == 1]) - mean(f[gl == 0])))
}))[, naive_bias := naive - truth]
print(naive)

row <- function(est, meth, judge, r, lam = NA, nl = NA)
  list(estimand = est, method = meth, judge = judge, est = unname(r["est"]), lo = unname(r["lo"]),
       hi = unname(r["hi"]), lam = lam, n_labels = nl)

ppi_gap <- function(L, f, tune) {
  U <- setdiff(seq_len(Ma), L); r1 <- ppi_mean(y[L][gl[L] == 1], f[L][gl[L] == 1], f[U][gl[U] == 1], tune = tune)
  r0 <- ppi_mean(y[L][gl[L] == 0], f[L][gl[L] == 0], f[U][gl[U] == 0], tune = tune)
  se <- sqrt(((r1["hi"] - r1["lo"]) / (2 * Z))^2 + ((r0["hi"] - r0["lo"]) / (2 * Z))^2)
  ci(unname(r1["est"] - r0["est"]), unname(se))
}

one_rep <- function(n, r) {
  seed <- 100 + 100000 * match(n, NS) + r; set.seed(seed)
  out <- list()
  # ---------------- dialogue outcome, simple random sample
  L <- sample(Ma, n); U <- setdiff(seq_len(Ma), L); R <- integer(Ma); R[L] <- 1; pi <- rep(n / Ma, Ma)
  out[[length(out) + 1]] <- row("solved_rate", "classical", "-", classical_mean(y[L], Ma), nl = n)
  bt <- betting_wor_ci(y[L], Ma); out[[length(out) + 1]] <- row("solved_rate", "classical-bet", "-", c(est = mean(y[L]), bt), nl = n)
  L1 <- L[gl[L] == 1]; L0 <- L[gl[L] == 0]
  cg <- ci(mean(y[L1]) - mean(y[L0]), sqrt(var(y[L1]) / length(L1) + var(y[L0]) / length(L0)))
  out[[length(out) + 1]] <- row("long_short_gap", "classical", "-", cg, nl = n)
  for (tg in tags) {
    f <- a[[paste0("f_", tg)]]
    for (tn in c(FALSE, TRUE)) {
      p <- ppi_mean(y[L], f[L], f[U], tune = tn); meth <- if (tn) "PPI++" else "PPI"
      out[[length(out) + 1]] <- row("solved_rate", meth, tg, p, lam = unname(p["lam"]), nl = n)
      out[[length(out) + 1]] <- row("long_short_gap", meth, tg, ppi_gap(L, f, tn), nl = n)
    }
    bp <- betting_wor_ci(y[L] - f[L], Ma, a = -1, b = 1) + mean(f)
    out[[length(out) + 1]] <- row("solved_rate", "PPI-bet", tg, c(est = mean(f) + mean(y[L] - f[L]), bp), nl = n)
    m <- cross_fit(f, y, R, "isotonic", seed = seed)
    out[[length(out) + 1]] <- row("solved_rate", "isotonic-CF", tg, da_mean(y, R, pi, m), nl = n)
    out[[length(out) + 1]] <- row("long_short_gap", "isotonic-CF", tg, da_contrast(y, R, pi, m, gl), nl = n)
  }
  m <- cross_fit(Wa, y, R, "forest", seed = seed)
  out[[length(out) + 1]] <- row("solved_rate", "forest-CF", "all judges", da_mean(y, R, pi, m), nl = n)
  out[[length(out) + 1]] <- row("long_short_gap", "forest-CF", "all judges", da_contrast(y, R, pi, m, gl), nl = n)
  # ---------------- dialogue outcome, active labeling
  pa <- neyman_pi(sd_a, n); Ra <- rbinom(Ma, 1, pa)
  if (sum(Ra) >= 15) {
    m <- cross_fit(Wa, y, Ra, "forest", seed = seed + 7)
    out[[length(out) + 1]] <- row("solved_rate", "active forest", "all judges", da_mean(y, Ra, pa, m), nl = sum(Ra))
    out[[length(out) + 1]] <- row("long_short_gap", "active forest", "all judges", da_contrast(y, Ra, pa, m, gl), nl = sum(Ra))
  }
  # ---------------- teacher moves, simple random sample of dialogues
  L <- sample(Mb, n); U <- setdiff(seq_len(Mb), L); R <- integer(Mb); R[L] <- 1; pi <- rep(n / Mb, Mb)
  out[[length(out) + 1]] <- row("telling_share", "classical", "-", classical_mean(tt[L], Mb) / mbar, nl = n)
  for (tg in tags) {
    h <- b[[paste0("f_", tg)]]
    for (tn in c(FALSE, TRUE)) {
      p <- ppi_mean(tt[L], h[L], h[U], tune = tn)
      out[[length(out) + 1]] <- row("telling_share", if (tn) "PPI++" else "PPI", tg,
                                    c(p[c("est", "lo", "hi")] / mbar), lam = unname(p["lam"]), nl = n)
    }
    m <- cross_fit(h, tt, R, "isotonic", seed = seed)
    out[[length(out) + 1]] <- row("telling_share", "isotonic-CF", tg, da_mean(tt, R, pi, m, scale = mbar), nl = n)
  }
  m <- cross_fit(Wb, tt, R, "forest", seed = seed)
  out[[length(out) + 1]] <- row("telling_share", "forest-CF", "all judges", da_mean(tt, R, pi, m, scale = mbar), nl = n)
  pb <- neyman_pi(sd_b, n); Rb <- rbinom(Mb, 1, pb)
  if (sum(Rb) >= 15) {
    m <- cross_fit(Wb, tt, Rb, "forest", seed = seed + 7)
    out[[length(out) + 1]] <- row("telling_share", "active forest", "all judges", da_mean(tt, Rb, pb, m, scale = mbar), nl = sum(Rb))
  }
  dt <- rbindlist(out); dt[, `:=`(n = n, rep = r)]; dt
}

t0 <- Sys.time()
raw <- rbindlist(lapply(NS, function(n) {
  x <- rbindlist(mclapply(seq_len(reps), function(r) one_rep(n, r), mc.cores = cores))
  cat(sprintf("n = %d done (%.1f min)\n", n, as.numeric(difftime(Sys.time(), t0, units = "mins")))); x
}))
raw[, truth := truth[estimand]]
raw[, `:=`(covered = lo <= truth & truth <= hi, width = hi - lo, err = est - truth)]
fwrite(raw, file.path(root, "results", "mc_raw.csv.gz"))

tab <- raw[, .(reps = .N, coverage = mean(covered, na.rm = TRUE), median_width = median(width, na.rm = TRUE),
               bias = mean(err), rmse = sqrt(mean(err^2)), mean_lambda = mean(lam, na.rm = TRUE),
               mean_labels = mean(n_labels)), by = .(estimand, method, judge, n)]
tab[, coverage_mc_se := sqrt(coverage * (1 - coverage) / reps)]
cw <- tab[method == "classical", .(estimand, n, w_classical = median_width)]
tab <- merge(tab, cw, by = c("estimand", "n"))
tab[, width_ratio := median_width / w_classical]
tab[, effective_n := n / width_ratio^2]                       # human labels needed alone for the same width
tab[, labels_saved_pct := 100 * (1 - n / effective_n)]
setorder(tab, estimand, n, method, judge)
fwrite(tab, file.path(root, "results", "mc_summary.csv"))
fwrite(naive, file.path(root, "results", "truth_and_naive.csv"))
print(tab[n == 200, .(estimand, method, judge, coverage, median_width, bias, labels_saved_pct)], digits = 3)
