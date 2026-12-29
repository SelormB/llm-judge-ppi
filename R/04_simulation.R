# Synthetic simulation: when does a judge help, and when can it hurt?
# Finite population of M = 2,800 with Y ~ Bernoulli(0.75); judge score f = plogis(a + q(2Y - 1) + noise),
# q = judge quality, a = judge bias toward "yes". n = 50 and 200 labels, 1,000 replicates per cell.
# Expected: plain PPI stays valid but is wider than classical when the judge is poor; PPI++ is
# never meaningfully worse; the betting intervals hold at every n, at the cost of width.
suppressPackageStartupMessages({ library(data.table); library(parallel) })
args <- commandArgs(FALSE); here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
source(file.path(here, "np_core.R")); root <- normalizePath(file.path(here, ".."))
cores <- as.integer(Sys.getenv("SLURM_NTASKS", unset = max(1, detectCores() - 1)))
M <- 2800; reps <- as.integer(commandArgs(TRUE)[1]); if (is.na(reps)) reps <- 1000
grid <- CJ(q = c(0, 0.25, 0.5, 1, 1.5, 2, 3), a = c(0, 1), n = c(50, 200))
res <- rbindlist(mclapply(seq_len(nrow(grid)), function(k) {
  q <- grid$q[k]; a <- grid$a[k]; n <- grid$n[k]
  set.seed(100 + k); y <- rbinom(M, 1, 0.75); f <- plogis(a + q * (2 * y - 1) + rnorm(M)); th <- mean(y)
  auc <- { r <- rank(f); n1 <- sum(y); (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * (M - n1)) }
  out <- replicate(reps, {
    L <- sample(M, n); U <- setdiff(seq_len(M), L)
    rs <- list(classical = classical_mean(y[L], M), PPI = ppi_mean(y[L], f[L], f[U]), `PPI++` = ppi_mean(y[L], f[L], f[U], tune = TRUE),
               `classical-bet` = c(est = mean(y[L]), betting_wor_ci(y[L], M)),
               `PPI-bet` = c(est = 0, betting_wor_ci(y[L] - f[L], M, -1, 1) + mean(f)))
    unlist(lapply(rs, function(r) c(r["lo"] <= th & th <= r["hi"], r["hi"] - r["lo"])))
  })
  m <- rowMeans(out)
  meths <- c("classical", "PPI", "PPI++", "classical-bet", "PPI-bet")
  data.table(quality = q, judge_bias = a, n = n, judge_auc = auc, method = meths,
             coverage = m[seq(1, 10, 2)], mean_width = m[seq(2, 10, 2)])
}, mc.cores = cores))
res[, width_vs_classical := mean_width / mean_width[method == "classical"], by = .(quality, judge_bias, n)]
fwrite(res, file.path(root, "results", "simulation.csv"))
print(res[n == 200 & judge_bias == 0], digits = 3)
