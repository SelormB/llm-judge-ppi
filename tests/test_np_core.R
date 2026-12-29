# Checks of the nonparametric toolkit on synthetic finite populations with a known truth.
args <- commandArgs(FALSE); here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
source(file.path(here, "..", "R", "np_core.R"))
set.seed(100)
M <- 2800; reps <- 600
x <- rnorm(M); y <- rbinom(M, 1, plogis(1 - 0.7 * x))
f1 <- plogis(2.2 * (2 * y - 1) + 0.5 + rnorm(M, 0, 1.5)); f2 <- plogis(1.5 * (2 * y - 1) + rnorm(M, 0, 1.5))
W <- cbind(f1 = f1, f2 = f2, x = x); g <- as.integer(x > median(x))
truth <- mean(y); truth_gap <- mean(y[g == 1]) - mean(y[g == 0])
cover <- function(r, t) r["lo"] <= t & t <= r["hi"]
out <- list()
for (n in c(50, 200)) {
  res <- matrix(NA, reps, 12)
  for (r in seq_len(reps)) {
    set.seed(1000 * n + r)
    L <- sample(M, n); R <- integer(M); R[L] <- 1; pi <- rep(n / M, M)
    a <- classical_mean(y[L], M); b <- betting_wor_ci(y[L], M)
    p <- ppi_mean(y[L], f1[L], f1[-L], tune = TRUE)
    bp <- betting_wor_ci(y[L] - f1[L], M, a = -1, b = 1); bp <- bp + mean(f1)
    m1 <- cross_fit(f1, y, R, "isotonic", seed = r); i1 <- da_mean(y, R, pi, m1)
    mf <- cross_fit(W, y, R, "forest", seed = r); fo <- da_mean(y, R, pi, mf); gp <- da_contrast(y, R, pi, mf, g)
    pa <- neyman_pi(sqrt(f1 * (1 - f1)), n); Ra <- rbinom(M, 1, pa)
    ma <- cross_fit(W, y, Ra, "forest", seed = r); ac <- da_mean(y, Ra, pa, ma)
    res[r, ] <- c(cover(a, truth), cover(b, truth), cover(p, truth), cover(bp, truth), cover(i1, truth),
                  cover(fo, truth), cover(gp, truth_gap), cover(ac, truth),
                  a["hi"] - a["lo"], b["hi"] - b["lo"], fo["hi"] - fo["lo"], ac["hi"] - ac["lo"])
  }
  cat(sprintf("n=%d coverage: classical %.3f | betting %.3f | PPI++ %.3f | betting-PPI %.3f | isotonic %.3f | forest %.3f | forest gap %.3f | active forest %.3f\n",
      n, mean(res[,1]), mean(res[,2]), mean(res[,3]), mean(res[,4]), mean(res[,5]), mean(res[,6]), mean(res[,7]), mean(res[,8])))
  cat(sprintf("       width: classical %.4f | betting %.4f | forest %.4f | active forest %.4f\n",
      mean(res[,9]), mean(res[,10]), mean(res[,11]), mean(res[,12])))
  out[[as.character(n)]] <- res
}
stopifnot(mean(out[["50"]][, 2]) >= 0.94, mean(out[["200"]][, 2]) >= 0.94, mean(out[["50"]][, 4]) >= 0.94)
stopifnot(all(sapply(out, function(r) colMeans(r[, c(1, 3, 5, 6, 7, 8)]) > 0.91)))
cat("NP CORE TESTS PASSED\n")
