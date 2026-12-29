# Nonparametric, design-based inference with LLM judges.
#
# Setting: a finite population of M dialogues. Every dialogue has a human label y_i, but y_i is
# seen only for dialogues chosen for labeling (R_i = 1). The analyst chooses who is labeled, so
# each inclusion probability pi_i is KNOWN. Judge scores and covariates are seen for everyone.
#
# Nothing below assumes a model for y. Validity comes from the labeling design alone:
#   - difference estimators (PPI) and their power-tuned version (PPI++);
#   - model-assisted difference estimators whose working predictions come from NONPARAMETRIC
#     learners (isotonic regression, random forests), cross-fitted on the labeled dialogues;
#   - design-based variances (Horvitz-Thompson style), and, for bounded outcomes, a
#     finite-sample confidence interval by betting for sampling WITHOUT replacement that holds at
#     every n, with no normal approximation (Waudby-Smith and Ramdas, 2024, JRSS-B).
# The working predictions only change precision, never validity: a poor learner gives a wide
# interval, not a wrong one.

Z <- qnorm(0.975)

ci <- function(est, se) c(est = est, lo = est - Z * se, hi = est + Z * se)

# ---------------------------------------------------------------- classical and PPI
classical_mean <- function(y, M = Inf) {
  n <- length(y); fpc <- if (is.finite(M)) 1 - n / M else 1
  ci(mean(y), sqrt(fpc * var(y) / n))
}

# PPI / PPI++ for a mean: est = lam * mean(f_unl) + mean(y - lam * f_lab)
ppi_mean <- function(y, f_lab, f_unl, lam = 1, tune = FALSE) {
  n <- length(y); N <- length(f_unl)
  if (tune) {
    lam <- (cov(y, f_lab) / n) / (var(f_unl) / N + var(f_lab) / n)
    lam <- min(max(lam, 0), 1)
  }
  est <- lam * mean(f_unl) + mean(y - lam * f_lab)
  c(ci(est, sqrt(lam^2 * var(f_unl) / N + var(y - lam * f_lab) / n)), lam = lam)
}

# ---------------------------------------------------------------- nonparametric working predictions
iso_fit <- function(x, y) {
  o <- order(x); fit <- isoreg(x[o], y[o])
  xs <- fit$x; ys <- fit$yf
  function(xn) approx(xs, ys, xout = xn, method = "constant", rule = 2, ties = "mean", f = 0)$y
}

forest_fit <- function(W, y, seed) {
  d <- data.frame(y = y, W)
  fit <- ranger::ranger(y ~ ., data = d, num.trees = 200, min.node.size = 10,
                        num.threads = 1, seed = seed)
  function(Wn) predict(fit, data.frame(Wn), num.threads = 1)$predictions
}

# Cross-fitting: labeled dialogues get predictions from a learner that never saw them; unlabeled
# dialogues get the average of the K fold learners (cross-prediction).
cross_fit <- function(W, y, R, learner = c("isotonic", "forest"), K = 5, seed = 100) {
  learner <- match.arg(learner)
  lab <- which(R == 1)
  folds <- split(sample(lab), rep_len(seq_len(K), length(lab)))
  m <- numeric(length(y)); m_unl <- numeric(length(y))
  for (k in seq_len(K)) {
    tr <- setdiff(lab, folds[[k]])
    f <- if (learner == "isotonic") iso_fit(W[tr], y[tr]) else forest_fit(W[tr, , drop = FALSE], y[tr], seed + k)
    pred <- if (learner == "isotonic") f(W) else f(W)
    m[folds[[k]]] <- pred[folds[[k]]]
    m_unl <- m_unl + pred / K
  }
  m[R == 0] <- m_unl[R == 0]
  m
}

# Inclusion probabilities proportional to the judges' uncertainty (Neyman-type allocation),
# mixed half-and-half with uniform so no dialogue is nearly impossible to label; expected budget n.
neyman_pi <- function(score_sd, n, floor_share = 0.5) {
  s <- floor_share * mean(score_sd) + (1 - floor_share) * score_sd
  pi <- numeric(length(s)); free <- rep(TRUE, length(s)); budget <- n
  for (it in 1:20) {
    pi[free] <- budget * s[free] / sum(s[free])
    over <- free & pi >= 1
    if (!any(over)) break
    pi[over] <- 1; free <- free & !over; budget <- n - sum(!free)
  }
  pmin(pmax(pi, 1e-6), 1)
}

# Model-assisted difference estimator of the population mean of y (divided by scale):
# est = [sum_i m_i + sum_{labeled} (y_i - m_i) / pi_i] / M, design-based variance.
da_mean <- function(y, R, pi, m, scale = 1, idx = seq_along(y)) {
  y <- y[idx]; R <- R[idx]; pi <- pi[idx]; m <- m[idx]; M <- length(y)
  e <- ifelse(R == 1, y - m, 0)
  est <- (sum(m) + sum(R * e / pi)) / M
  v <- sum((R * (1 - pi) / pi^2) * e^2) / M^2
  ci(est / scale, sqrt(v) / scale)
}

# Difference of two domain means (e.g. long vs short dialogues): domains are disjoint and
# known for every dialogue, so the two estimates are (nearly) independent under the design.
da_contrast <- function(y, R, pi, m, g) {
  a <- da_mean(y, R, pi, m, idx = which(g == 1)); b <- da_mean(y, R, pi, m, idx = which(g == 0))
  se <- sqrt(((a["hi"] - a["lo"]) / (2 * Z))^2 + ((b["hi"] - b["lo"]) / (2 * Z))^2)
  ci(unname(a["est"] - b["est"]), unname(se))
}

# ---------------------------------------------------------------- finite-sample betting CI
# Confidence interval for the mean of a finite population of size N with values in [a, b],
# from x = the values of n units drawn by simple random sampling WITHOUT replacement, in the
# order drawn. Hedged betting capital (Waudby-Smith and Ramdas, 2024): for each candidate mean
# mu, bet on the next draw being above / below its conditional mean given the draws so far; mu
# is excluded once the capital reaches 1/alpha. Valid for every n; no normal approximation.
betting_wor_ci <- function(x, N, a = 0, b = 1, alpha = 0.05, grid = 2000, cmax = 0.75) {
  x <- (x - a) / (b - a); n <- length(x)
  mu <- seq(0, 1, length.out = grid)
  # predictable variance estimates (using draws before t) and bet sizes
  muh <- numeric(n); sig2 <- numeric(n); sx <- 0; ss <- 0
  for (t in seq_len(n)) {
    sig2[t] <- (0.25 + ss) / t                    # sigma^2_{t-1}
    muh_t <- (0.5 + sx + x[t]) / (t + 1)
    ss <- ss + (x[t] - muh_t)^2; sx <- sx + x[t]
  }
  lam <- sqrt(2 * log(2 / alpha) / (n * sig2))
  s1 <- cumsum(c(0, x))[1:n]
  prev <- s1                                      # sum of earlier draws
  logKp <- logKm <- numeric(grid); maxp <- maxm <- rep(-Inf, grid); dead <- rep(FALSE, grid)
  for (t in seq_len(n)) {
    mt <- (N * mu - prev[t]) / (N - t + 1)       # conditional mean of draw t if the population mean is mu
    dead <- dead | mt < 0 | mt > 1               # mu impossible given the draws so far
    mtc <- pmin(pmax(mt, 1e-9), 1 - 1e-9)
    lp <- pmin(lam[t], cmax / mtc); lm <- pmin(lam[t], cmax / (1 - mtc))
    logKp <- logKp + log1p(lp * (x[t] - mtc)); logKm <- logKm + log1p(-lm * (x[t] - mtc))
    logK <- pmax(log(0.5) + logKp, log(0.5) + logKm)
    maxp <- pmax(maxp, logK)
  }
  keep <- !dead & maxp < log(1 / alpha)
  if (!any(keep)) return(c(lo = NA, hi = NA))
  r <- range(mu[keep])
  c(lo = a + (b - a) * r[1], hi = a + (b - a) * r[2])
}
