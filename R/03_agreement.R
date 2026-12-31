# How well does each judge agree with the teachers' own labels?
# Per judge and task: accuracy, Cohen's kappa (judge's most likely class vs teacher label),
# confusion matrix; for the binary targets (solved; telling): AUC, Brier score, expected
# calibration error (10 equal-count bins) and prevalence bias. All nonparametric summaries.
suppressPackageStartupMessages(library(data.table))
args <- commandArgs(FALSE); here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
root <- normalizePath(file.path(here, ".."))
d <- fread(file.path(root, "data", "dialogues.csv")); mv <- fread(file.path(root, "data", "moves.csv"))
mv[, turn := as.integer(turn)]
spec <- list(outcome = list(col = "outcome", labs = c("solved", "revealed", "not_solved"), pos = "solved", key = "dialogue_id", ref = d),
             move = list(col = "move", labs = c("focus", "probing", "telling", "generic"), pos = "telling", key = c("dialogue_id", "turn"), ref = mv))
auc <- function(y, s) { r <- rank(s); n1 <- sum(y); n0 <- length(y) - n1; (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }
rows <- list(); cms <- list(); cals <- list()
for (f in list.files(file.path(root, "results", "judge"), "\\.csv$")) {
  if (grepl("limit", f)) next
  task <- sub("_.*", "", f); tag <- sub("^[a-z]+_(.*)\\.csv$", "\\1", f); s <- spec[[task]]
  j <- fread(file.path(root, "results", "judge", f))
  if ("turn" %in% names(j)) j[, turn := as.integer(turn)]
  x <- merge(s$ref[, c(s$key, s$col), with = FALSE], j, by = s$key)
  x <- x[!is.na(get(s$col)) & get(s$col) != ""]
  P <- as.matrix(x[, paste0("p_", s$labs), with = FALSE]); pred <- s$labs[max.col(P, ties.method = "first")]
  tru <- x[[s$col]]
  cm <- table(factor(tru, s$labs), factor(pred, s$labs)); n <- sum(cm); po <- sum(diag(cm)) / n
  pe <- sum(rowSums(cm) * colSums(cm)) / n^2
  yb <- as.integer(tru == s$pos); p <- x[[paste0("p_", s$pos)]]
  bins <- cut(rank(p, ties.method = "first"), 10, labels = FALSE)
  cal <- data.table(y = yb, p = p, bin = bins)[, .(y = mean(y), p = mean(p), k = .N), by = bin][order(bin)]
  rows[[length(rows) + 1]] <- data.table(judge = tag, task = task, n = n, accuracy = po, kappa = (po - pe) / (1 - pe),
    target = s$pos, auc = auc(yb, p), brier = mean((p - yb)^2), ece = sum(cal$k * abs(cal$y - cal$p)) / sum(cal$k),
    human_prevalence = mean(yb), judge_prevalence = mean(p), prevalence_bias = mean(p) - mean(yb),
    median_letter_mass = median(x$letter_mass), n_truncated = sum(x$truncated))
  cms[[length(cms) + 1]] <- data.table(judge = tag, task = task, as.data.table(cm))[, setnames(.SD, c("V1", "V2"), c("human", "judge"))]
  cals[[length(cals) + 1]] <- cbind(judge = tag, task = task, cal)
}
out <- rbindlist(rows)
fwrite(out, file.path(root, "results", "agreement.csv"))
fwrite(rbindlist(cms), file.path(root, "results", "confusion.csv"))
fwrite(rbindlist(cals), file.path(root, "results", "calibration_bins.csv"))
print(out, digits = 3)
