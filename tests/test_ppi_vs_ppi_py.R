# Cross-check: R PPI against the authors' Python package (ppi-python), reference saved in tests/.
args <- commandArgs(FALSE); here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
source(file.path(here, "..", "R", "np_core.R"))
d <- read.csv(file.path(here, "ppi_ref_data.csv")); ref <- jsonlite::fromJSON(file.path(here, "ppi_ref.json"))
n <- ref$n; r <- ppi_mean(d$y[1:n], d$f[1:n], d$f[-(1:n)], lam = 1)
cat(sprintf("R PPI [%.5f, %.5f]   ppi-python [%.5f, %.5f]\n", r["lo"], r["hi"], ref$lo, ref$hi))
stopifnot(abs(r["lo"] - ref$lo) < 1e-3, abs(r["hi"] - ref$hi) < 1e-3)
cat("PPI CROSS-CHECK PASSED\n")
