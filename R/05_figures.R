# Figures from the cluster results. Colours: validated categorical slots (blue, orange, aqua, yellow).
suppressPackageStartupMessages({ library(data.table); library(ggplot2) })
args <- commandArgs(FALSE); here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
root <- normalizePath(file.path(here, "..")); fig <- file.path(root, "figures"); dir.create(fig, showWarnings = FALSE)
ag <- fread(file.path(root, "results", "agreement.csv")); tab <- fread(file.path(root, "results", "mc_summary.csv"))
cal <- fread(file.path(root, "results", "calibration_bins.csv")); sim <- fread(file.path(root, "results", "simulation.csv"))
best <- ag[task == "outcome"][which.max(kappa), judge]
EST <- c(solved_rate = "Share of dialogues solved", telling_share = "Share of teacher moves that are telling",
         long_short_gap = "Solved rate: long minus short dialogues")
COL <- c("classical" = "#257de0", "PPI++" = "#f47230", "forest-CF" = "#00b894", "active forest" = "#f2a600")
th <- theme_minimal(base_size = 10) + theme(panel.grid.minor = element_blank(), panel.grid.major = element_line(colour = "#e6e6e6"),
  axis.text = element_text(colour = "#6b6b6b"), plot.title = element_text(size = 10, hjust = 0), strip.text = element_text(hjust = 0),
  legend.position = "bottom", legend.title = element_blank())
save <- function(p, name, w, h) { ggsave(file.path(fig, paste0(name, ".png")), p, width = w, height = h, dpi = 200, bg = "white")
                                  ggsave(file.path(fig, paste0(name, ".pdf")), p, width = w, height = h) }
main <- tab[(method %in% c("classical", "forest-CF", "active forest")) | (method == "PPI++" & judge == best)]
main[, method := factor(method, names(COL))]; main[, est_lab := factor(EST[estimand], EST)]
labs_m <- c("classical" = "human labels only", "PPI++" = paste0("PPI++ (", best, ")"), "forest-CF" = "forest, all judges", "active forest" = "active labeling + forest")

# Fig 1: judge calibration
cal[, task_lab := ifelse(task == "outcome", "Dialogue outcome: P(solved)", "Teacher move: P(telling)")]
p1 <- ggplot(cal, aes(p, y, colour = judge)) + geom_abline(linetype = 2, colour = "#6b6b6b") + geom_line(linewidth = 0.7) +
  geom_point(size = 1.8) + facet_wrap(~task_lab) + coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  scale_colour_manual(values = c("#257de0", "#f47230", "#00b894", "#f2a600")) +
  labs(x = "Judge probability (bin mean)", y = "Teachers' share (bin mean)") + th
save(p1, "fig1_calibration", 8, 4.4)

# Fig 2: coverage of 95% intervals
p2 <- ggplot(main, aes(n, coverage, colour = method)) + geom_hline(yintercept = 0.95, linetype = 2, colour = "#6b6b6b") +
  geom_errorbar(aes(ymin = coverage - 1.96 * coverage_mc_se, ymax = pmin(1, coverage + 1.96 * coverage_mc_se)), width = 0, alpha = 0.6) +
  geom_line(linewidth = 0.7) + geom_point(size = 1.8) + facet_wrap(~est_lab) +
  scale_x_log10(breaks = c(50, 100, 200, 400)) + scale_colour_manual(values = COL, labels = labs_m) +
  labs(x = "Human-labeled dialogues (n)", y = "Coverage of 95% interval") + th
save(p2, "fig2_coverage", 10, 3.9)

# Fig 3: interval width relative to human labels only
p3 <- ggplot(main[method != "classical"], aes(n, width_ratio, colour = method)) + geom_hline(yintercept = 1, linetype = 2, colour = "#6b6b6b") +
  geom_line(linewidth = 0.7) + geom_point(size = 1.8) + facet_wrap(~est_lab) +
  scale_x_log10(breaks = c(50, 100, 200, 400)) + scale_colour_manual(values = COL, labels = labs_m) +
  labs(x = "Human-labeled dialogues (n)", y = "Median interval width / human-only width") + th
save(p3, "fig3_width", 10, 3.9)

# Fig 4: human labels saved at n = 200, every method
d4 <- tab[n == 200 & method != "classical" & !grepl("bet", method)]
d4[, lab := ifelse(judge %in% c("-", "all judges"), method, paste0(method, ", ", judge))]
d4[, est_lab := factor(EST[estimand], EST)]
p4 <- ggplot(d4, aes(reorder(lab, labels_saved_pct), labels_saved_pct)) + geom_hline(yintercept = 0, colour = "#6b6b6b") +
  geom_col(fill = "#257de0", width = 0.7) + coord_flip() + facet_wrap(~est_lab) +
  labs(x = NULL, y = "Human labels saved at n = 200 (%)") + th
save(p4, "fig4_labels_saved", 10, 5)

# Fig 5: simulation
s5 <- sim[judge_bias == 0 & method %in% c("PPI", "PPI++")]
s5[, n_lab := paste0("n = ", n)]
p5 <- ggplot(s5, aes(judge_auc, width_vs_classical, colour = method)) + geom_hline(yintercept = 1, linetype = 2, colour = "#6b6b6b") +
  geom_line(linewidth = 0.7) + geom_point(size = 1.8) + facet_wrap(~n_lab) +
  scale_colour_manual(values = c(PPI = "#f47230", `PPI++` = "#00b894")) +
  labs(x = "Judge quality (AUC against human label)", y = "Interval width / human-only width") + th
save(p5, "fig5_simulation", 8, 3.9)
writeLines(paste("best judge (outcome kappa):", best), file.path(fig, "numbers.txt"))
cat("figures written; best judge:", best, "\n")
