# How Few Human Labels? Nonparametric, Design-Based Inference with LLM Judges of Tutoring Dialogues

**Author:** Selorm Buaka, PhD Student, Applied Statistics and Research Methods, University of Northern Colorado ([ORCID 0009-0005-3991-4859](https://orcid.org/0009-0005-3991-4859))
**Compute:** CU Boulder Alpine (RMACC), NVIDIA A100 GPU · **Languages:** R 4.4 (all statistics), Python (running the language models only) · **Seed:** 100
**Status:** complete. Paper: [`llm_judge_final_report.pdf`](llm_judge_final_report.pdf).

## The question

AI tutors are increasingly evaluated by other AI models ("LLM-as-a-judge"), because human grading is slow and expensive. A judge can be biased, and estimates built on its grades can be wrong while looking precise. The project asks:

1. **How well do open language models agree with teachers** when grading tutoring conversations?
2. **How few human labels are needed for valid inference** about tutoring, if the judges are used well, **without assuming any model for the outcome**?

## The statistical idea: nonparametric and design-based

Every conversation has a human label, but it is seen only for the conversations we choose to label, and **we choose them, so each one's labeling probability is known**. All inference rests on that labeling design alone. Nothing is assumed about how labels relate to judge scores: there is no regression model, no likelihood and no distributional form.

- **Estimators.** Difference estimators: the judges' predictions for every conversation, plus a design-weighted correction from the labeled ones. The predictions come from **nonparametric learners**: isotonic regression (a monotone fit of label on one judge's score, with no shape assumed) and random forests (all judges plus dialogue length and session position). Both are **cross-fitted**, so each labeled conversation is corrected by a learner that never saw it (Zrnic and Candès, 2024a). A poor learner only widens the interval; it cannot make it wrong.
- **Active labeling.** Labels can be spent where the judges are unsure (Neyman-type inclusion probabilities, half-mixed with uniform), with weights of 1/π (Zrnic and Candès, 2024b).
- **Intervals.**
  - Design-based (Horvitz–Thompson-type) variances.
  - **Finite-sample betting confidence intervals** for sampling without replacement (Waudby-Smith and Ramdas, 2024). These are valid at every sample size, with no normal approximation.
- **Baselines.** Human labels only, PPI and power-tuned PPI++ (Angelopoulos et al., 2023; Angelopoulos, Duchi and Zrnic, 2023). These are themselves model-free difference estimators.

## Results

**Paper:** [`llm_judge_final_report.pdf`](llm_judge_final_report.pdf) (10 pages). All numbers below are in `results/`.

**1. The judges agree poorly with teachers.** Cohen's kappa ranged from 0.06 to 0.21. Raw judge estimates were badly biased:

| Estimand | Truth | Qwen2.5-1.5B | Phi-3.5-mini | Qwen2.5-7B |
| --- | --- | --- | --- | --- |
| Solved rate | 0.748 | 0.621 | 0.926 | 0.417 |
| Telling share | 0.166 | 0.237 | 0.021 | 0.439 |
| Long–short gap | −0.323 | −0.022 | −0.047 | −0.158 |

Qwen2.5-7B nevertheless *ranks* well (AUC 0.83 for solved, 0.80 for telling); it is just badly calibrated.

**2. With human labels, every method is valid.** Largest absolute bias 0.005. Coverage of 95% intervals was 0.94–0.97 at 100 or more labels and 0.92–0.96 at 50 (human labels alone had 0.926 at 50 too). Betting intervals covered 0.96–0.99 at every budget.

**3. Calibration learned from labels turns a weak judge into savings.** Human labels saved at n = 200 (Qwen2.5-7B for single-judge rows):

| Method | Solved rate | Telling share | Long–short gap |
| --- | --- | --- | --- |
| PPI (raw judge) | −48% | −119% | −38% |
| PPI++ | 8% | 21% | 17% |
| Isotonic-CF | 23% | 23% | 21% |
| Forest-CF, all judges | 35% | 21% | 31% |
| **Active labeling + forest** | **38%** | **25%** | **35%** |

- 200 actively chosen labels gave the precision of 323 human-only labels for the solved rate; 400 gave the precision of 667.
- Plain PPI with the miscalibrated 7B judge was *worse* than human labels alone (intervals 13–61% wider). PPI++ (λ ≈ 0.3) and isotonic recalibration removed the harm.

**4. Guarantees cost width.** Finite-sample betting intervals were 16–43% wider than the normal-approximation intervals.

**Bottom line:** judge an AI grader by how well it ranks, not by how often it agrees, and let a small, well-chosen set of human labels supply the calibration.

## Data

[MathDial](https://github.com/eth-nlped/mathdial) (Macina et al., 2023; CC BY 4.0): 2,861 one-to-one tutoring conversations on multi-step math word problems, between human teachers and a language model playing a 7th-grade student with a typical misconception. Every conversation carries labels the teachers gave themselves:

| Human label | Level | Values | Count |
| --- | --- | --- | --- |
| Outcome | dialogue | solved / solved only after the answer was revealed / not solved | 2,848 labeled |
| Teaching move | teacher turn | focus / probing / telling / generic | 18,541 turns |

The move tags are removed before the judges see the text. Because every unit is labeled, **the true value of each estimand is known**, so every interval can be checked against it.

## Design

**Judges** (Python, the only Python step). Three open instruction-tuned models: Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct and Phi-3.5-mini-instruct. One forward pass per item gives each answer letter's probability. There is no sampling, so results reproduce exactly.

**Estimands** (truth from all human labels; all are means or differences of means):

| Estimand | Meaning |
| --- | --- |
| `solved_rate` | share of dialogues solved without the answer being revealed |
| `telling_share` | share of teacher turns that are "telling" moves (dialogue = sampling unit) |
| `long_short_gap` | solved rate in dialogues with more teacher turns than the median, minus solved rate in shorter ones |

**Methods**, all with the same expected number n of human labels:

| Method | Labels chosen | Predictions | Interval |
| --- | --- | --- | --- |
| classical | at random | none | Wald with finite-population correction |
| classical-bet | at random | none | finite-sample betting |
| PPI / PPI++ | at random | one judge's raw score | Wald |
| PPI-bet | at random | one judge's raw score | finite-sample betting |
| isotonic-CF | at random | one judge, isotonic calibration, cross-fitted | design-based |
| forest-CF | at random | all judges + covariates, random forest, cross-fitted | design-based |
| active forest | where judges are unsure | as forest-CF | design-based, weights 1/π |

**Evaluation (R).** For n = 50, 100, 200 and 400, draw the labeling design 1,000 times and record:

- interval coverage of the known truth, with its Monte Carlo standard error;
- median interval width;
- bias and RMSE;
- **effective sample size**: the human-only n giving the same width, and from it the share of human labels saved.

A synthetic simulation over judge quality and bias shows when plain PPI widens intervals, when PPI++ protects, and what the finite-sample guarantee costs in width.

**Agreement (R).** Accuracy, Cohen's kappa, confusion matrices, AUC, Brier score, calibration and prevalence bias for each judge.

## Validation done before any GPU run

| Test | Result |
| --- | --- |
| `tests/test_ppi_vs_ppi_py.R`: R PPI against the authors' Python package `ppi-python` | interval endpoints agree to 1e-4 |
| `tests/test_judge_tiny.py`: tiny random model; probabilities alone vs in a padded batch | largest difference 1e-7 |
| `tests/test_np_core.R`: synthetic population, 600 replicates at n = 50 and 200 | betting intervals: coverage 0.96–1.00 at both n; forest and isotonic: 0.92 at n = 50, 0.94 at n = 200; forest interval 39% of human-only width at n = 200 |
| Full pipeline on mock judges (testing only, not results) | runs end to end |

The design-based (normal-approximation) intervals undercover slightly at n = 50. That is why the finite-sample betting intervals are included: they hold at every n, at the cost of width. The real-data Monte Carlo reports both at every n.

## Repository

| Path | What it does |
| --- | --- |
| `py/00_prepare.py` | builds `data/dialogues.csv` and `data/moves.csv` from MathDial, removing move tags |
| `py/01_judge.py` | runs one model on one task and saves class probabilities (GPU) |
| `R/np_core.R` | difference estimators, isotonic and forest cross-fitting, active-labeling probabilities, design-based variances, betting intervals |
| `R/02_monte_carlo.R` | Monte Carlo evaluation on the real labels (parallel over replicates) |
| `R/03_agreement.R` | judge–teacher agreement and calibration |
| `R/04_simulation.R` | synthetic simulation |
| `R/05_figures.R` | figures (ggplot2) |
| `tests/` | the validation tests above |
| `slurm/` | Alpine job scripts, in run order (`02b` and `04` are the test-queue fallback and the finish job) |
| `results/` | judge outputs, Monte Carlo summary and raw replicates, agreement, simulation |
| `figures/` | the five figures (PNG and PDF), made on Alpine |
| `paper/` | LaTeX source of the paper |

## Run it on Alpine

```bash
cd /projects/$USER && git clone https://github.com/SelormB/llm-judge-ppi.git && mkdir -p llm-judge-ppi/logs
sbatch llm-judge-ppi/slurm/00_setup.sh      # one conda env with R and Python; data tables; tests
sbatch llm-judge-ppi/slurm/01_smoke.sh      # 40-item GPU check
sbatch llm-judge-ppi/slurm/02_judge.sh      # 3 models x 2 tasks
sbatch llm-judge-ppi/slurm/03_analysis.sh   # all statistics in R
```

Model weights download to `/projects/$USER/hf_cache` (about 25 GB).

## Limitations

- MathDial's students are a language model playing a student, not real children. The teachers, and their labels, are real.
- The models may have seen MathDial during pretraining. That would make the judges look better, but it cannot break validity: every interval's validity comes from the labeling design, not from the judges.
- Teacher self-labels are themselves noisy. All methods target the teachers' labels.
- Inference is for these 2,848 conversations. Generalising to new problems would need a superpopulation variance accounting for several dialogues sharing a problem (1,111 problems).

## References

- Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., and Zrnic, T. (2023). Prediction-powered inference. *Science*, 382, 669–674. https://arxiv.org/abs/2301.09633
- Angelopoulos, A. N., Duchi, J. C., and Zrnic, T. (2023). PPI++: Efficient prediction-powered inference. arXiv:2311.01453. https://arxiv.org/abs/2311.01453
- Macina, J., et al. (2023). MathDial: A dialogue tutoring dataset with rich pedagogical properties grounded in math reasoning problems. *Findings of EMNLP 2023*, 5602–5621. https://aclanthology.org/2023.findings-emnlp.372/
- Waudby-Smith, I., and Ramdas, A. (2024). Estimating means of bounded random variables by betting. *Journal of the Royal Statistical Society Series B*, 86(1), 1–27. https://doi.org/10.1093/jrsssb/qkad009
- Zrnic, T., and Candès, E. J. (2024a). Cross-prediction-powered inference. *Proceedings of the National Academy of Sciences*, 121(15), e2322083121. https://doi.org/10.1073/pnas.2322083121
- Zrnic, T., and Candès, E. J. (2024b). Active statistical inference. *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235, 62993–63010. https://proceedings.mlr.press/v235/zrnic24a.html
