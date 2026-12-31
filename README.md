# How Few Human Labels? Nonparametric, Design-Based Inference with LLM Judges of Tutoring Dialogues

**Author:** Selorm Buaka, PhD Student, Applied Statistics and Research Methods, University of Northern Colorado ([ORCID 0009-0005-3991-4859](https://orcid.org/0009-0005-3991-4859))

**Compute:** CU Boulder Alpine (RMACC): NVIDIA L40 and A100 GPUs for the judges, CPU nodes for all statistics · **Languages:** R 4.4 (all statistics), Python (running the language models only) · **Seed:** 100

**Final report:** [`llm_judge_final_report.pdf`](llm_judge_final_report.pdf) (LaTeX source: [`paper/main.tex`](paper/main.tex))

---

## Contents

1. [Summary](#summary)
2. [Research questions](#research-questions)
3. [Main findings](#main-findings)
4. [Data](#data)
5. [Methods](#methods)
6. [Results](#results)
7. [Recommendation](#recommendation)
8. [Limitations](#limitations)
9. [Reproducing the study](#reproducing-the-study)
10. [Repository layout](#repository-layout)
11. [How to cite](#how-to-cite)
12. [References](#references)

---

## Summary

AI systems are increasingly graded by other AI models ("LLM-as-a-judge"), because human grading is slow and expensive. But a judge can be biased in ways its outputs do not reveal. This project asks **how few human labels are needed for valid inference about tutoring when open language models do most of the grading**, without assuming any model for the outcome.

- **Three open LLM judges** (Qwen2.5-1.5B, Phi-3.5-mini, Qwen2.5-7B; about 13 billion parameters in all) scored every conversation and teacher turn of MathDial, a public tutoring corpus where the teachers' own labels make the truth known.
- **Human labels treated as missing by design.** We choose which conversations get human labels, so each one's labeling probability is known, and validity rests on that alone. Estimators: PPI, PPI++, cross-fitted isotonic and random-forest difference estimators, active labeling, and finite-sample betting intervals.
- **A Monte Carlo on the real labels:** 1,000 replicates at each of 50, 100, 200 and 400 human labels, checked against the known truth.

**The judges agreed poorly with teachers (kappa 0.06–0.21), and judge-only estimates were off by up to 33 percentage points. With human labels in the loop every method was valid, but plain PPI with the miscalibrated judge was worse than using human labels alone. Estimators that relearn the judges' calibration from the labels saved 21–41% of human labels: 200 actively chosen labels matched the precision of 323 random ones.**

![Interval width relative to human labels alone](figures/fig3_width.png)

---

## Research questions

1. How well do three open LLM judges agree with teachers' own labels, in accuracy, ranking, calibration and bias?
2. Which estimators give 95% intervals that cover the true value about 95% of the time when only *n* conversations are human-labeled?
3. How many human labels does each valid estimator save, and do combining judges or targeting labels where judges are unsure save more?
4. When does a judge stop helping or start hurting, and what does a finite-sample guarantee cost?

---

## Main findings

1. **The judges are poor graders on their own.** Cohen's kappa against teachers: 0.06 to 0.21. The 7B judge said 42% of conversations were solved when the truth was 75%.
2. **They miss the key pattern.** Teachers' labels show longer conversations were solved 32 points less often; the judges put the gap at 2 to 16 points.
3. **But the 7B judge ranks well.** AUC 0.83 for solved and 0.80 for telling moves. It is badly calibrated, not uninformative.
4. **With human labels, every method is valid.** Largest absolute bias 0.005; coverage of 95% intervals 0.94–0.97 at 100 or more labels, 0.92–0.96 at 50 (human labels alone also had 0.926 at 50).
5. **Plain PPI can backfire.** With the miscalibrated 7B judge, intervals were 13–61% wider than with human labels alone. PPI++ (λ ≈ 0.3) and isotonic recalibration removed the harm.
6. **Active labeling with a forest over all judges saves the most:** 25–41% of human labels at budgets of 200 or more. 200 labels matched the precision of 323 random ones; 400 matched 667.
7. **Guarantees cost width.** Finite-sample betting intervals held at every budget but were 16–43% wider.

---

## Data

[MathDial](https://github.com/eth-nlped/mathdial) (Macina et al., 2023; CC BY 4.0): 2,861 one-to-one tutoring conversations on multi-step math word problems, between human teachers and a language model playing a 7th-grade student with a typical misconception. Every conversation carries labels the teachers gave themselves:

| Human label | Level | Values | Count |
| --- | --- | --- | --- |
| Outcome | dialogue | solved / solved only after the answer was revealed / not solved | 2,848 labeled (74.8% solved) |
| Teaching move | teacher turn | focus / probing / telling / generic | 18,541 turns (16.6% telling) |

The move tags are removed before the judges see the text, so they never see the labels they are scored against.

**Estimands** (truth from all human labels; all are means or differences of means):

| Estimand | Meaning | Truth |
| --- | --- | --- |
| `solved_rate` | share of dialogues solved without the answer being revealed | 0.748 |
| `telling_share` | share of teacher turns that are "telling" moves (dialogue = sampling unit) | 0.166 |
| `long_short_gap` | solved rate in dialogues with more teacher turns than the median, minus that in shorter ones | −0.323 |

---

## Methods

**Judges (Python).** Three open instruction-tuned models: Qwen2.5-1.5B-Instruct (about 1.5B parameters), Phi-3.5-mini-instruct (3.8B) and Qwen2.5-7B-Instruct (7.6B). Each item is one prompt ending "Answer with one letter". One forward pass gives each answer letter's probability, renormalised over the options. There is no sampling, so results reproduce exactly. The models are used frozen; nothing is trained.

**Design-based setup (R).** Every conversation has a human label, but it is seen only if the conversation is chosen for labeling, with a known probability. Nothing is assumed about how labels relate to judge scores: no regression model, no likelihood, no distributional form.

| Method | Labels chosen | Predictions | Interval |
| --- | --- | --- | --- |
| classical | at random | none | Wald with finite-population correction |
| classical-bet | at random | none | finite-sample betting |
| PPI / PPI++ | at random | one judge's raw score (λ = 1 / tuned) | Wald |
| PPI-bet | at random | one judge's raw score | finite-sample betting |
| isotonic-CF | at random | one judge, isotonic calibration, cross-fitted | design-based |
| forest-CF | at random | all judges + covariates, random forest, cross-fitted | design-based |
| active forest | where judges are unsure | as forest-CF | design-based, weights 1/π |

- **Difference estimators:** the predictions for every conversation plus a design-weighted correction from the labeled ones (Horvitz–Thompson). Unbiased whatever the predictions are; a poor predictor only widens the interval.
- **Cross-fitting:** each labeled conversation is corrected by a learner that never saw it (Zrnic and Candès, 2024a).
- **Active labeling:** inclusion probabilities proportional to the judges' uncertainty, half-mixed with uniform (Zrnic and Candès, 2024b).
- **Betting intervals:** valid at every sample size for sampling without replacement, no normal approximation (Waudby-Smith and Ramdas, 2024).

**Evaluation.** For n = 50, 100, 200 and 400, the labeling design is drawn 1,000 times. We record coverage of the known truth (with Monte Carlo standard error), median interval width, bias, RMSE, and the **effective sample size**: the human-only n that gives the same width, and from it the share of human labels saved. A synthetic simulation varies judge quality and bias.

---

## Results

**Judge agreement with teachers:**

| Task | Judge | Kappa | AUC | Judge prevalence | True prevalence |
| --- | --- | --- | --- | --- | --- |
| Outcome (solved) | Qwen2.5-1.5B | 0.093 | 0.632 | 0.621 | 0.748 |
| | Phi-3.5-mini | 0.062 | 0.769 | 0.926 | 0.748 |
| | Qwen2.5-7B | 0.197 | 0.829 | 0.417 | 0.748 |
| Move (telling) | Qwen2.5-1.5B | 0.084 | 0.496 | 0.237 | 0.166 |
| | Phi-3.5-mini | 0.055 | 0.648 | 0.021 | 0.166 |
| | Qwen2.5-7B | 0.208 | 0.801 | 0.439 | 0.166 |

**Judge-only estimates (no human labels):**

| Estimand | Truth | Qwen2.5-1.5B | Phi-3.5-mini | Qwen2.5-7B |
| --- | --- | --- | --- | --- |
| Solved rate | 0.748 | 0.621 | 0.926 | 0.417 |
| Telling share | 0.166 | 0.237 | 0.021 | 0.439 |
| Long–short gap | −0.323 | −0.022 | −0.047 | −0.158 |

**Human labels saved at n = 200** (single-judge rows use Qwen2.5-7B):

| Method | Solved rate | Telling share | Long–short gap |
| --- | --- | --- | --- |
| PPI (raw judge) | −48% | −119% | −38% |
| PPI++ | 8% | 21% | 17% |
| Isotonic-CF | 23% | 23% | 21% |
| Forest-CF, all judges | 35% | 21% | 31% |
| **Active labeling + forest** | **38%** | **25%** | **35%** |
| Betting, human labels only | −59% | – | – |

![Coverage of 95% intervals](figures/fig2_coverage.png)

![Human labels saved at n = 200](figures/fig4_labels_saved.png)

![Judge calibration](figures/fig1_calibration.png)

---

## Recommendation

**Judge an AI grader by how well it ranks, not by how often it agrees, and let a small, well-chosen set of human labels supply the calibration.** Never use raw judge estimates, and avoid plain PPI with an uncalibrated judge. Use an estimator that relearns the judge's scale from the labels (isotonic or forest, cross-fitted), and label where the judges are unsure. With very few labels (around 50), use the finite-sample betting interval.

---

## Limitations

- MathDial's students are a language model playing a student, not real children. The teachers, and their labels, are real.
- Teacher self-labels are themselves noisy. All methods target the teachers' labels, not an unobservable ground truth.
- The judges are small open models and may have seen MathDial in pretraining. That would make them look better, but cannot break validity, which comes from the labeling design, not the judges.
- Inference is for these 2,848 conversations. Generalising to new problems would need a superpopulation variance accounting for several dialogues sharing a problem (1,111 problems).
- The normal-approximation intervals undercover slightly at 50 labels. Extending betting intervals to the cross-fitted and active estimators is the natural next step.

---

## Reproducing the study

On Alpine:

```bash
cd /projects/$USER && git clone https://github.com/SelormB/llm-judge-ppi.git && mkdir -p llm-judge-ppi/logs
sbatch llm-judge-ppi/slurm/00_setup.sh             # one conda env with R and Python; data tables; tests
sbatch llm-judge-ppi/slurm/01_smoke.sh             # 40-item GPU check
sbatch llm-judge-ppi/slurm/02_judge.sh             # 3 models x 2 tasks on L40 GPUs
sbatch llm-judge-ppi/slurm/02b_judge_testqueue.sh  # optional: smaller models on the 1-hour test queue, resubmit until done
sbatch llm-judge-ppi/slurm/03_analysis.sh          # all statistics in R
```

Model weights download to `/projects/$USER/hf_cache` (about 25 GB). Validation run before any GPU job:

| Test | Result |
| --- | --- |
| `tests/test_ppi_vs_ppi_py.R`: R PPI against the authors' Python package `ppi-python` | interval endpoints agree to 1e-4 |
| `tests/test_judge_tiny.py`: tiny random model; probabilities alone vs in a padded batch | largest difference 1e-7 |
| `tests/test_np_core.R`: synthetic population, 600 replicates at n = 50 and 200 | betting coverage 0.96–1.00; forest and isotonic 0.92 (n = 50) and 0.94 (n = 200) |

---

## Repository layout

| Path | What it does |
| --- | --- |
| `py/00_prepare.py` | builds `data/dialogues.csv` and `data/moves.csv` from MathDial, removing move tags |
| `py/01_judge.py` | runs one model on one task and saves class probabilities (GPU) |
| `py/merge_parts.py` | merges judge outputs scored in parts on the test queue |
| `R/np_core.R` | difference estimators, isotonic and forest cross-fitting, active-labeling probabilities, design-based variances, betting intervals |
| `R/02_monte_carlo.R` | Monte Carlo evaluation on the real labels |
| `R/03_agreement.R` | judge–teacher agreement and calibration |
| `R/04_simulation.R` | synthetic simulation |
| `R/05_figures.R` | figures (ggplot2) |
| `tests/` | the validation tests |
| `slurm/` | Alpine job scripts, in run order (`04_finish.sh` reruns agreement and figures) |
| `data/` | MathDial (CC BY 4.0), unchanged |
| `results/` | judge outputs, Monte Carlo summary and raw replicates, agreement, simulation |
| `figures/` | the five figures (PNG and PDF), made on Alpine |
| `paper/` | LaTeX source of the paper |

---

## How to cite

Buaka, S. (2026). *How Few Human Labels? Nonparametric, Design-Based Inference with LLM Judges of Tutoring Dialogues.* GitHub repository and report. https://github.com/SelormB/llm-judge-ppi

See also [`CITATION.cff`](CITATION.cff).

---

## References

- Abdin, M., et al. (2024). Phi-3 technical report: A highly capable language model locally on your phone. arXiv:2404.14219.
- Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., and Zrnic, T. (2023). Prediction-powered inference. *Science*, 382, 669–674. https://arxiv.org/abs/2301.09633
- Angelopoulos, A. N., Duchi, J. C., and Zrnic, T. (2023). PPI++: Efficient prediction-powered inference. arXiv:2311.01453.
- Horvitz, D. G., and Thompson, D. J. (1952). A generalization of sampling without replacement from a finite universe. *Journal of the American Statistical Association*, 47(260), 663–685.
- Macina, J., et al. (2023). MathDial: A dialogue tutoring dataset with rich pedagogical properties grounded in math reasoning problems. *Findings of EMNLP 2023*, 5602–5621. https://aclanthology.org/2023.findings-emnlp.372/
- Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.
- Särndal, C.-E., Swensson, B., and Wretman, J. (1992). *Model Assisted Survey Sampling*. Springer.
- Waudby-Smith, I., and Ramdas, A. (2024). Estimating means of bounded random variables by betting. *Journal of the Royal Statistical Society Series B*, 86(1), 1–27. https://doi.org/10.1093/jrsssb/qkad009
- Wright, M. N., and Ziegler, A. (2017). ranger: A fast implementation of random forests for high dimensional data in C++ and R. *Journal of Statistical Software*, 77(1), 1–17.
- Zheng, L., et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS 2023* (Datasets and Benchmarks Track).
- Zrnic, T., and Candès, E. J. (2024a). Cross-prediction-powered inference. *PNAS*, 121(15), e2322083121. https://doi.org/10.1073/pnas.2322083121
- Zrnic, T., and Candès, E. J. (2024b). Active statistical inference. *ICML 2024*, PMLR 235, 62993–63010. https://proceedings.mlr.press/v235/zrnic24a.html
