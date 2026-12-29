#!/bin/bash
# All statistics in R: agreement, Monte Carlo (1,000 reps, 8 cores), simulation, figures
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --ntasks=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --job-name=llmj_analysis
#SBATCH --output=/projects/%u/llm-judge-ppi/logs/analysis_%j.out
source /projects/$USER/llm-judge-ppi/slurm/env.sh
Rscript R/03_agreement.R
Rscript R/02_monte_carlo.R 1000
Rscript R/04_simulation.R 1000
Rscript R/05_figures.R
tar czf ~/llmjudge_results.tar.gz results figures logs
ls -lh ~/llmjudge_results.tar.gz
echo "DONE analysis"
