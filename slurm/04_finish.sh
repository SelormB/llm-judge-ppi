#!/bin/bash
# Re-run only agreement and figures (short), then repackage the results
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --ntasks=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=llmj_finish
#SBATCH --output=/projects/%u/llm-judge-ppi/logs/finish_%j.out
source /projects/$USER/llm-judge-ppi/slurm/env.sh
Rscript R/03_agreement.R
Rscript R/05_figures.R

tar czf ~/llmjudge_results.tar.gz --exclude=results/judge/parts results figures logs
ls -lh ~/llmjudge_results.tar.gz
echo "DONE finish"
