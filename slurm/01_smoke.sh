#!/bin/bash
# 15-minute check on a GPU slice: smallest model, 40 items per task
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --nodes=1
#SBATCH --qos=gpu-testing
#SBATCH --ntasks=4
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --job-name=llmj_smoke
#SBATCH --output=/projects/%u/llm-judge-ppi/logs/smoke_%j.out
source /projects/$USER/llm-judge-ppi/slurm/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python py/01_judge.py --model Qwen/Qwen2.5-1.5B-Instruct --task outcome --limit 40
python py/01_judge.py --model Qwen/Qwen2.5-1.5B-Instruct --task move --limit 40
Rscript -e 'for (t in c("outcome", "move")) { j <- read.csv(sprintf("results/judge/%s_Qwen2.5-1.5B-Instruct_limit40.csv", t)); cat(t, "median letter mass:", round(median(j$letter_mass), 3), "(want > 0.5)\n") }'
echo "DONE smoke"
