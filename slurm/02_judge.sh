#!/bin/bash
# The judge runs: 3 models x 2 tasks = 6 array tasks, each on one NVIDIA L40 (48 GB), partition al40 (the A100 queue is long)
#SBATCH --account=rmacc-general
#SBATCH --partition=al40
#SBATCH --nodes=1
#SBATCH --qos=gpu-normal
#SBATCH --ntasks=4
#SBATCH --gres=gpu:l40:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-5
#SBATCH --job-name=llmj_judge
#SBATCH --output=/projects/%u/llm-judge-ppi/logs/judge_%A_%a.out
source /projects/$USER/llm-judge-ppi/slurm/env.sh
MODELS=(Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-7B-Instruct microsoft/Phi-3.5-mini-instruct)
BUDGET=(24000 12000 16000)      # tokens per batch, sized for a 48 GB L40
TASKS=(outcome move)
M=${MODELS[$((SLURM_ARRAY_TASK_ID / 2))]}
B=${BUDGET[$((SLURM_ARRAY_TASK_ID / 2))]}
T=${TASKS[$((SLURM_ARRAY_TASK_ID % 2))]}
echo "model $M task $T"
nvidia-smi --query-gpu=name,memory.total --format=csv
python py/01_judge.py --model "$M" --task "$T" --token_budget "$B"
echo "DONE judge $M $T"
