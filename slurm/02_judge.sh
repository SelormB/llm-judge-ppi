#!/bin/bash
# The judge runs: 3 models x 2 tasks = 6 array tasks, each on an A100 20GB slice (easier to get than a full A100)
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --nodes=1
#SBATCH --qos=gpu-normal
#SBATCH --ntasks=4
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-5
#SBATCH --job-name=llmj_judge
#SBATCH --output=/projects/%u/llm-judge-ppi/logs/judge_%A_%a.out
source /projects/$USER/llm-judge-ppi/slurm/env.sh
MODELS=(Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-7B-Instruct microsoft/Phi-3.5-mini-instruct)
BUDGET=(12000 3000 6000)        # tokens per batch, sized for a 20 GB GPU slice
TASKS=(outcome move)
M=${MODELS[$((SLURM_ARRAY_TASK_ID / 2))]}
B=${BUDGET[$((SLURM_ARRAY_TASK_ID / 2))]}
T=${TASKS[$((SLURM_ARRAY_TASK_ID % 2))]}
echo "model $M task $T"
nvidia-smi --query-gpu=name,memory.total --format=csv
python py/01_judge.py --model "$M" --task "$T" --token_budget "$B"
echo "DONE judge $M $T"
