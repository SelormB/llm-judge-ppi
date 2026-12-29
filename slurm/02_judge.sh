#!/bin/bash
# The judge runs: 3 models x 2 tasks = 6 array tasks, one full A100 each
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --nodes=1
#SBATCH --qos=gpu-normal
#SBATCH --ntasks=8
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-5
#SBATCH --job-name=llmj_judge
#SBATCH --output=/projects/%u/llm-judge-ppi/logs/judge_%A_%a.out
source /projects/$USER/llm-judge-ppi/slurm/env.sh
MODELS=(Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-7B-Instruct microsoft/Phi-3.5-mini-instruct)
TASKS=(outcome move)
M=${MODELS[$((SLURM_ARRAY_TASK_ID / 2))]}
T=${TASKS[$((SLURM_ARRAY_TASK_ID % 2))]}
echo "model $M task $T"
nvidia-smi --query-gpu=name,memory.total --format=csv
python py/01_judge.py --model "$M" --task "$T"
echo "DONE judge $M $T"
