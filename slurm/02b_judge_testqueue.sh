#!/bin/bash
# Fallback when the GPU queues are long: the 1-hour test queue on A100 20GB slices, which
# usually starts at once. The work is split into short parts; 2 models x 2 tasks x parts.
# (The 7B model needs more than a 20 GB slice for long prompts, so it stays on 02_judge.sh.)
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --nodes=1
#SBATCH --qos=gpu-testing
#SBATCH --ntasks=4
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-23%5
#SBATCH --job-name=llmj_jtest
#SBATCH --output=/projects/%u/llm-judge-ppi/logs/jtest_%A_%a.out
source /projects/$USER/llm-judge-ppi/slurm/env.sh
MODELS=(Qwen/Qwen2.5-1.5B-Instruct microsoft/Phi-3.5-mini-instruct)
BUDGET=(12000 6000)
i=$SLURM_ARRAY_TASK_ID
mi=$((i / 12)); r=$((i % 12))
if [ $r -lt 2 ]; then T=outcome; K=2; P=$r; else T=move; K=10; P=$((r - 2)); fi
M=${MODELS[$mi]}; B=${BUDGET[$mi]}
echo "model $M task $T part $P of $K"
python py/01_judge.py --model "$M" --task "$T" --token_budget "$B" --part $P --nparts $K
python py/merge_parts.py
echo "DONE"
