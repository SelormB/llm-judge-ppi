#!/bin/bash
# Fallback when the GPU queues are long: the 1-hour test queue on A100 20GB slices, which
# usually starts at once (at most 5 jobs per user, so this is an array of 5 workers).
# The work for the two smaller models is cut into small parts. Each worker runs its share of
# parts, skips parts already done, and stops before the hour runs out. Resubmit this script
# until it prints "ALL PARTS DONE". (The 7B model needs a larger GPU and stays on 02_judge.sh.)
#SBATCH --account=rmacc-general
#SBATCH --partition=aa100
#SBATCH --nodes=1
#SBATCH --qos=gpu-testing
#SBATCH --ntasks=4
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-4
#SBATCH --job-name=llmj_jtest
#SBATCH --output=/projects/%u/llm-judge-ppi/logs/jtest_%A_%a.out
source /projects/$USER/llm-judge-ppi/slurm/env.sh
MODELS=(Qwen/Qwen2.5-1.5B-Instruct microsoft/Phi-3.5-mini-instruct)
BUDGET=(12000 6000)
KOUT=4; KMOVE=40
JOBS=()
for mi in 0 1; do
  for p in $(seq 0 $((KOUT - 1))); do JOBS+=("$mi outcome $p $KOUT"); done
  for p in $(seq 0 $((KMOVE - 1))); do JOBS+=("$mi move $p $KMOVE"); done
done
W=${SLURM_ARRAY_TASK_ID}; NW=5
for j in $(seq $W $NW $((${#JOBS[@]} - 1))); do
  read mi T P K <<< "${JOBS[$j]}"
  M=${MODELS[$mi]}; tag=${M##*/}
  f=results/judge/parts/${T}_${tag}_part$(printf %02d $P)of$(printf %02d $K).csv
  [ -f "$f" ] && continue
  if [ $SECONDS -gt 2700 ]; then echo "stopping before the time limit; resubmit to continue"; break; fi
  echo "[$SECONDS s] $tag $T part $P of $K"
  python py/01_judge.py --model "$M" --task "$T" --token_budget "${BUDGET[$mi]}" --part $P --nparts $K
done
python py/merge_parts.py
n=$(ls results/judge/parts/*_part*of*.csv 2>/dev/null | wc -l)
echo "parts done: $n of $(( 2 * (KOUT + KMOVE) ))"
[ "$n" -eq $(( 2 * (KOUT + KMOVE) )) ] && echo "ALL PARTS DONE"
