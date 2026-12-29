# Sourced by every job. Finds the 'llmjudge' conda env and sets the model cache.
ENV_NAME=llmjudge
ENV_DIR=""
for d in /projects/$USER/software/conda/envs/$ENV_NAME $HOME/.conda/envs/$ENV_NAME /projects/$USER/.conda/envs/$ENV_NAME; do
  [ -x "$d/bin/python" ] && { ENV_DIR=$d; break; }
done
if [ -z "$ENV_DIR" ]; then
  module load miniforge 2>/dev/null || module --ignore_cache load miniforge 2>/dev/null
  eval "$(conda shell.bash hook)"; conda activate $ENV_NAME; ENV_DIR=$CONDA_PREFIX
fi
[ -x "$ENV_DIR/bin/python" ] || { echo "ERROR: cannot find the $ENV_NAME conda env (run slurm/00_setup.sh)"; exit 1; }
export PATH=$ENV_DIR/bin:$PATH
export HF_HOME=/projects/$USER/hf_cache          # model weights (about 25 GB for all three)
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=100
cd /projects/$USER/llm-judge-ppi
mkdir -p logs results/judge figures
echo "python: $(command -v python)"
