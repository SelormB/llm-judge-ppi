#!/bin/bash
# One-time: one conda env with Python (for the judge) and R (for all statistics); data tables; tests.
#SBATCH --account=rmacc-general
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --ntasks=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --job-name=llmj_setup
#SBATCH --output=/projects/%u/llm-judge-ppi/logs/setup_%j.out
module load miniforge
eval "$(conda shell.bash hook)"
conda env list | grep -q "^llmjudge " || conda create -y -n llmjudge -c conda-forge python=3.11 \
    r-base=4.4 r-data.table r-ranger r-ggplot2 r-jsonlite
conda activate llmjudge
pip install --upgrade pip
pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu121
pip install "transformers>=4.45,<5" numpy pandas tokenizers
cd /projects/$USER/llm-judge-ppi
python py/00_prepare.py
python tests/test_judge_tiny.py
Rscript tests/test_ppi_vs_ppi_py.R
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
Rscript -e 'cat(R.version.string, "ranger", as.character(packageVersion("ranger")), "\n")'
echo "DONE setup"
