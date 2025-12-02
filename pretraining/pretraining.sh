#!/bin/bash
#SBATCH -A research
#SBATCH --nodelist=gnode072
#SBATCH -c 40
#SBATCH --gres=gpu:4
#SBATCH --mem-per-cpu=2G
#SBATCH --time=4-00:00:00
#SBATCH --output=pret.out
#SBATCH --error=pret.err
#SBATCH --mail-type=END,FAIL
set -e

module load u22/cuda/11.7
# pip install --upgrade torch torchvision
TOK="tok"

scp ada:/share1/$USER/en_clean2_train.txt /scratch/
scp ada:/share1/$USER/hi_clean2_train.txt /scratch/
scp ada:/share1/$USER/bho_clean2_train.txt /scratch/

scp ada:/share1/$USER/en_clean2_validation.txt /scratch/
scp ada:/share1/$USER/hi_clean2_validation.txt /scratch/
scp ada:/share1/$USER/bho_clean2_validation.txt /scratch/

scp ada:~/LMA/mini/tok/$TOK.model /scratch/

HF_HOME="/scratch/hf_home"
HF_DATASETS_CACHE="$HF_HOME/datasets"
TORCH_HOME="$HF_HOME/torch"

rm -rf "$HF_HOME" && mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TORCH_HOME"

export HF_HOME
export HF_DATASETS_CACHE
export TORCH_HOME


echo
echo "============started pretraining============"
echo

python pretraining.py /scratch/ /scratch/$TOK checkpoints

echo "Finished Pretraining"
echo
