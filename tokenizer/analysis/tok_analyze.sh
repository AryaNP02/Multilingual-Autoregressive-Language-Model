#!/bin/bash
#SBATCH -A research
#SBATCH --nodelist=gnode020
#SBATCH -n 10
#SBATCH --mem-per-cpu=2G
#SBATCH --time=12:00:00
#SBATCH --output=analyze2.out
#SBATCH --error=analyze2.err
#SBATCH --mail-type=END
set -e

TOK_PREF="tok3"

echo
echo "============started analysis============"
echo

scp ada:/share1/$USER/en_clean2.txt /scratch/
scp ada:/share1/$USER/hi_clean2.txt /scratch/
scp ada:/share1/$USER/bho_clean2.txt /scratch/

echo
echo "Analyzing $TOK_PREF ..."
echo
python tok_analyze.py $TOK_PREF /scratch/en_clean2.txt /scratch/hi_clean2.txt /scratch/bho_clean2.txt

echo
echo '============finished analysis============'
echo