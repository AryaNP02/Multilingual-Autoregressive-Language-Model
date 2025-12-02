#!/bin/bash
#SBATCH -A research
#SBATCH --nodelist=gnode063
#SBATCH -c 40
#SBATCH --mem-per-cpu=2G
#SBATCH --time=12:00:00
#SBATCH --output=tok.out
#SBATCH --error=tok.err
#SBATCH --mail-type=END
set -e

VOCAB=48000
TOK_PREF="tok"
COVERAGE=1
echo
echo 'Getting corpus'
scp ada:/share1/$USER/en_sample.txt /scratch/
scp ada:/share1/$USER/hi_sample.txt /scratch/
scp ada:/share1/$USER/bho_sample.txt /scratch/
CORPUS="/scratch/en_sample.txt,/scratch/hi_sample.txt,/scratch/bho_sample.txt"

echo
echo 'Training...'
python tokenizer.py $CORPUS $VOCAB $TOK_PREF $COVERAGE

echo
SETUP="_params.txt"
echo "Vocab size: $VOCAB">"$TOK_PREF$SETUP"
echo "Character coverage: $COVERAGE" >>"$TOK_PREF$SETUP"
