#!/bin/bash
#SBATCH -A research
#SBATCH --nodelist=gnode074
#SBATCH -n 10
#SBATCH --mem-per-cpu=2G
#SBATCH --time=12:00:00
#SBATCH --output=prepro.out
#SBATCH --error=prepro.err
#SBATCH --mail-type=END

set -e

# pip install nltk indic-nlp-library tqdm
# python -m nltk.downloader punkt_tab
echo 
echo "============started preprocessing============"
echo 

scp ada:/share1/$USER/bho_raw.txt /scratch
python preprocessing.py /scratch/bho_raw.txt /scratch/bho_clean.txt bho
scp /scratch/bho_clean.txt ada:/share1/$USER/
echo 'Transferred bho_clean.txt to ada:/share1/$USER/'
sort /scratch/bho_clean.txt | uniq > /scratch/bho_clean2.txt
scp /scratch/bho_clean2.txt ada:/share1/$USER/
echo 'Transferred bho_clean2.txt to ada:/share1/$USER/'
echo 

scp ada:/share1/$USER/hi_raw.txt /scratch
python preprocessing.py /scratch/hi_raw.txt /scratch/hi_clean.txt hi
scp /scratch/hi_clean.txt ada:/share1/$USER/
echo 'Transferred hi_clean.txt to ada:/share1/$USER/'
sort /scratch/hi_clean.txt | uniq > /scratch/hi_clean2.txt
scp /scratch/hi_clean2.txt ada:/share1/$USER/
echo 'Transferred hi_clean2.txt to ada:/share1/$USER/'
echo 

scp ada:/share1/$USER/en_raw.txt /scratch
python preprocessing.py /scratch/en_raw.txt /scratch/en_clean.txt en
scp /scratch/en_clean.txt ada:/share1/$USER/
echo 'Transferred en_clean.txt to ada:/share1/$USER/'
sort /scratch/en_clean.txt | uniq > /scratch/en_clean2.txt
scp /scratch/en_clean2.txt ada:/share1/$USER/
echo 'Transferred en_clean2.txt to ada:/share1/$USER/'
echo 


echo '============finished preprocessing============'
echo 