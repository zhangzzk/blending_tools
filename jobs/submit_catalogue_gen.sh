#!/bin/bash
#SBATCH --job-name=gen_cat_P
#SBATCH --output=./logs/%x_%j.out
#SBATCH --error=./logs/%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G

# Initialize Conda (assuming standard setup)
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/.bashrc

conda activate sims1

# Run the script
# n-jobs 16 to match cpus-per-task
python run_catalogue_generation.py --mode P --n-jobs 16
