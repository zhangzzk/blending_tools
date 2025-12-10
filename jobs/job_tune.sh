#!/bin/bash
#SBATCH --job-name TUNE
#SBATCH --time=48:00:00 # the duration
#SBATCH --mail-type=FAIL
#SBATCH --mem=250G
#SBATCH --ntasks-per-node 50
#SBATCH --nodes 1
#SBATCH --gpus-per-node=1
#SBATCH --mail-user=zekang.zhang@physik.lmu.de
#SBATCH --chdir=/home/z/Zekang.Zhang/codes1/scripts # this is where your code is
#SBATCH --output=/home/z/Zekang.Zhang/logs/tune.%j.%N.out # output will be dumped here 
#SBATCH --partition=inter
#SBATCH -e /home/z/Zekang.Zhang/logs/tune.%j.%N.err

echo "START"
date

# module load sextractor
# module load openmpi/4.1.1-gcc-11.2.0
source activate sims1

mpiexec -n 1 python xgb_tuning.py 

echo "FINISH"
date

