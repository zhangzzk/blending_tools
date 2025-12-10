#!/bin/bash
#SBATCH --job-name TRAIN
#SBATCH --time=72:00:00 # this is the duration
#SBATCH --mail-type=FAIL
#SBATCH --mem=524288 # this is in MB; [4096,  8192, 16384, 24576, 36864, 57344, 98304, 114688, 262144, 524288]
#SBATCH --ntasks-per-node 30
#SBATCH --nodes 1
#SBATCH --mail-user=zekang.zhang@physik.lmu.de
#SBATCH --chdir=/home/z/Zekang.Zhang/codes1/scripts # this is where your code is
#SBATCH --output=/home/z/Zekang.Zhang/logs/train.%j.%N.out # output will be dumped here 
#SBATCH --partition=cluster
#SBATCH -e /home/z/Zekang.Zhang/logs/train.%j.%N.err

echo "START"
date

# module load sextractor
# module load openmpi/4.1.1-gcc-11.2.0
source activate sims1

srun -n 1 python dtree_run.py 

echo "FINISH"
date

