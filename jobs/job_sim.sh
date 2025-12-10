#!/bin/bash
#SBATCH --job-name SIM
#SBATCH --time=36:00:00 # this is the duration
#SBATCH --mail-type=FAIL
#SBATCH --mem=156G
#SBATCH --ntasks-per-node 50
#SBATCH --nodes 1
#SBATCH --mail-user=zekang.zhang@physik.lmu.de
#SBATCH --chdir=/home/z/Zekang.Zhang/codes1/scripts # this is where your code is
#SBATCH --output=/home/z/Zekang.Zhang/logs/sim.%j.%N.out # output will be dumped here 
#SBATCH --partition=cluster
#SBATCH -e /home/z/Zekang.Zhang/logs/sim.%j.%N.err

echo "START"
date

source activate sims1
module load sextractor
# module load openmpi/4.1.1-gcc-11.2.0


CATA_FOLDER='/project/ls-gruen/users/zekang.zhang/proj2_sims/galsbi_f24/'
echo "Work directory: $CATA_FOLDER"


# debugging
REAL="d,0,1"

SIZE=50
START_CASE=0
END_CASE=199

for i in `seq $START_CASE $SIZE $END_CASE`
do
    echo $i
    echo "Running image simulation"
    mpiexec -n $SIZE python run_sim.py $CATA_FOLDER --case_start $i --realizations $REAL --shear_case "0.0" --actions "1,3" --loglevel 'ERROR'
    echo "Running shape measurement"
    mpiexec -n $SIZE python run_shape.py $CATA_FOLDER --case_start $i --realizations $REAL --shear_case "0.0" --stamp_size 48 --use_pos "detect" --pixel_scale "0.2"
done

for i in `seq $START_CASE $SIZE $END_CASE`
do
    echo $i
    echo "Running image simulation"
    mpiexec -n $SIZE python run_sim.py $CATA_FOLDER --case_start $i --realizations $REAL --shear_case "0.1" --actions "1,3" --loglevel 'ERROR'
    echo "Running shape measurement"
    mpiexec -n $SIZE python run_shape.py $CATA_FOLDER --case_start $i --realizations $REAL --shear_case "0.1" --stamp_size 48 --use_pos "detect" --pixel_scale "0.2"
done


echo "FINISH"
date

