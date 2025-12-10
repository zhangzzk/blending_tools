import argparse
import pandas as pd
import numpy as np
# from time import time
import os #, re
import subprocess
from mpi4py import MPI


# Instantiate the parser
parser = argparse.ArgumentParser(description='Optional app description')

# 
parser.add_argument('path', type=str,
                    help='Work directory')
parser.add_argument('--case_start', type=int, default=0,
                    help='The index of the starting case')
parser.add_argument('--shear_case', type=float, default=0.1,
                    help='The index of the shear case')
parser.add_argument('--realizations', type=str, default='0,1',
                help='The index of the realization')
parser.add_argument('--actions', type=str, default='1',
                help="Actions to perform; '1','3'")
parser.add_argument('--loglevel', type=str, default='ERROR',
                help='Log level; INFO, DEBUG, ERROR')

args = parser.parse_args()
path, case_start, shear_case, realizations, actions, loglevel = \
    args.path, args.case_start, args.shear_case, args.realizations.split(','), args.actions.split(','), args.loglevel

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# print(f'{rank} of {size}')

# start = time()

# adaptive realization number based on measured SNR
if 'd' in realizations:
    nreal0 = int(realizations[1])
    nreal = int(realizations[2])
    case = rank+case_start
    
elif realizations == ['0','1']:
    nreal0 = 0
    nreal = 1
    case = rank+case_start   
    
else:
    nreals = pd.read_feather(path+'/snr_catalogue.feather')['nreal'].astype(int)
    nreal0 = 1
    # nreal = nreals[rank+case_start].astype(int)
    
    nreals_idx =  np.where((nreals>=int(realizations[0]))\
                          &(nreals<int(realizations[1])))[0]
    if rank == 0:
        print('Number of cases within this realization range: ', nreals_idx.shape)
    nreal = nreals[nreals_idx[rank+case_start]]
    case = nreals_idx[rank+case_start]
    
    
# config_name = 'grid_sim_config_case%s_%s.ini'%(case,shear_case)
config_name = 'sim_config_case%s_%.1f.ini'%(case,shear_case)
# print('Runing case %s with rank %s ...'%(case,rank))

# iterating over realizations
for i in range(nreal0,nreal):
    real = 'real'+str(i)

    # Run simulation
    if '1' in actions:
        result1 = subprocess.run(["python", "/home/z/Zekang.Zhang/MultiBand_ImSim/modules/Run.py", 
                                 "1", 
                                 "--runTag", real,
                                 "--shear_columns", "g1", "g2", 
                                 "--config", path+config_name, 
                                 "--threads", "1", 
                                 "--rng_seed", str(i), 
                                 "--loglevel", loglevel,
                                 "--sep_running_log"], 
                                capture_output=True, text=True)
        print(result1.stderr)

    # Run Sextractor
    if '3' in actions:
        result2 = subprocess.run(["python", "/home/z/Zekang.Zhang/MultiBand_ImSim/modules/Run.py", 
                                 "3", 
                                 "--runTag", real,
                                 "--shear_columns", "g1", "g2", 
                                 "--config", path+config_name, 
                                 "--threads", "1", 
                                 "--rng_seed", str(i), 
                                 "--loglevel", loglevel,
                                 "--sep_running_log"], 
                                capture_output=True, text=True)
        print(result2.stderr)
    

# print('RANK %s FINISHED: %.2f mins.'%(rank,(time()-start)/60))
    