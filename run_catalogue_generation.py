
"""
Execution Script for Response and Detection Catalogue Generation.

This script orchestrates the parallel generation of simulation catalogues.
It uses the `make_response_catalogue` library to process data in batches
and merges the results into final Training Data files.

Usage:
    python run_catalogue_generation.py --mode [R|P|both] [options]
"""

import os
import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm
from joblib import Parallel, delayed
import make_response_catalogue as mrc

# Configuration
DATA_PATH = mrc.DEFAULT_DATA_PATH # Default from library

def save_batch_R(j, batch_size, r_max, r_min, k, data_path=DATA_PATH):
    """
    Process and save a single batch of Response Catalogue cases.
    """
    R_dataFrame = None
    start_case = j * batch_size
    end_case = (j + 1) * batch_size
    
    # Iterate through cases in this batch
    for ii, i in enumerate(range(start_case, end_case)):
        R_df = mrc.retrieve_response(
            case=i, r_max=r_max, r_min=r_min, k=k,
            real='real0', tile_name='tile180.0_-0.5', data_path=data_path
        )
        if ii == 0:
            R_dataFrame = R_df
        else:
            R_dataFrame = pd.concat((R_dataFrame, R_df), axis=0, ignore_index=True)

    if R_dataFrame is not None:
        output_file = os.path.join(data_path, f'response_catalogue_{j}_ratiocut.feather')
        R_dataFrame.to_feather(output_file)
        return output_file
    return None


def save_batch_P(j, batch_size, r_max, r_min, k, data_path=DATA_PATH):
    """
    Process and save a single batch of Detection Catalogue cases.
    """
    P_dataFrame_m = None
    start_case = j * batch_size
    end_case = (j + 1) * batch_size
    
    for ii, i in enumerate(range(start_case, end_case)):
        df_m = mrc.retrieve_detection(
            case=i, shear='0.0', real='real0', 
            r_max=r_max, r_min=r_min, k=k, data_path=data_path
        )
        if ii == 0:
            P_dataFrame_m = df_m
        else:
            P_dataFrame_m = pd.concat((P_dataFrame_m, df_m), axis=0, ignore_index=True)

    if P_dataFrame_m is not None:
        output_file = os.path.join(data_path, f'detection_catalogue_{j}.feather')
        P_dataFrame_m.to_feather(output_file)
        return output_file
    return None


def generate_response_catalogue(batch_start, batch_end, batch_size=100, n_jobs=-1):
    """
    Generate and merge the Response Catalogue (R).
    """
    print(f"Generating Response Catalogue (Batches {batch_start} to {batch_end})...")
    r_max = 10
    r_min = 0
    k = 20

    if n_jobs < 0:
        n_jobs = batch_end - batch_start
    
    # Parallel generation
    print(f"Starting {n_jobs} parallel jobs...")
    Parallel(n_jobs=n_jobs)(
        delayed(save_batch_R)(j, batch_size, r_max, r_min, k, DATA_PATH) 
        for j in range(batch_start, batch_end)
    )

    # Merge results
    print("Merging Response Catalogue...")
    Cat_whole_R = None
    
    for i, j in enumerate(tqdm(range(batch_start, batch_end))):
        file_path = os.path.join(DATA_PATH, f'response_catalogue_{j}_ratiocut.feather')
        if not os.path.exists(file_path):
            print(f"Warning: {file_path} not found. Skipping merge for this batch.")
            continue
            
        Cat_piece = pd.read_feather(file_path)
        if i == 0:
            Cat_whole_R = Cat_piece
        else:
            Cat_whole_R = pd.concat((Cat_whole_R, Cat_piece), ignore_index=True)

    if Cat_whole_R is not None:
        # Clean up NaN entries
        idx = np.where(~np.isnan(Cat_whole_R['delta_et1']))
        Cat_whole_R = Cat_whole_R.iloc[idx]
        Cat_whole_R = Cat_whole_R.reset_index(drop=True)
        
        output_path = os.path.join(DATA_PATH, 'response_catalogue_train_ratiocut.feather')
        Cat_whole_R.to_feather(output_path)
        print(f"Successfully saved merged catalogue to: {output_path}")
    else:
        print("Error: No data was generated to merge.")


def generate_detection_catalogue(batch_start, batch_end, batch_size=100, n_jobs=-1):
    """
    Generate and merge the Detection Catalogue (P).
    """
    print(f"Generating Detection Catalogue (Batches {batch_start} to {batch_end})...")
    r_max = 3 / 3600 # degree
    r_min = 0. / 3600
    k = 2 

    if n_jobs < 0:
        n_jobs = batch_end - batch_start

    # Parallel generation
    print(f"Starting {n_jobs} parallel jobs...")
    Parallel(n_jobs=n_jobs)(
        delayed(save_batch_P)(j, batch_size, r_max, r_min, k, DATA_PATH) 
        for j in range(batch_start, batch_end)
    )

    # Merge results
    print("Merging Detection Catalogue...")
    Cat_whole_P = None
    for i, j in enumerate(tqdm(range(batch_start, batch_end))):
        file_path = os.path.join(DATA_PATH, f'detection_catalogue_{j}.feather')
        if not os.path.exists(file_path):
            print(f"Warning: {file_path} not found. Skipping merge for this batch.")
            continue
            
        Cat_piece = pd.read_feather(file_path)
        if i == 0:
            Cat_whole_P = Cat_piece
        else:
            Cat_whole_P = pd.concat((Cat_whole_P, Cat_piece), ignore_index=True)
    
    if Cat_whole_P is not None:
        output_path = os.path.join(DATA_PATH, 'detection_catalogue_train.feather')
        Cat_whole_P.to_feather(output_path)
        print(f"Successfully saved merged catalogue to: {output_path}")
    else:
        print("Error: No data was generated to merge.")


def main():
    parser = argparse.ArgumentParser(description="Generate Response and Detection Catalogues.")
    parser.add_argument('--mode', type=str, choices=['R', 'P', 'both'], default='both',
                        help='Which catalogue to generate: R (Response), P (Detection), or both.')
    parser.add_argument('--batch-start', type=int, default=0, help='Start batch index (default: 0).')
    parser.add_argument('--batch-end', type=int, default=2, help='End batch index (exclusive, default: 2).')
    parser.add_argument('--batch-size', type=int, default=100, help='Size of each batch (default: 100).')
    parser.add_argument('--n-jobs', type=int, default=-1, help='Number of parallel jobs. -1 uses all available.')
    
    args = parser.parse_args()

    if args.mode in ['R', 'both']:
        generate_response_catalogue(args.batch_start, args.batch_end, args.batch_size, args.n_jobs)
    
    if args.mode in ['P', 'both']:
        generate_detection_catalogue(args.batch_start, args.batch_end, args.batch_size, args.n_jobs)

if __name__ == "__main__":
    main()
