"""
Response and Detection Catalogue Generation Library.

This module provides functions to retrieve and process simulation data for creating
response and detection catalogues used in emulator training. It handles cross-matching
between input simulation catalogues and detected object catalogues, including neighbor
finding and shape measurement processing.
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.spatial import KDTree

# --- Configuration & Setup ---

# Define default paths
WORK_PATH = '/home/z/Zekang.Zhang'
DEFAULT_DATA_PATH = '/project/ls-gruen/users/zekang.zhang/proj2_sims/galsbi_f24/'

# Add utility path
sys.path.append(os.path.join(WORK_PATH, 'blending_emulator'))
try:
    import utils
    import data_utils
except ImportError:
    print("Warning: blending_emulator utils not found in path. Some functionality may be limited.")


# --- Helper Functions ---

def angle_between(pos1, pos2):
    """
    Calculate the angle in radians between two positions.

    Args:
        pos1 (np.ndarray): Array of positions [x, y] for the first set of points.
        pos2 (np.ndarray): Array of positions [x, y] for the second set of points.

    Returns:
        np.ndarray: Angle in radians.
    """
    sep = pos2 - pos1
    an = np.arctan2(sep[1, :], sep[0, :])
    return np.pi - an


def e2ang(e1, e2):
    """
    Convert shear components (e1, e2) to magnitude and angle.

    Args:
        e1 (np.ndarray): Shear component 1.
        e2 (np.ndarray): Shear component 2.

    Returns:
        tuple: (magnitude, angle in radians).
    """
    # Handle zero shear cases by setting them to NaN
    e1_copy = e1.copy()
    e2_copy = e2.copy()
    e1_copy[np.where(e1 == 0.)] = np.nan
    e2_copy[np.where(e2 == 0.)] = np.nan
    
    e = np.sqrt(e1_copy**2 + e2_copy**2)
    an = np.arctan(e1_copy / e2_copy)
    
    # Adjust quadrants
    an[(e2_copy > 0) & (e1_copy < 0)] += np.pi * 2
    an[(e2_copy < 0)] += np.pi
    an = an / 2  # in rad
    return e, an


def spin2rot(e1, e2, angle):
    """
    Rotate spin-2 quantities (like shear) by a given angle.

    Args:
        e1 (np.ndarray): Shear component 1.
        e2 (np.ndarray): Shear component 2.
        angle (np.ndarray): Rotation angle in radians.

    Returns:
        tuple: (rotated_e1, rotated_e2)
    """
    ex = -e1 * np.cos(2 * angle) + e2 * np.sin(2 * angle)
    et = -e1 * np.sin(2 * angle) - e2 * np.cos(2 * angle)
    return -et, -ex


# --- Core Logic ---

def retrieve_response(case, r_max, r_min, k, real='real0', tile_name='tile180.0_-0.5', data_path=None):
    """
    Retrieve and process the response catalogue for a specific simulation case.

    This function performs cross-matching between the input galaxy catalogue and the
    measured shape catalogue (SExtractor detections). It identifies neighbors, calculates
    polarization angles, and computes the shear response (delta_e).

    Args:
        case (int): Simulation case ID.
        r_max (float): Maximum neighbor search radius in arcseconds.
        r_min (float): Minimum neighbor search radius in arcseconds.
        k (int): Number of neighbors to find.
        real (str): Realization ID (default: 'real0').
        tile_name (str): Tile name for file paths (default: 'tile180.0_-0.5').
        data_path (str, optional): Base path for data. Defaults to DEFAULT_DATA_PATH.

    Returns:
        pd.DataFrame: Processed response catalogue.
    """
    path = data_path if data_path else DEFAULT_DATA_PATH
    shear_case = ['0.0', '0.1']
    
    # Load Input Catalogue
    input_cat_path = os.path.join(path, f'case{case}_{shear_case[1]}', real, 'catalogues/input', f'gals_info_{tile_name}.feather')
    icat = pd.read_feather(input_cat_path)
    
    gal_num = icat.shape[0]
    pri_num = int(gal_num / 2) # First half are primaries
    sec_num = int(gal_num / 2) # Second half are secondaries (sources)
    
    primary_index = np.arange(0, pri_num)
    secondary_index = np.arange(gal_num - sec_num, gal_num)

    def get_match(case_path_segment):
        """Helper to load and match shape and cross-match catalogues."""
        base_cat_path = os.path.join(path, case_path_segment, real, 'catalogues')
        shape_cat_path = os.path.join(base_cat_path, 'Shapes', f'shape_catalogue_detect_position_{tile_name}.feather')
        match_cat_path = os.path.join(base_cat_path, 'CrossMatch', f'{tile_name}_rot0_matched.feather')

        scat = pd.read_feather(shape_cat_path)
        mcat = pd.read_feather(match_cat_path)

        # Remove detections with very bright neighbors to clean sample
        reject_idx = utils.remove_detection_w_bright_neighbour(
            scat['X_WORLD'].array,
            scat['Y_WORLD'].array,
            scat['FLUX_AUTO'].array,
            ratio_max=5, r_min=0, r_max=3/3600
        )
        scat = scat.drop(reject_idx)
        
        # Filter match catalogue to only include remaining valid detections
        _, ind1_, _ = np.intersect1d(mcat['id_detec'] - 1, scat.index, return_indices=True)
        mcat = mcat.iloc[ind1_].reset_index(drop=True)

        # Identify primaries in the match catalogue
        # Note: mcat['id_input'] contains global IDs (index_input from icat), not row indices.
        global_ids_primary = icat['index_input'].iloc[primary_index].values
        
        # Intersect global IDs from match cat with global IDs of primaries
        _, ind1, ind_primary = np.intersect1d(
            mcat['id_input'], global_ids_primary, return_indices=True
        )
        
        # ind1: indices in mcat
        # ind_primary: indices in global_ids_primary (which map to primary_index)
        comm = primary_index[ind_primary] # Common primary row indices

        return scat, mcat, comm, ind1

    # Load data for both shear cases (0.0 and 0.1)
    scat1, mcat1, comm1, ind1 = get_match(f'case{case}_{shear_case[0]}') # sheared 0.0
    scat2, mcat2, comm2, ind2 = get_match(f'case{case}_{shear_case[1]}') # sheared 0.1

    # Find common primaries detected in both shear realizations
    comm, ind1_, ind2_ = np.intersect1d(comm1, comm2, return_indices=True)

    # Get corresponding detection indices
    idx_det1 = mcat1['id_detec'].iloc[ind1[ind1_]].to_numpy() - 1
    idx_det2 = mcat2['id_detec'].iloc[ind2[ind2_]].to_numpy() - 1

    # --- Neighbor Finding ---
    sec_pos = icat[['RA_input', 'DEC_input']].iloc[secondary_index].to_numpy() # Secondary positions
    kdt_in = KDTree(sec_pos)
    pri_pos = scat1[['X_WORLD', 'Y_WORLD']].loc[idx_det1] # Detected primary positions
    
    # Query k neighbors
    dst, ind = kdt_in.query(pri_pos, k=k, distance_upper_bound=r_max / 3600, workers=-1)

    # Filter found neighbors
    found_mask = (ind.reshape(-1) != sec_pos.shape[0]) & (dst.reshape(-1) >= r_min / 3600)
    found_idx = np.where(found_mask)[0]
    
    sec_idx_input = ind.reshape(-1)[found_idx] # Indices into secondary_index
    pri_idx_detec1 = np.repeat(idx_det1, k)[found_idx]
    pri_idx_detec2 = np.repeat(idx_det2, k)[found_idx]
    pri_idx_input = np.repeat(comm, k)[found_idx]

    # --- Construct Output Dictionary ---
    R_cat = {}
    R_cat['input_index'] = pri_idx_input

    # Copy Galaxy Features
    gal_features = ['RA_input', 'DEC_input', 'redshift_input', 'Re_input', 
                    'axis_ratio_input', 'position_angle_input', 'sersic_n_input', 'r_input']
    for gf in gal_features:
        R_cat[f'{gf}_p'] = icat[gf].iloc[pri_idx_input].to_numpy()
        R_cat[f'{gf}_s'] = icat[gf].iloc[secondary_index].iloc[sec_idx_input].to_numpy()

    # Calculate Geometric Parameters
    pri_pos_arr = scat1[['X_WORLD', 'Y_WORLD']].loc[pri_idx_detec1].to_numpy()
    sec_pos_arr = icat[['RA_input', 'DEC_input']].iloc[secondary_index].iloc[sec_idx_input].to_numpy()
    
    pola_ang = angle_between(pri_pos_arr.T, sec_pos_arr.T)
    pola_ang += np.pi
    pola_ang[pola_ang > np.pi * 2] -= np.pi * 2
    
    R_cat['polarization_angle'] = pola_ang / np.pi * 180 # degrees
    R_cat['distance'] = dst.reshape(-1)[found_idx] * 3600 # arcsec

    # Shear Angles
    _, R_cat['shear_angle'] = e2ang(
        icat['gamma1_input'].iloc[secondary_index].iloc[sec_idx_input].to_numpy(),
        icat['gamma2_input'].iloc[secondary_index].iloc[sec_idx_input].to_numpy()
    )

    # --- Shape Measurements & Response ---
    e_c1 = scat1[['NGMIX_G1', 'NGMIX_G2']].loc[pri_idx_detec1].to_numpy().T
    e_c2 = scat2[['NGMIX_G1', 'NGMIX_G2']].loc[pri_idx_detec2].to_numpy().T

    # Rotate shapes to shear frame
    et_c1 = np.array(spin2rot(e_c1[0, :], e_c1[1, :], R_cat['shear_angle']))
    et_c2 = np.array(spin2rot(e_c2[0, :], e_c2[1, :], R_cat['shear_angle']))

    R_cat['measured_e1_m'] = e_c1[0, :]
    R_cat['measured_e2_m'] = e_c1[1, :]
    R_cat['measured_e1_p'] = e_c2[0, :]
    R_cat['measured_e2_p'] = e_c2[1, :]
    R_cat['delta_et1'] = et_c2[0, :] - et_c1[0, :] # Tangential response
    R_cat['delta_et2'] = et_c2[1, :] - et_c1[1, :] # Cross response
    
    # Signal-to-Noise
    R_cat['S/N_m'] = (scat1['FLUX_AUTO'] / scat1['FLUXERR_AUTO']).loc[pri_idx_detec1].to_numpy().T
    R_cat['S/N_p'] = (scat2['FLUX_AUTO'] / scat2['FLUXERR_AUTO']).loc[pri_idx_detec2].to_numpy().T

    R_cat['shear_angle'] = R_cat['shear_angle'] / np.pi * 180
    R_cat['case'] = np.full(len(pri_idx_detec1), case)

    R_df = pd.DataFrame(data=R_cat)

    # Flag failed measurements (set deltas to None)
    fail_mask = ((e_c1[0, :] == -1.) & (e_c2[0, :] == -1.)) | \
                ((e_c1[0, :] == 0.) & (e_c2[0, :] == 0.))
    if np.any(fail_mask):
        R_df.loc[fail_mask, ['delta_et1', 'delta_et2']] = None
    
    return R_df


def retrieve_detection(case, shear='0.0', real='real0', r_max=10, r_min=0, k=10, data_path=None):
    """
    Retrieve detection catalogue for a single case.

    This function compiles a catalogue of primary galaxies and their neighbors,
    annotating whether the primary was successfully detected in the simulation.

    Args:
        case (int): Simulation case ID.
        shear (str): Shear value string (default: '0.0').
        real (str): Realization ID (default: 'real0').
        r_max (float): Maximum neighbor search radius in arcseconds.
        r_min (float): Minimum neighbor search radius in arcseconds (useful for exclusion).
        k (int): Number of neighbors to query.
        data_path (str, optional): Base path for data. Defaults to DEFAULT_DATA_PATH.

    Returns:
        pd.DataFrame: Detection catalogue.
    """
    path = data_path if data_path else DEFAULT_DATA_PATH
    tile_name = 'tile180.0_-0.5'
    
    # Load Catalogs
    input_cat_path = os.path.join(path, f'case{case}_{shear}', real, 'catalogues/input', f'gals_info_{tile_name}.feather')
    icat = pd.read_feather(input_cat_path)

    # Load Redshifts from full catalog
    full_cat_path = os.path.join(path, f'gals{case}_{shear}.feather')
    icat_with_z = pd.read_feather(full_cat_path)
    redshifts = icat_with_z['redshift'].iloc[icat['index_input']].values
    del icat_with_z

    gal_num = icat.shape[0]
    primary_index = np.arange(0, gal_num)
    secondary_index = np.arange(0, gal_num)

    # --- Neighbor Finding ---
    sec_pos = icat[['RA_input', 'DEC_input']].iloc[secondary_index].to_numpy()
    kdt_in = KDTree(sec_pos)
    pri_pos = icat[['RA_input', 'DEC_input']].iloc[primary_index].to_numpy()
    dst, ind = kdt_in.query(pri_pos, k=k, distance_upper_bound=r_max, workers=-1)

    # Classify neighbors: Found vs Not Found (within distance)
    valid_mask = (dst.reshape(-1) > r_min) & (~np.isinf(dst.reshape(-1)))
    found_idx = np.where(valid_mask)[0]
    
    # "Not found" are those explicitly set to r_min or inf (indicating < min or > max)
    # The heuristic here specifically looks for the first neighbor failing criteria for "no neighbor" handling
    not_found_mask = (dst[:, 0] == r_min) & (np.isinf(dst[:, 1]))
    not_found_idx = np.where(not_found_mask)[0]
    
    sec_idx_input = ind.reshape(-1)[found_idx]
    pri_idx_input = np.repeat(primary_index, k)[found_idx]

    # --- Construct Output Dictionary ---
    R_cat = {}
    R_cat['input_index'] = pri_idx_input
    R_cat['input_index_sec'] = sec_idx_input

    gal_features = ['Re_input', 'axis_ratio_input', 'RA_input', 'DEC_input',
                    'position_angle_input', 'sersic_n_input', 'r_input']
    
    # Fill features for found pairs
    for gf in gal_features:
        R_cat[f'{gf}_p'] = icat[gf].iloc[pri_idx_input].to_numpy()
        R_cat[f'{gf}_s'] = icat[gf].iloc[secondary_index].iloc[sec_idx_input].to_numpy()
    
    R_cat['redshift_input_p'] = redshifts[pri_idx_input]
    R_cat['redshift_input_s'] = redshifts[secondary_index][sec_idx_input]

    # Calculate Angles and Distances
    pri_pos_arr = icat[['RA_input', 'DEC_input']].iloc[pri_idx_input].to_numpy()
    sec_pos_arr = icat[['RA_input', 'DEC_input']].iloc[secondary_index].iloc[sec_idx_input].to_numpy()
    
    R_cat['polarization_angle'] = angle_between(pri_pos_arr.T, sec_pos_arr.T) / np.pi * 180
    R_cat['distance'] = dst.reshape(-1)[found_idx] * 3600 # arcsec

    if shear != '0.0':
        _, R_cat['shear_angle'] = e2ang(
            icat['gamma1_input'].iloc[secondary_index].iloc[sec_idx_input].to_numpy(),
            icat['gamma2_input'].iloc[secondary_index].iloc[sec_idx_input].to_numpy()
        )
        R_cat['shear_angle'] = R_cat['shear_angle'] / np.pi * 180

    # --- Handle "No Neighbor" Cases ---
    # Append cases where no neighbor was found so they are included in the dataset
    R_cat['input_index'] = np.append(R_cat['input_index'], not_found_idx)
    nan_array = np.full(not_found_idx.shape[0], np.nan)
    R_cat['input_index_sec'] = np.append(R_cat['input_index_sec'], nan_array)

    for gf in gal_features:
        R_cat[f'{gf}_p'] = np.append(R_cat[f'{gf}_p'], icat[gf].iloc[not_found_idx].to_numpy())
        R_cat[f'{gf}_s'] = np.append(R_cat[f'{gf}_s'], nan_array)
        
    R_cat['redshift_input_p'] = np.append(R_cat['redshift_input_p'], redshifts[not_found_idx])
    R_cat['redshift_input_s'] = np.append(R_cat['redshift_input_s'], nan_array)

    R_cat['polarization_angle'] = np.append(R_cat['polarization_angle'], nan_array)
    R_cat['distance'] = np.append(R_cat['distance'], nan_array)
    if shear != '0.0':
        R_cat['shear_angle'] = np.append(R_cat.get('shear_angle', []), nan_array)
    
    # Mark which entries had neighbors
    R_cat['neighbored'] = np.concatenate([
        np.full(len(found_idx), True),
        np.full(len(not_found_idx), False)
    ])

    leng = len(R_cat['neighbored'])

    # --- Determine Detection Status ---
    # Load CrossMatch catalog to see which input galaxies were detected
    # match_cat_path = os.path.join(path, f'case{case}_{shear}', real, f'catalogues/CrossMatch/{tile_name}_rot0_matched.feather')
    match_cat_path = os.path.join(path, f'case{case}_{shear}', real, 'catalogues/CrossMatch', f'{tile_name}_rot0_matched.feather')
    mcat = pd.read_feather(match_cat_path)

    # mcat['id_input'] contains global IDs (index_input). 
    # Check which row's index_input appears in mcat.
    detected_global_ids = mcat['id_input'].unique()
    is_detected_global = np.isin(icat['index_input'], detected_global_ids)
    
    # Convert bool array to indices of rows that are detected
    detected_row_indices = np.where(is_detected_global)[0]

    # Map current dataset rows (which refer to input_index) to detection status
    R_cat['detected'] = np.full(leng, False)
    # Check if the primary galaxy index is in the list of detected row indices
    R_cat['detected'][np.isin(R_cat['input_index'], detected_row_indices)] = True
    
    R_cat['case'] = np.full(leng, case)
    
    R_df = pd.DataFrame(data=R_cat)
    return R_df
