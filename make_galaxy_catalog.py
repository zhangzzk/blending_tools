"""
Galaxy Catalogue Generation Script.

This script processes a base galaxy catalogue to generate input catalogues 
and configuration files for image simulations. It handles:
1. Loading and converting the base catalogue (ellipticity to q/phi).
2. Generating random realizations of galaxy properties (positions, shears).
3. Writing the simulation input catalogues (feather files).
4. Creating the corresponding simulation configuration files (.ini).
5. Generating the noise configuration file.
"""

import os
import re
import csv
import argparse
import numpy as np
import pandas as pd
from tqdm import trange

# Try importing cosmic_toolbox, warn if missing
try:
    from cosmic_toolbox import arraytools as at
except ImportError:
    print("Warning: cosmic_toolbox not found. `load_base_catalog` will fail if not mocked or environment is incorrect.")

# --- Configuration ---
WORK_PATH = '/home/z/Zekang.Zhang'
BASE_CAT_PATH = "/project/ls-gruen/users/zekang.zhang/cats/galsbi/f24_0_r_ucat.gal.cat"
OUTPUT_PATH = '/project/ls-gruen/users/zekang.zhang/proj2_sims/galsbi_f24/'
BASE_CONFIG_PATH = '/home/z/Zekang.Zhang/base_sim_config.ini'


# --- Helper Functions ---

def e1e2_to_q_phi(e1, e2):
    """
    Convert distortion ellipticity (e1, e2) to
    axis ratio q = b/a and position angle phi (radians).
    
    Formula: e = (1 - q^2)/(1 + q^2) * exp(2i*phi)
    """
    # ellipticity amplitude
    e = np.hypot(e1, e2)  # sqrt(e1^2 + e2^2)
    e = np.clip(e, 0, 0.999999999)  # avoid division by zero or negative q^2

    # axis ratio
    q = np.sqrt((1 - e) / (1 + e))

    # position angle
    phi = 0.5 * np.arctan2(e2, e1)

    return q, phi


def load_and_process_base_catalog(path=BASE_CAT_PATH):
    """
    Load the base galaxy catalogue and perform initial processing/conversion.
    """
    print(f"Loading base catalog from {path}...")
    gal_cat = at.rec2pd(at.load_hdf(path))
    
    # Rename columns to standardized names
    gal_cat = gal_cat[['sersic_n', 'int_mag', 'int_r50_arcsec', 'z', 'e1', 'e2']].rename(columns={
        'sersic_n': 'shape/sersic_n',
        'int_mag': 'sdss_r',
        'int_r50_arcsec': 'Re_arcsec',
        'z': 'redshift',
    })

    # Convert shapes
    BA, angle = e1e2_to_q_phi(gal_cat['e1'], gal_cat['e2'])
    gal_cat['BA'] = BA
    gal_cat['angle'] = angle

    # Adjustments
    gal_cat['angle'] = gal_cat['angle'] / np.pi * 180 + 90 # convert to degrees
    gal_cat['Re_arcsec'] /= np.sqrt(gal_cat['BA']) # convert to elliptical radius

    # Cuts
    gal_cat = gal_cat.loc[
        (gal_cat['BA'] > 0.05) & (gal_cat['BA'] < 1.0) &
        (gal_cat['sdss_r'] < 28) & (gal_cat['sdss_r'] > 0) &
        (gal_cat['Re_arcsec'] < 5.) & (gal_cat['Re_arcsec'] > 0.01) &
        (gal_cat['shape/sersic_n'] < 6.) & (gal_cat['shape/sersic_n'] > 0.5)
    ].reset_index(drop=True)

    # Calculate density
    cat_area = 5.968310365946076
    n_degree2 = gal_cat.shape[0] / cat_area
    print(f"Number density: {n_degree2 / 60**2:.2f} arcmin^-2")
    
    return gal_cat, n_degree2


def generate_catalog_realization(gal_cat, num_sim, seed, g, shear_type='constant'):
    """
    Generate a single realization of a galaxy catalogue with random sampling and applied shear.
    """
    rng = np.random.RandomState(seed)
    idx = rng.choice(gal_cat.index.values, size=num_sim, replace=True)
    
    # Extract properties
    mag_CAT = gal_cat['sdss_r'].iloc[idx].to_numpy()
    n_CAT = gal_cat['shape/sersic_n'].iloc[idx].to_numpy()
    Re_CAT = gal_cat['Re_arcsec'].iloc[idx].to_numpy()
    BA_CAT = gal_cat['BA'].iloc[idx].to_numpy()
    z_CAT = gal_cat['redshift'].iloc[idx].to_numpy()
    Ang_CAT = gal_cat['angle'].iloc[idx].to_numpy()
    
    # Random Positions (1 square degree)
    ra_CAT = rng.uniform(low=180, high=181, size=num_sim)
    dec_CAT = rng.uniform(low=0, high=1, size=num_sim)

    # Apply Shear
    g_CAT = np.zeros((num_sim, 2))
    
    if shear_type == 'constant':
        # Apply shear to the second half of the catalogue (Cancellation Method)
        angles = rng.uniform(low=0, high=np.pi, size=int(num_sim / 2))
        g_CAT[int(num_sim / 2):, 0] = g * np.sin(2 * angles)
        g_CAT[int(num_sim / 2):, 1] = g * np.cos(2 * angles)
    
    cat = {
        'index': np.arange(0, num_sim),
        'cata_idx': idx,
        'RA': ra_CAT,
        'DEC': dec_CAT,
        'g1': g_CAT[:, 0],
        'g2': g_CAT[:, 1],
        'position_angle': Ang_CAT,
        'redshift': z_CAT,
        'Re': Re_CAT,
        'axis_ratio': BA_CAT,
        'sersic_n': n_CAT,
        'r': mag_CAT
    }

    return pd.DataFrame(data=cat)


def write_config_file(suffix, g, path=OUTPUT_PATH, base_config_path=BASE_CONFIG_PATH, file_name_cat=None):
    """
    Read base config, substitute paths, and write new config file.
    """
    with open(base_config_path, 'r') as f:
        content = f.read()

    # Regex substitutions
    # Output Directory
    content = re.sub(
        r'(\[Paths\]([^\[])*out_dir\s=\s+).*', 
        r'\1%s' % (path + f'case{suffix}_{g:.1f}'), 
        content
    )
    # Temp Directory
    content = re.sub(
        r'(\[Paths\]([^\[])*tmp_dir\s=\s+).*', 
        r'\1%s' % (path + f'case{suffix}_{g:.1f}_tmp'), 
        content
    )
    # Galaxy Catalogue File
    content = re.sub(
        r'(\[GalInfo\]([^\[])*cata_file\s=\s+).*', 
        r'\1%s' % file_name_cat, 
        content
    )
    # Noise Catalogue File
    content = re.sub(
        r'(\[NoiseInfo\]([^\[])*cata_file\s=\s+).*', 
        r'\1%s' % (path + 'noise.csv'), 
        content
    )

    output_config = path + f'sim_config_case{suffix}_{g:.1f}.ini'
    with open(output_config, 'w') as f:
        f.write(content)
    
    return output_config


def write_noise_file(path=OUTPUT_PATH):
    """
    Write the noise configuration CSV file.
    """
    labels = ['label', 'rmsExpo_r', 'InputSeeing_r', 'InputBeta_r', 'seeing_e1_r', 'seeing_e2_r', 'chip_id', 'expo_id']
    sky_names = ['180.0_-0.5', '181.0_-0.5', '180.0_0.5', '181.0_0.5']
    
    noise_file = os.path.join(path, 'noise.csv')
    
    with open(noise_file, 'w', newline='') as csvfile:
        spamwriter = csv.writer(csvfile, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)
        # Header
        spamwriter.writerow(labels)
        # Rows
        for name in sky_names:
            line = [name, 6., 0.6, 2.4, 0., 0., 0, 0]
            spamwriter.writerow([str(l) for l in line])
    
    print(f"Noise file written to {noise_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate Galaxy Catalogues for Simulation.")
    parser.add_argument('--num-reals', type=int, default=200, help='Number of realizations per shear case.')
    parser.add_argument('--offset', type=int, default=0, help='Starting index offset for realizations.')
    parser.add_argument('--path', type=str, default=OUTPUT_PATH, help='Output path.')
    
    args = parser.parse_args()
    
    # 1. Load and process base catalogue
    gal_cat, n_degree2 = load_and_process_base_catalog()
    
    # 2. Determine number of galaxies per simulation (even number)
    num_sim = int(n_degree2 / 2) * 2 
    print(f"Galaxies per simulation: {num_sim}")

    # 3. Generate Noise File
    write_noise_file(args.path)

    # 4. Loop over shear cases and realizations
    shear_values = [0.0, 0.1]
    
    for g in shear_values:
        print(f"Processing shear g={g}...")
        for i in trange(args.offset, args.offset + args.num_reals, desc=f"Shear {g}"):
            
            suffix = i 
            seed = suffix + 123
            
            # Generate Catalogue Data
            df = generate_catalog_realization(gal_cat, num_sim, seed, g)
            
            # Save Feather File
            file_name = args.path + f'gals{suffix}_{g:.1f}.feather'
            df.to_feather(file_name)
            
            # Write Config File
            write_config_file(suffix, g, path=args.path, file_name_cat=file_name)

    print("Done.")

if __name__ == "__main__":
    main()