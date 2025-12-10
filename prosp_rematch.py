"""
Prospector Rematching Script.

This script generates synthetic galaxy parameters based on Prospector Beta priors
and matches them to an existing catalogue using K-Nearest Neighbors (KDTree) 
to assign magnitudes and morphology, adding stochastic noise.
"""

import pandas as pd
import numpy as np
import multiprocess as mp
from scipy.spatial import KDTree

# Prospector imports
try:
    from prospect.models import priors_beta, priors, templates, transforms
except ImportError:
    print("Warning: prospect package not found. Prospector functionality will fail.")

# Constants
DEFAULT_CAT_PATH = '/project/ls-gruen/users/zekang.zhang/cats/pbeta_1M_Kroupa_Wang23_fiducial_corr.feather'
OUTPUT_BASE_PATH = '/project/ls-gruen/users/zekang.zhang/cats/pbeta_1M_Kroupa_Wang23_fiducial_rematched_{}.feather'


def draw_samples_prospector_beta_prior(max_z, seed):
    """
    Draw a single sample from Prospector Beta priors.
    """
    np.random.seed(seed)
    
    NzSFHprior = priors_beta.NzSFH(
        zred_mini=0.01, zred_maxi=np.round(max_z, 2),
        mass_mini=8.0, mass_maxi=12.5,
        z_mini=-1.98, z_maxi=0.19, logsfr_ratio_mini=-5.0, logsfr_ratio_maxi=5.0,
        logsfr_ratio_tscale=0.3, nbins_sfh=7, const_phi=True
    )
    
    NzSFHprior_sample = NzSFHprior.sample()
    redshift = NzSFHprior_sample[0]
    total_stellar_mass_formed = NzSFHprior_sample[1]
    stellar_metallicity = NzSFHprior_sample[2]
    ratio_sfr_adj_log_time_bins = NzSFHprior_sample[3:]
    
    gas_metallicity = priors.TopHat(mini=-2, maxi=0.5).sample()[0]
    gas_ionization = -2.
    power_law_index_calzetti = priors.TopHat(mini=-1.0, maxi=0.4).sample()[0]
    
    diffuse_dust_opt_depth = priors.FastTruncatedNormal(a=0, b=4, mu=0.3, sig=1).sample()
    ratio_birth_diffuse_dust = priors.FastTruncatedNormal(a=0, b=2, mu=1, sig=0.3).sample()
    birth_cloud_dust_opt_depth = ratio_birth_diffuse_dust * diffuse_dust_opt_depth
    
    frac_agn_luminosity = priors.LogUniform(mini=1e-05, maxi=3.0).sample()[0]
    agn_dust_torus_opt_depth = priors.LogUniform(mini=5.0, maxi=150.0).sample()[0]
    
    dust_emission_umin = priors.TopHat(mini=0.1, maxi=15).sample()[0]
    dust_emission_gammae = priors.TopHat(mini=0.0, maxi=0.15).sample()[0]
    dust_emission_qpah = priors.FastTruncatedNormal(a=0, b=7, mu=2, sig=2).sample()
    
    # Convert "ratio_sfr_adj_log_time_bins" to actual SFHs
    prospector_beta_model_params = templates.TemplateLibrary["beta"]
    agebins = transforms.zred_to_agebins_pbeta(
        zred=np.array([redshift]),
        agebins=prospector_beta_model_params['agebins']['init']
    )
    allsfhs = transforms.logsfr_ratios_to_sfrs(
        logmass=total_stellar_mass_formed,
        logsfr_ratios=ratio_sfr_adj_log_time_bins,
        agebins=agebins
    )
    
    return (redshift, total_stellar_mass_formed, stellar_metallicity, allsfhs,
            gas_metallicity, gas_ionization, power_law_index_calzetti, diffuse_dust_opt_depth,
            ratio_birth_diffuse_dust, birth_cloud_dust_opt_depth, frac_agn_luminosity,
            agn_dust_torus_opt_depth, dust_emission_umin, dust_emission_gammae, dust_emission_qpah)


def kdt_neighbor_finder(cat1, cat2, features=['redshift'], normalize=False, r_min=0, r_max=10, k=1):
    """
    Find nearest neighbors in feature space between two catalogs using KDTree.
    """
    # Avoid modifying the original catalogs
    icat1 = cat1.copy()
    icat2 = cat2.copy()
    
    if normalize:
        for kk in features:
            if kk in [f'sfr_{i}' for i in range(7)]:
                # Log transform flux-like quantities?
                # Note: code uses log on 'sfr_X' columns specifically
                icat1[kk] = np.log(icat1[kk])
                icat2[kk] = np.log(icat2[kk])
            
            # Stanardize by std of cat2
            std_val = np.std(icat2[kk])
            if std_val > 0:
                icat1[kk] /= std_val
                icat2[kk] /= std_val
    
    sec_pos = icat2[features].to_numpy()
    pri_pos = icat1[features].to_numpy()
    
    kdt_in = KDTree(sec_pos)
    dst, ind = kdt_in.query(pri_pos, k=k, distance_upper_bound=r_max, workers=-1)

    # Filter invalid matches
    valid_mask = (ind.reshape(-1) != sec_pos.shape[0]) & (dst.reshape(-1) > r_min)
    found_idx = np.where(valid_mask)[0]
    
    idx1 = np.repeat(np.arange(0, icat1.shape[0]), k)[found_idx] # Indices in cat1
    idx2 = ind.reshape(-1)[found_idx] # Indices in cat2
    
    return idx1, idx2, dst.reshape(-1)[found_idx]


def add_stochacity(values, err_std, seed=0):
    """Add Gaussian noise to values."""
    rng = np.random.RandomState(seed)
    new_values = rng.normal(loc=values, scale=err_std)
    return new_values


def generate_cat(n_samples, seeds, njobs=1):
    """
    Generate synthetic catalog by sampling priors and matching to existing reference catalog.
    """
    maximum_redshift = 3.
    input_values = np.full(n_samples, maximum_redshift)

    # Parallel generation of Prospector samples
    with mp.Pool(njobs) as pool:
        results = pool.starmap(draw_samples_prospector_beta_prior, zip(input_values, seeds))
    
    # Check results structure
    results = np.array(results, dtype=object)
    
    prosp_cat = {
        'redshift': results[:, 0].astype(np.float32),
        'total_stellar_mass_formed': results[:, 1].astype(np.float32),
        'stellar_metallicity': results[:, 2].astype(np.float32),
    }

    # Handle SFH array (column 3)
    allsfhs = np.array(results[:, 3].tolist())
    for i in range(allsfhs.shape[1]):
        prosp_cat[f'sfr_{i}'] = allsfhs[:, i]

    param_names = [
        ('gas_metallicity', 4), ('gas_ionization', 5), ('power_law_index_calzetti', 6),
        ('diffuse_dust_opt_depth', 7), ('ratio_birth_diffuse_dust', 8),
        ('birth_cloud_dust_opt_depth', 9), ('frac_agn_luminosity', 10),
        ('agn_dust_torus_opt_depth', 11), ('dust_emission_umin', 12),
        ('dust_emission_gammae', 13), ('dust_emission_qpah', 14)
    ]
    
    for name, idx in param_names:
        prosp_cat[name] = results[:, idx].astype(np.float32)

    prosp_df = pd.DataFrame(data=prosp_cat)
    
    # Load reference catalog
    cat = pd.read_feather(DEFAULT_CAT_PATH)

    indice_names = [
        'redshift', 'total_stellar_mass_formed', 'power_law_index_calzetti', 
        'sfr_0', 'sfr_1', 'sfr_2', 'sfr_3', 'sfr_4', 'sfr_5', 'sfr_6',
        'diffuse_dust_opt_depth', 'birth_cloud_dust_opt_depth'
    ]

    # Find neighbors
    idx1, idx2, dist = kdt_neighbor_finder(prosp_df, cat, features=indice_names, 
                                          normalize=True, r_max=1., k=1)

    # Construct new catalog
    new_df = prosp_df.iloc[idx1].reset_index(drop=True).copy()
    
    mag_names = ['sdss_u', 'sdss_g', 'sdss_r', 'sdss_i', 
                 'vista_Z', 'vista_Y', 'vista_J', 'vista_H', 'vista_K']
    morphology_names = ['Re_arcsec', 'shape/sersic_n', 'BA']
    
    # Append magnitudes and morphology from matched neighbors
    new_df[morphology_names + mag_names] = cat[morphology_names + mag_names].iloc[idx2].values

    # Errors Definitions
    # Magnitude errors (3 cols: mean, median, std) -> taking mean column [0]
    mag_errors = np.array([
        0.39315984, 0.33849522, 0.23179257,
        0.12496625, 0.10067095, 0.103872195,
        0.068006605, 0.058217626, 0.047027588,
        0.17355178, 0.12512629, 0.16196525,
        0.12368588, 0.0897914, 0.1309343,
        0.22704859, 0.159579, 0.24536395,
        0.16113351, 0.120537, 0.17321911,
        0.37406108, 0.252501, 0.41059417,
        0.32100904, 0.217658, 0.34331185
    ]).reshape(-1, 3)[:, 0]

    morpho_errors = np.array([
        0.0020688735, 0.001, 0.0074842605,
        0.08246108, 0.06, 0.06782217,
        0.017142141, 0.01, 0.0127431955
    ]).reshape(-1, 3)[:, 0]

    # Add stochasticity
    for i, col in enumerate(mag_names):
        new_df[col] = add_stochacity(new_df[col], mag_errors[i], seed=0)

    for i, col in enumerate(morphology_names):
        new_df[col] = add_stochacity(new_df[col], morpho_errors[i], seed=0)
        
    return new_df


def main():
    # Parameters (could be args)
    i_file = 3
    n_chunck = 1
    per_chunck = 50_000_000
    njobs = 50
    
    for i in range(n_chunck):
        print(f"Processing chunk {i+1}/{n_chunck}...")
        seeds = np.arange(0, per_chunck) + per_chunck * i + i_file * 50_000_000
        new_df_ = generate_cat(per_chunck, seeds, njobs=njobs)

        if i == 0:
            new_df = new_df_
        else:
            new_df = pd.concat((new_df, new_df_), ignore_index=True)

    output_file = OUTPUT_BASE_PATH.format(i_file)
    new_df.to_feather(output_file)
    print(f"Saved to {output_file}")


if __name__ == "__main__":
    main()