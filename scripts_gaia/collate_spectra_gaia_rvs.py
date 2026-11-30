"""Initial working script for APOGEE + Gaia RVS crossmatch.
"""
import os
import socket
import numpy as np
import pandas as pd
from glob import glob
from tqdm import tqdm
from astropy.io import fits
from astropy.table import Table
from collections import Counter

# Gaia RVS wavelength scale settings
N_RVS_PX = 2401
RVS_WAVE_MIN = 846
RVS_WAVE_MAX = 870
RVS_WAVE_DELTA = 0.01

# Import settings (TODO: move to YAML settings file)
MIN_SNR = 25
MIN_PARALLAX_OVER_ERROR = 10

# Settings for applying cuts to the CMD
DO_APPLY_CMD_LIMIS = True
BP_RP_BOUNDS = (0.8, 2.5)
M_G_BOUNDS = (-4, 4)

# If True, we require stars to have been observed by *both* APOGEE and Gaia
ONLY_KEEP_TARGETS_IN_APOGEE = False

# -----------------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------------
def read_single_rvs_csv(csv_fn, min_snr=None,):
    """Reads a single Gaia RVS CSV and returns the wavelengths, fluxes, sigmas,
    and an associated DataFrame.

    Parameters
    ----------
    csv_fn: str
        Filename of the csv to import. We expect these to be 'csv.gz' files.

    min_snr: float
        Minimum RVS spectrum SNR, below which we drop stars.

    Returns
    -------
    wave: 1D float array
        Wavelength array for the RVS spectra.

    fluxes, e_fluxes: 2D float array
        Flux and uncertainty arrays for the RVS spectra, of shape 
        [N_star, N_RVS_PX].

    rvs_df: pandas DataFrame
        DataFrame containing RVS info with columns ['source_id', 'solution_id',
        'ra', 'dec', 'combined_transits', 'combined_ccds', 'deblended_ccds',
        'rvs_snr'], of length [N_star].
    """
    # Import Gaia RVS CSV, with columns: ['solution_id', 'ra', 'dec', 'flux',
    # 'flux_error', 'combined_transits', 'combined_ccds', 'deblended_ccds']
    rvs_df = pd.read_csv(
        csv_fn,
        compression="gzip",
        comment="#",
        dtype={"source_id":str})
    rvs_df.set_index("source_id", inplace=True)

    # Grab the number of stars
    n_star = len(rvs_df)

    # Initalise numpy flux and uncertainty arrays
    fluxes = np.full((n_star, N_RVS_PX), np.nan)
    e_fluxes = np.full((n_star, N_RVS_PX), np.nan)

    # Extract the fluxes and uncertainties from the DataFrame, star-by-star.
    # The fluxes and uncertainties are stored as a single string (each)
    # representation of a float list (including NaNs).
    for star_i in range(n_star):
        flux_str = rvs_df.iloc[star_i]["flux"][1:-1].split(",")
        fluxes[star_i] = np.array(flux_str).astype(np.float64)

        e_flux_str = rvs_df.iloc[star_i]["flux_error"][1:-1].split(",")
        e_fluxes[star_i] = np.array(e_flux_str).astype(np.float64)

    # Drop the now unnecessary str flux and error columns
    rvs_df.drop(columns=["flux", "flux_error"], inplace=True)

    # Compute median SNR column
    snr = np.nanmedian(fluxes/e_fluxes, axis=1)
    rvs_df["rvs_snr"] = snr

    # [Optional] Make a SNR cut here
    if min_snr is not None:
        is_high_snr = snr >= min_snr

        fluxes = fluxes[is_high_snr]
        e_fluxes = e_fluxes[is_high_snr]
        rvs_df = rvs_df[is_high_snr]

    # TODO: compute an emission metric
    pass

    # Construct wavelength scale
    wave = np.arange(RVS_WAVE_MIN, RVS_WAVE_MAX+RVS_WAVE_DELTA, RVS_WAVE_DELTA)

    return wave, fluxes, e_fluxes, rvs_df


def read_all_rvs_csv(rvs_folder, min_snr=None,):
    """Imports a folder of many Gaia RVS spectra CSVs files, imports them each
    separately via repeated calls to read_single_rvs_csv, then collates them
    together into a single DataFrame and set of wave/flux/sigma arrays.

    Parameters
    ----------
    rvs_folder: str
        Folder of Gaia RVS spectra in CSV form to import.

    min_snr: float
            Minimum RVS spectrum SNR, below which we drop stars.

    Returns
    -------
    wave_1D: 1D float array
        Wavelength array of shape [n_px].

    fluxes_2D, sigmas_2D: 2D float array
        Gaia RVS flux and uncertainty arrays of shape [n_star, n_px].
    """
    # Locate all RVS files
    path_wildcard = os.path.join(rvs_folder, "*.csv.gz")
    all_csvs = glob(path_wildcard)
    all_csvs.sort()

    # Initialise interim lists to hold arrays and DataFrames from separate CSVs
    fluxes_list = []
    e_fluxes_list = []
    rvs_df_list = []

    desc = "Collating Gaia RVS csv files"

    for csv_i, csv_fn in enumerate(tqdm(all_csvs, leave=False, desc=desc)):
        wave_1D, fluxes, e_fluxes, rvs_df = read_single_rvs_csv(
            csv_fn=csv_fn, min_snr=min_snr,)

        fluxes_list.append(fluxes)
        e_fluxes_list.append(e_fluxes)
        rvs_df_list.append(rvs_df)

    # Collate all arrays and dataframes
    fluxes_2D = np.vstack(fluxes_list)
    sigmas_2D = np.vstack(e_fluxes_list)
    rvs_df = pd.concat(rvs_df_list)

    return wave_1D, fluxes_2D, sigmas_2D, rvs_df


def import_apogee_fits(apogee_fits_fn):
    """Imports an APOGEE data release fits file (e.g. DR17) as a pandas
    DataFrame. We drop all 2D columns with the exception of [X/H], e_[X/H], and
    the stellar parameter flags, which are all added as individual 1D columns,
    and drop all observations without a valid Gaia EDR3 crossmatch.

    Parameters
    ----------
    apogee_fits_fn: str
        Path to APOGEE fits file.

    Returns
    -------
    apogee_df: pandas DataFrame
        DataFrame version of APOGEE Data Release fits file with integer index.
    """
    with fits.open(apogee_fits_fn, mode="readonly") as fits_file:
        # Import the main table as a fits Table
        apogee_tab = Table(fits_file[1].data)

        # Create mask to rule out multidimensional columns
        cols = [name for name in apogee_tab.colnames
                if len(apogee_tab[name].shape) <= 1]

        # Convert to pandas and use str IDs
        dtype_dict = {"GAIAEDR3_SOURCE_ID":str}
        apogee_df = apogee_tab[cols].to_pandas().astype(dtype=dtype_dict,)

        # The APOGEE fits table stores some data as multi-dimensional columns
        # under a single column name, with the individual column names stored
        # in a separate fits HDU. These cannot simply be converted to a pandas
        # DataFrame the same as normal 1D columns can, and we must concatenate
        # these to the DataFrame ourselves later. Currently we do this for
        # [X/H] values and sigmas, and parameter flags.

        # Extract parameter flags array and convert to individual columns
        param_flags = apogee_tab["PARAMFLAG"].data
        param_flag_symbols = fits_file[3].data["PARAM_SYMBOL"][0].tolist()
        param_flag_cols = ["{}_FLAG".format(sym) for sym in param_flag_symbols]

        # Grab the element order for the [X/H] value and sigma arrays
        XX = fits_file[3].data["ELEM_SYMBOL"][0].tolist()

        # Create column names for new [X/H] and e_[X/H] columns
        XX_col = ["{}_H".format(xx) for xx in XX]
        e_XX_col = ["e_{}_H".format(xx) for xx in XX]

        # Grab [X/H] and e_[X/H] arrays from the pre-pandas fits Table
        X_H_values = apogee_tab["X_H"].data
        X_H_sigmas = apogee_tab["X_H_ERR"].data

        # Interleave [X/H] and e_[X/H] data + column names
        X_H_data = np.full((X_H_values.shape * np.array([1,2])), np.nan)
        X_H_data[:, 0::2] = X_H_values
        X_H_data[:, 1::2] = X_H_sigmas

        X_H_cols = [i for sublist in zip(XX_col, e_XX_col) for i in sublist]

        # Combine parameter flag columns with [X/H] columns
        col_names = param_flag_cols + X_H_cols
        multi_col_data = np.concatenate((param_flags, X_H_data), axis=1)

        # Add [X/H] columns back in by DataFrame concatenation
        X_H_df = pd.DataFrame(columns=col_names, data=multi_col_data)
        apogee_df = pd.concat([apogee_df, X_H_df], axis=1)

        # Drop any targets without a Gaia crossmatch, reset indexing
        has_source_id = apogee_df["GAIAEDR3_SOURCE_ID"] != "0"
        apogee_df = apogee_df[has_source_id].reset_index()

    return apogee_df


def remove_duplicates_from_apogee_dataframe(apogee_df,):
    """Removes duplicate observations from the APOGEE data release fits file
    imported via import_apogee_fits() by selecting retaining only the highest
    SNR exposure per target. The returned dataframe uses Gaia source_id as
    index. Note that N_apogee_ids > N_source_ids, and that there does not seem
    a 1:1 match between them as only removing APOGEE ID duplicates still leaves
    Gaia source_id duplicates. As such, we need to remove duplicates in Gaia.

    Parameters
    ----------
    apogee_df: pandas DataFrame
        DataFrame version of APOGEE Data Release fits file with integer index.

    Returns
    -------
    apogee_df_1x: pandas DataFrame
        As apogee_df, but now with only the highest SNR observation for each
        star and using Gaia source_id as the DataFrame index.
    """
    # Select only highest SNR row of repeat observations
    n_obs = apogee_df.shape[0]
    keep_mask = np.full(n_obs, False)
    id_checked = set()

    # Count duplicates in advance
    source_ids = apogee_df["GAIAEDR3_SOURCE_ID"].values
    dup_id_counter = Counter(source_ids)
    has_dup = np.array([dup_id_counter[aid] > 1 for aid in source_ids])

    # Loop over all rows, skipping if we've already checked this ID, and
    # selecting only the highest SNR entry for each duplicate observation.
    desc = "Selecting highest-SNR of duplicate exposures"

    # Pre-select the duplicate ids, snrs, and indices for speed
    dup_source_ids = apogee_df["GAIAEDR3_SOURCE_ID"].values[has_dup]
    dup_snrs = apogee_df["SNR"].values[has_dup]
    dup_indices = apogee_df.index.values[has_dup]

    for obs_i in tqdm(range(n_obs), desc=desc,leave=False):
        source_id = apogee_df.iloc[obs_i]["GAIAEDR3_SOURCE_ID"]

        # If we've already checked this ID, continue
        if source_id in id_checked:
            continue

        # If there's only a single exposure, no masking required
        elif dup_id_counter[source_id] == 1:
            # Flag to be kept
            keep_mask[obs_i] = True

            # Add to the set
            id_checked.add(source_id)

        # Duplicate ID, masking required
        elif dup_id_counter[source_id] > 1:
            # Just operate on the subset that are confirmed duplicates
            has_id = dup_source_ids == source_id

            # Determine observation with maximum SNR
            dup_i_max_snr = np.argmax(dup_snrs[has_id])
            obs_i_max_snr = dup_indices[has_id][dup_i_max_snr]

            # Set only the maximum to be kept
            keep_mask[obs_i_max_snr] = True

            # Add to the set
            id_checked.add(source_id)

        # Shouldn't be able to get here?
        else:
            raise Exception("Something is wrong!")

    # Use the mask to select only one observation of each star
    apogee_df_1x = apogee_df[keep_mask].copy()

    assert len(set(apogee_df_1x.index)) == len(apogee_df_1x.index)

    # Update index to Gaia source_id and return
    apogee_df_1x.rename(
        columns={"GAIAEDR3_SOURCE_ID":"source_id"}, inplace=True)
    apogee_df_1x.set_index("source_id", inplace=True)

    return apogee_df_1x


def save_to_new_apogee_fits(
    wave_1D,
    fluxes_2D,
    sigmas_2D,
    dataframe,
    label="APOGEE_DR17",
    fn_base="rvs_spectra",
    path="spectra",):
    """Saves the collated Gaia RVS wavelengths, fluxes, and uncertainties to a
    single fits file, along with the combined crossmatch between Gaia and 
    APOGEE.

    The fits file is saved as <path>/<fn_base>_<label>.fits.

    Parameters
    ----------
    wave_1D: 1D float array
        Wavelength array of shape [n_px].

    fluxes_2D, sigmas_2D: 2D float array
        Gaia RVS flux and uncertainty arrays of shape [n_star, n_px].

    dataframe: pandas DataFrame
        DataFrame of Gaia + APOGEE information, of length [n_star].
    
    label: string, default: 'APOGEE_DR17'
        Unique label for the resulting fits file.
    
    fn_base: string, default: 'rvs_spectra'
        Base string of filename.

    path: strin, default: 'spectra'
        Path to save the fits file to.
    """
    # Intialise HDU List
    hdu = fits.HDUList()

    # Sanity checking
    assert wave_1D.size == sigmas_2D.shape[1]
    assert fluxes_2D.shape == sigmas_2D.shape
    assert fluxes_2D.shape[0] == dataframe.shape[0]

    # HDU 1: wavelength scale
    wave_img =  fits.PrimaryHDU(wave_1D)
    wave_img.header["EXTNAME"] = ("WAVE_RVS", "Gaia RVS wavelength scale.")
    hdu.append(wave_img)

    # HDU 2: RVS flux values
    spec_img =  fits.PrimaryHDU(fluxes_2D)
    spec_img.header["EXTNAME"] = ("SPEC_RVS", "Gaia RVS fluxes.")
    hdu.append(spec_img)

    # HDU 3: RVS flux uncertainties
    e_spec_img =  fits.PrimaryHDU(sigmas_2D)
    e_spec_img.header["EXTNAME"] = ("SIGMA_RVS", "Gaia RVS uncertainties.")
    hdu.append(e_spec_img)

    # HDU 4: table of Gaia + APOGEE information
    obs_tab = fits.BinTableHDU(Table.from_pandas(dataframe.reset_index()))
    obs_tab.header["EXTNAME"] = ("OBS_TAB", "Dataframe of Gaia/APOGEE info.")
    hdu.append(obs_tab)
    
    # Done, save
    save_path = os.path.join(path, "{}_{}.fits".format(fn_base, label))
    hdu.writeto(save_path, overwrite=True)

# -----------------------------------------------------------------------------
# Main body
# -----------------------------------------------------------------------------
# Set paths depending on which machine we're running on
machine = socket.gethostname()

if machine == "future":
    rvs_folder = "/Users/adamrains/data/rvs/"
    gaia_fits_fn = "/Users/adamrains/data/all_rvs-result.fits"
    apogee_fits_fn = "/Users/adamrains/data/allStarLite-dr17-synspec_rev1.fits"
    fits_save_path = "spectra/"
    vb21_gc_membership_fn = "data/vb21.fits"

elif machine == "motley.anu.edu.au":
    rvs_folder = "/priv/mulga2/arains/gaia_rvs/"
    gaia_fits_fn = "/priv/mulga2/arains/gaia_rvs/all_rvs-result.fits"
    apogee_fits_fn = \
        "/priv/mulga2/arains/gaia_rvs/allStarLite-dr17-synspec_rev1.fits"
    fits_save_path = "/priv/mulga2/arains/gaia_rvs/"
    vb21_gc_membership_fn = "/priv/mulga2/arains/gaia_rvs/vb21.fits"

# Import the spectra
print("Ingesting Gaia RVS spectra...")
wave, fluxes, e_fluxes, rvs_df = read_all_rvs_csv(rvs_folder, min_snr=MIN_SNR)

# -----------------------------------------------------------------------------
# Gaia crossmatch
# -----------------------------------------------------------------------------
# Import Gaia data, convert to pandas DataFrame
with fits.open(gaia_fits_fn, mode="readonly") as fits_file:
    gaia_tab = Table(fits_file["votable"].data)
    gaia_df = gaia_tab.to_pandas().astype(dtype={"source_id":str})
    gaia_df.set_index("source_id", inplace=True)

print("Crossmatching Gaia...")
# Crossmatch spectra with main Gaia catalogue
gaia_df_cm = rvs_df.join(other=gaia_df, on="source_id", rsuffix="_2")

#-----------------------------------
# Crossmatch with Vasiliev & Baumgardt 2021 GC membership
#-----------------------------------
with fits.open(vb21_gc_membership_fn, mode="readonly") as fits_file:
    # Import table and convert to pandas dataframe with str source_id col
    vb21_df = Table(fits_file[1].data).to_pandas().astype({"source_id":str})

    vb21_df.set_index("source_id", inplace=True)

    # Select only VB21 columns
    cols_dict = {
        "memberprob":"vb21_memberprob", "cluster_name":"vb21_cluster_name"}
    vb21_df = vb21_df[cols_dict.keys()]
    vb21_df.rename(columns=cols_dict, inplace=True)

# Crossmatch
gaia_df_cm = gaia_df_cm.join(other=vb21_df, on="source_id",)

#-----------------------------------
# TODO: crossmatch with Bailer-Jones
#-----------------------------------
pass

#-----------------------------------
# Add in extra columns
#-----------------------------------
# Compute distance and M_G, TODO: use Bailer-Jones distances
dist = 1000 / gaia_df_cm["parallax"].values
e_dist = gaia_df_cm["parallax_error"].values
M_G = gaia_df_cm["phot_g_mean_mag"].values - 5*np.log10(dist/10)
BP_RP = gaia_df_cm["bp_rp"].values 

# Create new columns to add back to DataFrame
new_cols = [
    pd.Series(dist, index=gaia_df_cm.index, name="dist"),
    pd.Series(e_dist, index=gaia_df_cm.index, name="e_dist"),
    pd.Series(M_G, index=gaia_df_cm.index, name="M_G"),]

#-----------------------------------
# Quality and [Optional] Sample cuts
#-----------------------------------
# [Optional] Apply cuts in BP-RP - M_G space
if DO_APPLY_CMD_LIMIS:
    within_BP_RP_lims = np.logical_and(
        BP_RP > BP_RP_BOUNDS[0], BP_RP < BP_RP_BOUNDS[1])

    within_M_G_lims = np.logical_and(
        M_G > M_G_BOUNDS[0], M_G < M_G_BOUNDS[1])

else:
    within_BP_RP_lims = np.full(gaia_df_cm.shape[0], True)
    within_M_G_lims = np.full(gaia_df_cm.shape[0], True)

# Parallax quality cut
has_good_plx = \
    gaia_df_cm["parallax_over_error"].values > MIN_PARALLAX_OVER_ERROR

# Create a combined mask
star_is_selected = np.all(
    [has_good_plx, within_BP_RP_lims, within_M_G_lims], axis=0)

# Add in newly computed coclumns and mask the result
gaia_df_cm = pd.concat([gaia_df_cm]+new_cols, axis=1)[star_is_selected]
fluxes_2D = fluxes[star_is_selected,:]
sigmas_2D = e_fluxes[star_is_selected,:]

# -----------------------------------------------------------------------------
# APOGEE import
# -----------------------------------------------------------------------------
# Import APOGEE fits and remove duplicates
print("Importing and preparing APOGEE data...")

apogee_df = import_apogee_fits(apogee_fits_fn)

apogee_df_1x = remove_duplicates_from_apogee_dataframe(apogee_df)

# -----------------------------------------------------------------------------
# Crossmatch Gaia fits and APOGEE fits
# -----------------------------------------------------------------------------
print("Crossmatching Gaia x APOGEE...")
# Crossmatch spectra with APOGEE catalogue
apogee_df_cm = gaia_df_cm.join(
    other=apogee_df_1x, on="source_id", rsuffix="_2")

# [Optional] Apply quality cuts
if ONLY_KEEP_TARGETS_IN_APOGEE:
    keep_mask = ~np.isnan(apogee_df_cm["FE_H"].values)
else:
    keep_mask = np.full(apogee_df_cm.shape[0], True)

gaia_df_cut = apogee_df_cm[keep_mask]

# Apply to fluxes
fluxes_2D = fluxes_2D[keep_mask,:]
sigmas_2D = sigmas_2D[keep_mask,:]

# Save
label = "APOGEE_DR17_SNR{}".format(MIN_SNR)
save_to_new_apogee_fits(
    wave,fluxes_2D, sigmas_2D, gaia_df_cut, path=fits_save_path, label=label,)
