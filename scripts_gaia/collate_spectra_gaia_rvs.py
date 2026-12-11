"""Script to prepare a collated fits file of the Gaia source catalogue, RVS
spectra, and APOGEE stellar parameters. This script works with either Gaia DR3
or DR4, though there are differences between the two implementations.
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

# Option to import either DR3 or DR4
GAIA_DATA_RELEASE = 4

# Gaia RVS wavelength scale settings
if GAIA_DATA_RELEASE == 3:
    N_RVS_PX = 2401
    RVS_WAVE_MIN = 846
    RVS_WAVE_MAX = 870
    RVS_WAVE_DELTA = 0.01

elif GAIA_DATA_RELEASE == 4:
    N_RVS_PX = 961
    RVS_WAVE_MIN = 846
    RVS_WAVE_MAX = 870
    RVS_WAVE_DELTA = 0.025

# Import settings (TODO: move to YAML settings file)
MIN_SNR = 30
MIN_PARALLAX_OVER_ERROR = 5
RUWE_MAX = 1.1

# Settings for applying cuts to the CMD
DO_APPLY_CMD_LIMIS = True
BP_RP_BOUNDS = (0.8, 2.5)
M_G_BOUNDS = (-4, 4)

# Gaia DR4 only
FRAC_EMISSION_LINE_MAX = 0
FRAC_DOUBLE_LINED_MAX = 0
ASTROMETRIC_GOF_AL_MAX = 3

# If True, we require stars to have been observed by *both* APOGEE and Gaia
ONLY_KEEP_TARGETS_IN_APOGEE = False

# Filenames to drop from the APOGEE fits file
APOGEE_COLUMNS_TO_DROP = [
    'GAIAEDR3_PARALLAX', 'GAIAEDR3_PARALLAX_ERROR', 'GAIAEDR3_PMRA',
    'GAIAEDR3_PMRA_ERROR', 'GAIAEDR3_PMDEC', 'GAIAEDR3_PMDEC_ERROR',
    'GAIAEDR3_PHOT_G_MEAN_MAG', 'GAIAEDR3_PHOT_BP_MEAN_MAG',
    'GAIAEDR3_PHOT_RP_MEAN_MAG', 'GAIAEDR3_DR2_RADIAL_VELOCITY',
    'GAIAEDR3_DR2_RADIAL_VELOCITY_ERROR', 'GAIAEDR3_R_MED_GEO',
    'GAIAEDR3_R_LO_GEO', 'GAIAEDR3_R_HI_GEO', 'GAIAEDR3_R_MED_PHOTOGEO',
    'GAIAEDR3_R_LO_PHOTOGEO', 'GAIAEDR3_R_HI_PHOTOGEO',]

# -----------------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------------
def read_single_rvs_csv(csv_fn, min_snr=None,):
    """Reads a single Gaia RVS CSV and returns the wavelengths, fluxes, sigmas,
    and an associated DataFrame.

    This function is required for opening Gaia DR3 RVS spectra, which are
    stored as csv.gz files.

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


def read_single_rvs_parquet(parquet_fn, selected_source_ids):
    """Reads a single Gaia RVS parquet file and returns the wavelengths,
    fluxes, sigmas, and an associated DataFrame. We use a set of provided Gaia 
    source_ids to select only a subsample of all total stars. It is assumed
    that this set already incorporates a SNR cut if required.

    This function is required for opening Gaia DR4 RVS spectra, which are
    stored as parquet files.

    Parameters
    ----------
    parquet_fn: str
        Filename of the parquet to import.

    selected_source_ids: set of str
        set() of str Gaia source_ids to accept from parquet_fn. Checking set
        membership is much faster than a list.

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
    # Import Gaia RVS parquet
    rvs_df = pd.read_parquet(parquet_fn,)

    # Convert source_id to str, set as index
    rvs_sids = np.array([str(sid) for sid in rvs_df["source_id"].values])
    rvs_df["source_id"] = rvs_sids
    rvs_df.set_index("source_id", inplace=True)

    # Continue only with the subsample of stars that pass our quality cuts,
    # that is the set() of str source_ids.
    is_selected = np.array([sid in selected_source_ids for sid in rvs_sids])
    rvs_df = rvs_df[is_selected]

    # Initalise numpy flux and uncertainty arrays
    fluxes = np.stack(rvs_df["flux"])
    e_fluxes = np.stack(rvs_df["flux_error"])

    # Drop the now unnecessary str flux and error columns, as well as the two
    # other array columns.
    rvs_df.drop(
        columns=["flux", "flux_error", "index", "combined_ccd_in_index"],
        inplace=True)

    # Construct wavelength scale
    wave = np.arange(RVS_WAVE_MIN, RVS_WAVE_MAX+RVS_WAVE_DELTA, RVS_WAVE_DELTA)

    return wave, fluxes, e_fluxes, rvs_df


def read_all_rvs_parquets(rvs_folder, selected_source_ids,):
    """Imports a folder of many Gaia RVS spectra parquet files, imports them
    each separately via repeated calls to read_single_rvs_parquet, then
    collates them together into a single DataFrame and set of wave/flux/sigma
    arrays.

    Any cuts are made using the provided set() of source_ids.

    Parameters
    ----------
    rvs_folder: str
        Folder of Gaia RVS spectra in CSV form to import.

    selected_source_ids: set of str
        set() of str Gaia source_ids to accept from parquet_fn. Checking set
        membership is much faster than a list.

    Returns
    -------
    wave_1D: 1D float array
        Wavelength array of shape [n_px].

    fluxes_2D, sigmas_2D: 2D float array
        Gaia RVS flux and uncertainty arrays of shape [n_star, n_px].
    """
    # Locate all RVS files
    path_wildcard = os.path.join(rvs_folder, "*.parquet")
    all_parquets = glob(path_wildcard)
    all_parquets.sort()

    # Initialise interim lists to hold arrays and DataFrames from separate CSVs
    fluxes_list = []
    e_fluxes_list = []
    rvs_df_list = []

    desc = "Collating Gaia RVS parquet files"

    for pq_i, pq_fn in enumerate(tqdm(all_parquets, leave=False, desc=desc)):
        wave_1D, fluxes, e_fluxes, rvs_df = read_single_rvs_parquet(
            parquet_fn=pq_fn, selected_source_ids=selected_source_ids,)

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


def write_table_to_existing_fits(fn, df, ext_name, ext_desc,):
    """Appends a new (or updates an existing) fits Table HDU.

    Parameters
    ----------
    fn: str
        Filepath and name of the fits file.

    df: pandas DataFrame
        Pandas DataFrame to save as a new fits Table HDU.

    ext_name, ext_desc: str
        The name and description of the table extension.
    """
    with fits.open(fn, mode="update") as fits_file:
        # Update table
        if ext_name in fits_file:
            astropy_tab = Table.from_pandas(df.reset_index())
            #convert_1e20_to_nans(astropy_tab)

            fits_tab = fits.BinTableHDU(astropy_tab)
            fits_file[ext_name].data = fits_tab.data

        # Save for the first time
        else:
            astropy_tab = Table.from_pandas(df.reset_index())
            #convert_1e20_to_nans(astropy_tab)

            fits_tab = fits.BinTableHDU(astropy_tab)
            fits_tab.header["EXTNAME"] = (ext_name, ext_desc)
            fits_file.append(fits_tab)
        
        fits_file.flush()


def write_image_to_existing_fits(fn, data, ext_name, ext_desc,):
    """Appends a new (or updates an existing) fits image HDU.

    Parameters
    ----------
    fn: str
        Filepath and name of the fits file.

    data: numpy array
        Array to save as a new fits image HDU.

    ext_name, ext_desc: str
        The name and description of the image extension.
    """
    with fits.open(fn, mode="update") as fits_file:
        # Update image
        if ext_name in fits_file:
            fits_file[ext_name].data = data
            fits_file.flush()

        # Save image for the first time
        else:
            fits_img = fits.PrimaryHDU(data)

            fits_img.header["EXTNAME"] = (ext_name, ext_desc)
            fits_file.append(fits_img)
        
        fits_file.flush()
 

def save_combined_fits(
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

    path: string, default: 'spectra'
        Path to save the fits file to.
    """
    # Sanity checking
    assert wave_1D.size == sigmas_2D.shape[1]
    assert fluxes_2D.shape == sigmas_2D.shape
    assert fluxes_2D.shape[0] == dataframe.shape[0]

    # To prevent memory issues, we want to add to and save the fits file one
    # HDU at a time. We start with the wavelength scale, which initialises the
    # fits file.
    save_path = os.path.join(path, "{}_{}.fits".format(fn_base, label))

    # HDU 1: wavelength scale
    hdu = fits.HDUList()
    wave_img =  fits.PrimaryHDU(wave_1D)
    wave_img.header["EXTNAME"] = ("WAVE_RVS", "Gaia RVS wavelength scale.")
   
    hdu.append(wave_img)
    hdu.writeto(save_path, overwrite=True)

    # Now go one by one for each of the other HDUs
    # HDU 2: RVS flux values
    write_image_to_existing_fits(
        save_path, fluxes_2D, "SPEC_RVS", "Gaia RVS fluxes.")

    # HDU 3: RVS flux uncertainties
    write_image_to_existing_fits(
        save_path, sigmas_2D, "SIGMA_RVS", "Gaia RVS uncertainties.")

    # HDU 4: table of Gaia + APOGEE information
    write_table_to_existing_fits(
        save_path, dataframe, "OBS_TAB", "Dataframe of Gaia/APOGEE info.")

    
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
    if GAIA_DATA_RELEASE == 3:
        rvs_folder = "/priv/mulga2/arains/gaia_rvs/"
        gaia_fits_fn = "/priv/mulga2/arains/gaia_rvs/all_rvs-result.fits"
        fits_save_path = "/priv/mulga2/arains/gaia_rvs/"

    elif GAIA_DATA_RELEASE == 4:
        rvs_folder = "/priv/mulga2/arains/gaia_rvs_dr4/"
        gaia_fits_fn = \
           "/priv/mulga2/arains/gaia_rvs_dr4/gaia_dr4_rvs_join_snr_gte_25.fits"
        fits_save_path = "/priv/mulga2/arains/gaia_rvs_dr4/"

    apogee_fits_fn = \
        "/priv/mulga2/arains/gaia_rvs/allStarLite-dr17-synspec_rev1.fits"
    vb21_gc_membership_fn = "/priv/mulga2/arains/gaia_rvs/vb21.fits"

# -----------------------------------------------------------------------------
# Import main Gaia source catalogue and do quality cuts
# -----------------------------------------------------------------------------
# Import Gaia data, convert to pandas DataFrame
with fits.open(gaia_fits_fn, mode="readonly") as fits_file:
    print("Importing Gaia all-source...")
    gaia_tab = Table(fits_file["votable"].data)
    gaia_df = gaia_tab.to_pandas().astype(dtype={"source_id":str})
    gaia_df.set_index("source_id", inplace=True)

#-----------------------------------
# Remove duplicates
#-----------------------------------
# A source might have been merged into one star, or split into multiple, across
# Gaia DR3 and DR4. This means that the crossmatch with the neighbour catalogue
# on the Gaia archive will produce duplicate rows stemming from these cases.
# While there is likely a better long-term solution than just removing these
# duplicates, our HACK for now is to do simply that for convenience.
if GAIA_DATA_RELEASE == 4:
    print("Removing duplicates in Gaia DR4...")
    counter_source_id_dr4 = Counter(gaia_df.index.values)
    has_dup_dr4_id = np.array([
        counter_source_id_dr4[sid] > 1 for sid in gaia_df.index.values])

    counter_source_id_dr3 = Counter(gaia_df["dr3_source_id"].values)
    has_dup_dr3_id = np.array([
            counter_source_id_dr3[sid] > 1 
            for sid in gaia_df["dr3_source_id"].values])

    has_cross_dr_source_id_confusion = np.logical_or(
        has_dup_dr4_id, has_dup_dr3_id)
else:
    has_cross_dr_source_id_confusion = np.full(gaia_df.shape[0], False)

#-----------------------------------
# Add in extra columns
#-----------------------------------
# Compute distance and M_G, TODO: use Bailer-Jones distances
dist = 1000 / gaia_df["parallax"].values
e_dist = gaia_df["parallax_error"].values
M_G = gaia_df["phot_g_mean_mag"].values - 5*np.log10(dist/10)
BP_RP = gaia_df["bp_rp"].values 

# Create new columns to add back to DataFrame
new_cols = [
    pd.Series(dist, index=gaia_df.index, name="dist"),
    pd.Series(e_dist, index=gaia_df.index, name="e_dist"),
    pd.Series(M_G, index=gaia_df.index, name="M_G"),]

#-----------------------------------
# [Optional] CMD cut
#-----------------------------------
print("Making quality cuts...")
# [Optional] Apply cuts in BP-RP - M_G space
if DO_APPLY_CMD_LIMIS:
    within_BP_RP_lims = np.logical_and(
        BP_RP > BP_RP_BOUNDS[0], BP_RP < BP_RP_BOUNDS[1])

    within_M_G_lims = np.logical_and(
        M_G > M_G_BOUNDS[0], M_G < M_G_BOUNDS[1])

else:
    within_BP_RP_lims = np.full(gaia_df.shape[0], True)
    within_M_G_lims = np.full(gaia_df.shape[0], True)

#-----------------------------------
# [Optional] Quality cuts
#-----------------------------------
has_good_plx = \
    gaia_df["parallax_over_error"].values > MIN_PARALLAX_OVER_ERROR

has_good_ruwe = gaia_df["ruwe"].values < RUWE_MAX

# Gaia DR4 specific cuts
if GAIA_DATA_RELEASE == 4:
    has_threshold_rvs_SNR = gaia_df["rvs_spec_sig_to_noise"].values >= MIN_SNR

    below_emission_threshold = \
        gaia_df["fraction_emission_lines"].values <= FRAC_EMISSION_LINE_MAX

    below_double_lined_threshold = \
        gaia_df["fraction_double_lined"].values <= FRAC_DOUBLE_LINED_MAX

    below_astrometric_gof_threshold = \
        gaia_df["astrometric_gof_al"].values < ASTROMETRIC_GOF_AL_MAX

# Default to True if not using DR4
else:
    has_threshold_rvs_SNR = np.full(len(gaia_df), True)
    below_emission_threshold = np.full(len(gaia_df), True)
    below_double_lined_threshold = np.full(len(gaia_df), True)
    below_astrometric_gof_threshold = np.full(len(gaia_df), True)

# Create a combined mask
star_is_selected = np.all(
    [~has_cross_dr_source_id_confusion,
     within_BP_RP_lims,
     within_M_G_lims,
     has_threshold_rvs_SNR,
     has_good_plx,
     has_good_ruwe,
     below_emission_threshold,
     below_double_lined_threshold,
     below_astrometric_gof_threshold,], axis=0)

n_selected = np.sum(star_is_selected)
print("{:0.0f}/{:0.0f} ({:0.2f}%) of stars selected".format(
    n_selected, len(gaia_df), n_selected/len(gaia_df)*100,))

# Add in new columns and mask the result
gaia_df = pd.concat([gaia_df]+new_cols, axis=1)[star_is_selected]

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

# Crossmatch, TODO: FIX GAIA DR3 vs DR4, currently this only works for stars
# where source_id DR3 = DR4.
gaia_df = gaia_df.join(other=vb21_df, on="source_id",)

#-----------------------------------
# TODO: crossmatch with Bailer-Jones
#-----------------------------------
pass

# -----------------------------------------------------------------------------
# Import the spectra
# -----------------------------------------------------------------------------
print("Ingesting Gaia RVS spectra...")
# For Gaia DR3 we import all RVS spectra, but do then do a SNR cut on import.
if GAIA_DATA_RELEASE == 3:
    wave, fluxes, e_fluxes, rvs_df = \
        read_all_rvs_csv(rvs_folder, min_snr=MIN_SNR)

    fluxes_2D = fluxes[star_is_selected,:]
    sigmas_2D = e_fluxes[star_is_selected,:]

# For Gaia DR4 we instead pass our set of 'accepted' source_ids that have
# already passed our quality cuts, and continue with only those stars.
elif GAIA_DATA_RELEASE == 4:
    selected_source_ids = set(gaia_df.index.values)
    wave, fluxes_2D, sigmas_2D, rvs_df = \
        read_all_rvs_parquets(rvs_folder, selected_source_ids)

print("Crossmatching Gaia...")
# Crossmatch spectra with main Gaia catalogue
gaia_df_cm = rvs_df.join(other=gaia_df, on="source_id", rsuffix="_2")

# -----------------------------------------------------------------------------
# APOGEE import
# -----------------------------------------------------------------------------
# Import APOGEE fits and remove duplicates
print("Importing and preparing APOGEE data...")

apogee_df = import_apogee_fits(apogee_fits_fn)

apogee_df.drop(columns=APOGEE_COLUMNS_TO_DROP, inplace=True)

apogee_df_1x = remove_duplicates_from_apogee_dataframe(apogee_df)

# -----------------------------------------------------------------------------
# Crossmatch Gaia fits and APOGEE fits
# -----------------------------------------------------------------------------
print("Crossmatching Gaia x APOGEE...")
# Crossmatch spectra with APOGEE catalogue
# TODO: for Gaia DR4 this only crossmatches targets where the source_id did not
# change across releases. This should instead use the DR4-DR3 neighbour column.
apogee_df_cm = gaia_df_cm.join(
    other=apogee_df_1x, on="source_id", rsuffix="_2")

# [Optional] Opt to keep onlt the subsample of stars with APOGEE data.
if ONLY_KEEP_TARGETS_IN_APOGEE:
    # Compute mask
    keep_mask = ~np.isnan(apogee_df_cm["FE_H"].values)

    # Apply mask
    gaia_df_cut = apogee_df_cm[keep_mask]
    fluxes_2D = fluxes_2D[keep_mask,:]
    sigmas_2D = sigmas_2D[keep_mask,:]

else:
    gaia_df_cut = apogee_df_cm

# -----------------------------------------------------------------------------
# Save
# -----------------------------------------------------------------------------
label = "APOGEE_DR17_GAIA_DR{}_SNR{}".format(GAIA_DATA_RELEASE, MIN_SNR)
save_combined_fits(
    wave, fluxes_2D, sigmas_2D, gaia_df_cut, path=fits_save_path, label=label,)
