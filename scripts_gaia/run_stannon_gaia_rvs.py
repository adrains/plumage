"""Script to import and run a trained Cannon model on science data.
"""
import os
import numpy as np
import plumage.utils as pu
import stannon.stannon as stannon
import stannon.plotting as splt
import stannon.utils as su

#------------------------------------------------------------------------------
# Import Settings
#------------------------------------------------------------------------------
cannon_settings_yaml = "scripts_gaia/diagnostic_settings_gaia_rvs.yml"
cds = su.load_diagnostic_settings(cannon_settings_yaml)

#------------------------------------------------------------------------------
# Parameters and Setup
#------------------------------------------------------------------------------
# Import model
model_name = "stannon_model_{}_{}_{}L_{}P_{}S_{}O_{}.pkl".format(
    cds.sm_type,
    cds.sm_name,
    cds.L,
    cds.P,
    cds.S,
    cds.O,
    "_".join(cds.label_names))

cannon_model_path = os.path.join("spectra", model_name)

sm = stannon.load_model(cannon_model_path)

# Import DataFrame for this particular model
fits_ext_label = "{}_{}L_{}O_{}P_{}S".format(
    cds.sm_name, sm.L, sm.O, sm.P, sm.S)

cannon_df = pu.load_fits_table(
    extension="CANNON_MODEL",
    label=cds.fits_label,
    fn_base=cds.fits_fn_base,
    path=cds.fits_folder,
    ext_label=fits_ext_label)

adopted_benchmark = cannon_df["adopted_benchmark"].values

# Import table + spectra
obs_join = pu.load_fits_table("OBS_TAB",
    label=cds.fits_label,
    fn_base=cds.fits_fn_base,
    path=cds.fits_folder,)

# Create name of subfolder to save everything to
save_folder = "paper/{}_{}_{}_{}L_{}O_{}S_{}P_{}".format(
    cds.fits_label,
    cds.sm_name,
    cds.sm_type,
    sm.L,
    sm.O,
    sm.S,
    sm.P,
    "_".join(sm.label_names),)

#------------------------------------------------------------------------------
# Flux preparation
#------------------------------------------------------------------------------
# Load rest-frame spectra
wls, fluxes_norm, ivars_norm, bad_px_mask, adopted_wl_mask = \
    stannon.prepare_cannon_spectra_gaia_rvs(
        fits_folder=cds.fits_folder,
        fits_fn_base=cds.fits_fn_base,
        fits_label=cds.fits_label,
        wl_min_model=cds.wl_min_model,
        wl_max_model=cds.wl_max_model,)

#------------------------------------------------------------------------------
# Select subsample
#------------------------------------------------------------------------------
# Initially we just want to look at stars in GCs for verification
is_nan = obs_join["vb21_memberprob"].values == 1E20
obs_join.loc[is_nan, "vb21_memberprob"] = np.nan
is_gc_member = obs_join["vb21_memberprob"].values > 0.9

obs_join = obs_join[is_gc_member]
fluxes_norm = fluxes_norm[is_gc_member]
ivars_norm = ivars_norm[is_gc_member]
bad_px_mask = bad_px_mask[is_gc_member]

N_STAR = np.sum(is_gc_member)

#------------------------------------------------------------------------------
# Predict labels for science targets
#------------------------------------------------------------------------------
# HACK: Get uncertainties
label_cv_std = np.nanstd(sm.training_labels - sm.cross_val_labels, axis=0)

# Predict labels
pred_label_values, pred_label_sigmas_stat, chi2_all = sm.infer_labels(
    fluxes_norm[:,adopted_wl_mask],
    ivars_norm[:,adopted_wl_mask])

# Create uncertainties vector
cross_val_sigma = np.tile(label_cv_std, N_STAR)
cross_val_sigma = cross_val_sigma.reshape([N_STAR, sm.L])
pred_label_sigmas_total = \
    np.sqrt(pred_label_sigmas_stat**2 + cross_val_sigma**2)

#------------------------------------------------------------------------------
# Plot diagnostics for GC sample
#------------------------------------------------------------------------------
splt.plot_cluster_chemical_recovery(
    sm=sm,
    obs_join=obs_join,
    label_pred=pred_label_values,
    e_label_pred=pred_label_sigmas_total,
    chi2_all=chi2_all,
    plot_folder=save_folder,)


splt.plot_spectra_comparison(
    sm=sm,
    obs_join=obs_join,
    fluxes=fluxes_norm,
    bad_px_masks=bad_px_mask,
    labels_all=pred_label_values,
    source_ids=obs_join.index.values,
    sort_col_name="bp_rp",
    bp_rp_col="bp_rp",
    x_lims=(cds.wl_min_model,cds.wl_max_model),
    x_ticks=(10,5),
    data_label="rvs",
    fig_size=(12,80),
    fn_label="",
    plot_folder=save_folder,
    star_name_col=None,)