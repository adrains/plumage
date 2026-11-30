"""Script to run after train_stannon_gaia_rvs.py to generate diagnostic and 
results plots. 

This is part of a series of Cannon scripts in scripts_gaia/:
  1) collate_spectra_gaia_rvs.py
  2) prepare_training_sample_gaia_rvs.py
  3) train_stannon_gaia_rvs.py
  4) make_stannon_diagnostics_gaia_rvs.py
  5) run_stannon_gaia_rvs.py

The parameters for step 4) can be found in diagnostic_settings_gaia_rvs.py,
which should be modified/duplicated and imported.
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

label_settings = "scripts_gaia/label_settings_gaia_rvs.yml"
ls = su.load_yaml_settings(label_settings)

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

# Import saved reference data amd grab only the saved benchmark subset
obs_join = pu.load_fits_table("OBS_TAB",
    label=cds.fits_label,
    fn_base=cds.fits_fn_base,
    path=cds.fits_folder,)

N_BENCHMARK_TOTAL = len(obs_join)

obs_join = obs_join[adopted_benchmark]

# Grab our adopted labels from cross validation
labels_pred = sm.cross_val_labels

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
# Label Recovery
#------------------------------------------------------------------------------
# Adopted label uncertainties and systematics based on cross validation
# performance on the benchmark set. Quoted systematics are fit - lit, meaning
# that a positive systematic means the Cannon has *overestimated* the value 
# (and thus the systematic should be substracted).
# TODO: store uncertainties in the Cannon model itself.
label_pred_delta = np.nanmedian(sm.training_labels - labels_pred, axis=0)
delta_text = "delta_teff = {:0.2f}, delta_logg = {:0.2f}, delta_feh = {:0.2f}"

label_pred_std = np.nanstd(sm.training_labels - labels_pred, axis=0)
std_text = "sigma_teff = {:0.0f}, sigma_logg = {:0.2f}, sigma_feh = {:0.2f}"

print("\nRaw uncertainties")
print(delta_text.format(*label_pred_delta))
print(std_text.format(*label_pred_std))

# Round and adopt
adopted_label_systematics = np.full(sm.L, np.nan)
adopted_label_uncertainties = np.full(sm.L, np.nan)

for lbl_i in range(sm.L):
    # Round Teff label to integer
    if lbl_i == 0:
        adopted_label_systematics[0] = np.round(label_pred_delta[0], 0)
        adopted_label_uncertainties[0] = np.round(label_pred_std[0], 0)

    # All other labels get two decimal point significant figures
    else:
        adopted_label_systematics[lbl_i] = np.round(label_pred_delta[lbl_i], 2)
        adopted_label_uncertainties[lbl_i] = np.round(label_pred_std[lbl_i], 2)

print("\nRounded uncertainties")
print(delta_text.format(*adopted_label_systematics))
print(std_text.format(*adopted_label_uncertainties))

fn_label = "_{}_{}_label_{}".format(
    cds.sm_type, len(cds.label_names), "_".join(cds.label_names))

# Plot two sets of label recovery plots, one where we colour the scatter points
# by Teff or [Fe/H], and another by reduced chi^2 for diagnostic purposes.
deg_freedom = sm.P * sm.S - sm.N_COEFF * sm.P
reduced_chi2 = sm.cross_val_chi2 / deg_freedom

for plot_reduced_chi2_cb in [False, True]:
    # Label recovery for *adopted* Teff, logg, [Fe/H], [X/Fe].
    splt.plot_label_recovery(
        label_values=sm.training_labels,
        e_label_values=sm.training_variances**0.5,
        label_pred=labels_pred,
        e_label_pred=np.tile(label_pred_std, sm.S).reshape(sm.S, sm.L),
        plot_reduced_chi2_cb=plot_reduced_chi2_cb,
        reduced_chi2=reduced_chi2,
        label_names=sm.label_names,
        fn_suffix=fn_label,
        n_rows=cds.label_recovery_n_rows,
        teff_lims=cds.label_recovery_lims_teff,
        teff_ticks=cds.label_recovery_ticks_teff,
        logg_lims=cds.label_recovery_lims_logg,
        logg_ticks=cds.label_recovery_ticks_logg,
        feh_lims=cds.label_recovery_lims_Fe_H,
        feh_ticks=cds.label_recovery_ticks_Fe_H,
        X_Fe_lims=cds.label_recovery_lims_X_Fe,
        X_Fe_ticks=cds.label_recovery_ticks_X_Fe,
        plot_folder=save_folder,)

# Plot label recovery as a function of SNR
snr = obs_join["rvs_snr"].values
resid = sm.training_labels - labels_pred

# Label residuals as a function of SNR
splt.plot_label_resid_vs_snr(sm, snr, resid, 50, plot_folder=save_folder,)

# Histograms of chi^2 for each label, broken into even groups in label space.
splt.plot_chi2_hists(sm, n_slices=5, n_bins=200, plot_folder=save_folder)

#------------------------------------------------------------------------------
# Theta Coefficients
#------------------------------------------------------------------------------
# Import line lists
line_list_b = pu.load_linelist(
    filename=cds.line_list_file,
    wl_lower=cds.wl_min_model,
    wl_upper=cds.wl_grating_changeover,
    ew_min_ma=cds.ew_min_ma_b,)

line_list_r = pu.load_linelist(
    filename=cds.line_list_file,
    wl_lower=cds.wl_grating_changeover,
    wl_upper=cds.wl_max_model,
    ew_min_ma=cds.ew_min_ma_r,)

line_list_a = pu.load_linelist(
    filename=cds.line_list_file,
    wl_lower=cds.wl_min_model,
    wl_upper=cds.wl_max_model,
    ew_min_ma=cds.ew_min_ma_r,)

# Both arms
splt.plot_theta_coefficients(
    sm,
    teff_scale=1.0,
    x_lims=(cds.wl_min_model,cds.wl_max_model),
    y_spec_lims=(0,2.25),
    y_theta_linear_lims=(-0.12,0.12),
    y_theta_quadratic_lims=(-0.1,0.1),
    y_theta_cross_lims=(-0.2,0.2),
    y_s2_lims=(-0.0001, 0.005),
    x_ticks=(200,100),
    fn_label="br",
    linewidth=0.5,
    alpha=0.8,
    fn_suffix=fn_label,
    line_list=line_list_a,
    species_to_plot=cds.species_to_plot,
    only_plot_first_order_coeff=cds.only_plot_first_order_coeff,
    plot_folder=save_folder,)

# Barcode plot
splt.plot_theta_coefficient_barcode_plot(
    sm=sm,
    x_lims=(cds.wl_min_model, cds.wl_max_model),
    x_binning=cds.theta_barcode_x_binning,
    fn_suffix=fn_label,
    plot_folder=save_folder,)

#------------------------------------------------------------------------------
# Spectral Recovery
#------------------------------------------------------------------------------
# Plot comparison of observed vs model spectra *at the literature  parameters*. 
splt.plot_delta_cannon_vs_marcs(
    obs_join=obs_join,
    sm=sm,
    fluxes_marcs_norm=sm.training_data,
    delta_thresholds=[0.1,0.05,0.02,0.01],
    fig_size=(20,7),
    wave_extent=(sm.wavelengths[0], sm.wavelengths[-1]),
    x_lims=(sm.wavelengths[0], sm.wavelengths[-1]),
    bp_rp_col="bp_rp",
    xticks=(10,5),
    plot_folder=save_folder,)

#------------------------------------------------------------------------------
# Benchmark CMD
#------------------------------------------------------------------------------
splt.plot_cannon_cmd(
    benchmark_colour=obs_join["bp_rp"],
    benchmark_mag=obs_join["M_G"],
    benchmark_feh=sm.training_labels[:,2],
    plot_folder=save_folder,)