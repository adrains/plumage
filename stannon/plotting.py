"""Plotting functions related to Stannon
"""
import os
import numpy as np
import pandas as pd
from astropy.io import fits
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from astropy.table import Table
import plumage.plotting as pplt
import matplotlib.ticker as plticker
from collections import OrderedDict
from stannon.vectorizer import PolynomialVectorizer
from scipy.interpolate import splrep, BSpline
from tqdm import tqdm
from matplotlib.patches import Rectangle
from scipy.stats import binned_statistic

#------------------------------------------------------------------------------
# Recovery plot settings when colouring with/without the reduced chi^2
#------------------------------------------------------------------------------
REDUCED_CHI2_CB_LABEL = {
    "teff":r"$\chi_\nu^2$",
    "logg":r"$\chi_\nu^2$",
    "Fe_H":r"$\chi_\nu^2$",
    "X_Fe":r"$\chi_\nu^2$",}

REDUCED_CHI2_CMAP = {
    "teff":"cividis",
    "logg":"cividis",
    "Fe_H":"cividis",
    "X_Fe":"cividis",}
        
STANDARD_CB_LABEL = {
    "teff":"[Fe/H] (Adopted)",
    "logg":"[Fe/H] (Adopted)",
    "Fe_H":r"$T_{\rm eff}$ (K, Adopted)",
    "X_Fe":r"$T_{\rm eff}$ (K, Adopted)",}

STANDARD_CMAP = {
    "teff":"viridis",
    "logg":"viridis",
    "Fe_H":"magma",
    "X_Fe":"magma",}

#------------------------------------------------------------------------------
# Functions
#------------------------------------------------------------------------------
def plot_label_recovery(
    label_values,
    e_label_values,
    label_pred,
    e_label_pred,
    label_names,
    n_rows=1,
    plot_reduced_chi2_cb=False,
    reduced_chi2=None,
    teff_lims=(2500,5000),
    logg_lims=(4.4,5.4),
    feh_lims=(-1.1,0.65),
    X_Fe_lims=(-0.5,0.5),
    show_offset=True,
    fn_suffix="",
    teff_ticks=(500,250,100,50),
    logg_ticks=(0.5,0.25,0.2,0.1),
    feh_ticks=(0.5,0.25,0.5,0.25),
    X_Fe_ticks=(0.2,0.1,0.4,0.2),
    plot_folder="plots/",):
    """Plot 1 x N_label grid of literature comparisons using *adopted* labels.

    Saves as <plot_folder>/cannon_param_recovery<fn_suffix><chi2>.<pdf/png>.

    Where chi2 is either '_rchi2' or '' depending on plot_reduced_chi2_cb.

    Parameters
    ----------
    label_values, e_label_values: 2D numpy array
        Label values and uncertainty arrays of shape [n_star, n_label].
        
    label_pred, e_label_pred: 2D numpy array
        Predicted label values and uncertainty arrays of shape 
        [n_star, n_label].

    label_names: str list
        List of label names of length [n_label].
    
    plot_reduced_chi2_cb: boolean, default: False
        Uses the reduced chi^2 to colour code the label recovery plots instead
        of Teff or [Fe/H] as usual. For this to work, reduced_chi2 must not be
        None.

    reduced_chi2: 1D float array, default: None
        Reduced chi^2 values from fitting the spectra, of shape [n_star].

    teff_lims: float array, default: (2800, 4500)
        Teff limits to use for X/Y axes and 1:1 recovery line.
    
    logg_lims: float array, defaul: (4.4, 5.4)
        logg limits to use for X/Y axes and 1:1 recovery line.
    
    feh_lims: float array, default: (-1.1, 0.65)
       [Fe/H] limits to use for X/Y axes and 1:1 recovery line.

    X_Fe_lims: float array, default: (-0.5, 0.5)
       [Ti/Fe] limits to use for X/Y axes and 1:1 recovery line.

    show_offset: bool, default: False
        Whether to plot the median offset as text.

    fn_suffix: string, default: ''
        Suffix to append to saved figures

    teff_ticks: float array, default: (500,250,100,50)
        Ticks for Teff subplot of form 
        (xy_major, xy_minor, resid_major, resid_minor).

    logg_ticks: float array, default: (0.5,0.25,0.2,0.1)
        Ticks for logg subplot of form 
        (xy_major, xy_minor, resid_major, resid_minor).
        
    feh_ticks: float array, default: (0.5,0.25,0.5,0.25)
        Ticks for [Fe/H] subplot of form 
        (xy_major, xy_minor, resid_major, resid_minor).
        
    X_Fe_ticks: float array, default: (0.2,0.1,0.4,0.2)
        Ticks for [X/Fe] subplot of form 
        (xy_major, xy_minor, resid_major, resid_minor).
        
    plot_folder: str, default: "plots/"
        Folder to save plots to. By default just a subdirectory called plots.
    """
    plt.close("all")

    # Panel label with n_labels
    panel_label = "{:0.0f} Label".format(label_pred.shape[1])

    # Make plot
    n_labels = label_values.shape[1]
    fig, axes = plt.subplots(nrows=n_rows, ncols=int(np.ceil(n_labels/n_rows)))

    if n_rows > 1:
        axes = axes.flatten()

    fig.subplots_adjust(left=0.1, bottom=0.1, right=0.9, top=0.95, wspace=0.5)

    #--------------------------------------------------------------------------
    # Colourbar Setup
    #--------------------------------------------------------------------------
    # [Optional] Diagnostic plot with reduced chi^2 on the colourbar instead
    if plot_reduced_chi2_cb and reduced_chi2 is not None:
        colours = {
            "teff":reduced_chi2,
            "logg":reduced_chi2,
            "Fe_H":reduced_chi2,
            "X_Fe":reduced_chi2,}

        cb_labels = REDUCED_CHI2_CB_LABEL
        cb_cmaps = REDUCED_CHI2_CMAP
        chi2_suffix = "_rchi2"

    # Otherwise plot with the standard set of labels on the colourbar
    else:
        colours = {
            "teff":label_values[:,2],
            "logg":label_values[:,2],
            "Fe_H":label_values[:,0],
            "X_Fe":label_values[:,0],}
        
        cb_labels = STANDARD_CB_LABEL
        cb_cmaps = STANDARD_CMAP
        chi2_suffix = ""

    #--------------------------------------------------------------------------
    # Plotting
    #--------------------------------------------------------------------------
    # Temperatures
    pplt.plot_std_comp_generic(
        fig=fig,
        axis=axes[0],
        lit=label_values[:,0],
        e_lit=e_label_values[:,0],
        fit=label_pred[:,0],
        e_fit=e_label_pred[:,0],
        colour=colours["teff"],
        fit_label=r"$T_{\rm eff}$ (K, $\it{Cannon}$)",
        lit_label=r"$T_{\rm eff}$ (K, Adopted)",
        cb_label=cb_labels["teff"],
        x_lims=teff_lims,
        y_lims=teff_lims,
        cmap=cb_cmaps["teff"],
        show_offset=show_offset,
        ticks=teff_ticks,
        panel_label=panel_label,
        resid_unit="K",)

    # Gravity
    pplt.plot_std_comp_generic(
        fig=fig,
        axis=axes[1],
        lit=label_values[:,1],
        e_lit=e_label_values[:,1],
        fit=label_pred[:,1],
        e_fit=e_label_pred[:,1],
        colour=colours["logg"],
        fit_label=r"$\log g$ ($\it{Cannon}$)",
        lit_label=r"$\log g$ (Adopted)",
        cb_label=cb_labels["logg"],
        x_lims=logg_lims,
        y_lims=logg_lims,
        cmap=cb_cmaps["logg"],
        show_offset=show_offset,
        ticks=logg_ticks,
        panel_label=panel_label,
        plot_resid_y_label=False,
        resid_unit="dex",)

    # [Fe/H]]
    pplt.plot_std_comp_generic(
        fig=fig,
        axis=axes[2],
        lit=label_values[:,2],
        e_lit=e_label_values[:,2],
        fit=label_pred[:,2],
        e_fit=e_label_pred[:,2],
        colour=colours["Fe_H"],
        fit_label=r"[Fe/H] ($\it{Cannon}$)",
        lit_label=r"[Fe/H] (Adopted)",
        cb_label=cb_labels["Fe_H"],
        x_lims=feh_lims,
        y_lims=feh_lims,
        cmap=cb_cmaps["Fe_H"],
        show_offset=show_offset,
        ticks=feh_ticks,
        panel_label=panel_label,
        plot_resid_y_label=False,
        resid_unit="dex",)
    
    if n_labels > 3:
        # [X/Fe]
        for i, X_Fe in enumerate(label_names[3:]):
            # Grab label and index
            xfe_lbl = "[{}]".format(X_Fe.replace("_", "/"))
            xfe_i = 3 + i

            pplt.plot_std_comp_generic(
                fig=fig,
                axis=axes[xfe_i],
                lit=label_values[:,xfe_i],
                e_lit=e_label_values[:,xfe_i],
                fit=label_pred[:,xfe_i],
                e_fit=e_label_pred[:,xfe_i],
                colour=colours["X_Fe"],
                fit_label=r"{} ($\it{{Cannon}}$)".format(xfe_lbl),
                lit_label=r"{} (Adopted)".format(xfe_lbl),
                cb_label=cb_labels["X_Fe"],
                x_lims=X_Fe_lims,
                y_lims=X_Fe_lims,
                cmap=cb_cmaps["X_Fe"],
                show_offset=show_offset,
                ticks=X_Fe_ticks,
                panel_label=panel_label,
                plot_resid_y_label=False,
                resid_unit="dex",)

        # Hide unused axes
        for ii in range(xfe_i+1, len(axes)):
            axes[ii].set_visible(False) 

    fig.set_size_inches(12/3 * n_labels/n_rows, 3*n_rows)
    fig.tight_layout()

    # Save plot
    if not os.path.isdir(plot_folder):
        os.mkdir(plot_folder)

    plot_fn = os.path.join(
        plot_folder,
        "cannon_param_recovery{}{}".format(fn_suffix, chi2_suffix))

    plt.savefig("{}.pdf".format(plot_fn))
    plt.savefig("{}.png".format(plot_fn), dpi=300)


def plot_label_recovery_per_source(
    label_values,
    e_label_values,
    label_pred,
    e_label_pred,
    label_names,
    obs_join,
    teff_sources,
    teff_lims,
    feh_lims,
    X_Fe_lims,
    teff_ticks,
    feh_ticks,
    X_Fe_ticks,
    plot_reduced_chi2_cb=False,
    reduced_chi2=None,
    n_cols=4,
    show_offset=True,
    fn_suffix="",
    plot_folder="plots/",):
    """Plot a grid of Teff, [Fe/H], and [X/Fe] recovery for each separate
    literature parameter source.

    Saves as <plot_folder>/cannon_param_recovery_ps<fn_suffix><chi2>.<pdf/png>.

    Where chi2 is either '_rchi2' or '' depending on plot_reduced_chi2_cb.

    Parameters
    ----------
    label_values, e_label_values: 2D float array
        Adopted label value and uncertainty arrays, of shape [n_star, n_label].
        
    label_pred, e_label_pred: 2D float array
        Predicted label value and uncertainty arrays with shape 
        [n_star, n_label].

    label_names: str list
        List of label names of shape [n_label].

    obs_join: pandas DataFrame
        Dataframe of stellar properties.

    teff_sources: str list, 
        Suffixes to use for selecting values from obs_join when plotting
        temperature recovery, e.g. 'int' to select 'teff_int' for those Teffs
        from interferometry.

    teff_lims, feh_lims: X_Fe_lims: float array
        X and Y axis limits for Teff, [Fe/H], and [X/Fe] respectively, of form
        (min, max).

    teff_ticks, feh_ticks, X_Fe_ticks: float array
        X and Y ticks for the main and residual axes, of form 
        (ax_main_major, ax_main_minor, ax_resid_major, ax_resid_minor).

    plot_reduced_chi2_cb: boolean, default: False
        Uses the reduced chi^2 to colour code the label recovery plots instead
        of Teff or [Fe/H] as usual. For this to work, reduced_chi2 must not be
        None.

    reduced_chi2: 1D float array, default: None
        Reduced chi^2 values from fitting the spectra, of shape [n_star].

    n_cols: int, default: 4
        Number of columns for our grid.

    show_offset: bool, default: True
        Whether to plot the median offset as text.

    fn_suffix: string, default: ''
        Suffix to append to saved figures

    plot_folder: str, default: "plots/"
        Folder to save plots to. By default just a subdirectory called plots.
    """
    #--------------------------------------------------------------------------
    # Colourbar Setup
    #--------------------------------------------------------------------------
    # [Optional] Diagnostic plot with reduced chi^2 on the colourbar instead
    if plot_reduced_chi2_cb:
        colours = {
            "teff":reduced_chi2,
            "logg":reduced_chi2,
            "Fe_H":reduced_chi2,
            "X_Fe":reduced_chi2,}

        cb_labels = REDUCED_CHI2_CB_LABEL
        cb_cmaps = REDUCED_CHI2_CMAP
        chi2_suffix = "_rchi2"

    # Otherwise plot with the standard set of labels on the colourbar
    else:
        colours = {
            "teff":label_values[:,2],
            "logg":label_values[:,2],
            "Fe_H":label_values[:,0],
            "X_Fe":label_values[:,0],}
        
        cb_labels = STANDARD_CB_LABEL
        cb_cmaps = STANDARD_CMAP
        chi2_suffix = ""

    plt.close("all")
    #--------------------------------------------------------------------------
    # Preparation
    #--------------------------------------------------------------------------
    # Count Teff subplots needed
    n_teff = [np.sum(~np.isnan(obs_join["teff_{}".format(src)].values)) > 0 
              for src in teff_sources]
    n_teff_subplots = np.sum(n_teff)

    #-----------------------------
    # Count [Fe/H] subplots needed
    Fe_H_sources = []
    
    # Add only [Fe/H] sources not solely associated with CPM targets
    for source in set(obs_join["label_source_Fe_H"].values):
        if np.sum(~np.isnan(obs_join["Fe_H_{}".format(source)].values)) > 0:
            Fe_H_sources.append(source)

    # Sort these chronologically by year of publication
    years = \
        [int("".join([c for c in src if c.isdigit()])) for src in Fe_H_sources]
    years_ii = np.argsort(years)
    Fe_H_sources = np.array(Fe_H_sources)[years_ii]

    # Add a panel for mid-K stars
    do_plot_mid_K = \
        True if np.sum(obs_join["is_mid_k_dwarf"].values) > 0 else False

    # Add panel for CPM stars
    is_cpm = obs_join["is_cpm"].values
    have_cpm = np.sum(is_cpm) > 0

    n_Fe_H_subplots = len(Fe_H_sources) + int(do_plot_mid_K) + int(have_cpm)

    #-----------------------------
    # Count [X/Fe] subplots needed
    n_X_Fe_labels = 0

    # Count if we have non-zero stars with directly measured [X/Fe]
    for label in label_names[3:]:
        # Add a panel for chemodynamic [X/Fe]
        n_X_Fe_labels += 1

        # Add a panel for CPM [X/Fe]
        if np.sum(is_cpm) > 0:
            n_X_Fe_labels += 1

        # Add a panel for directly measured [X/Fe]. To do this, we count all
        # sources excluding the chemodynamic source.
        n_X_Fe_src = set(obs_join[~is_cpm]["label_source_{}".format(label)])
        n_X_Fe_src.remove("CD_KM")

        if len(n_X_Fe_src) > 0:
            n_X_Fe_labels += 1

        # [Optional] Plot individual [X/Fe] sources
        #if plot_individual_X_Fe_refs:


    #-----------------------------
    # Finalise setup
    n_subplots = n_teff_subplots + n_Fe_H_subplots + n_X_Fe_labels

    n_cols = 4
    n_rows = int(np.ceil(n_subplots / n_cols))

    # Panel label with n_labels
    panel_label = "{:0.0f} Label".format(label_pred.shape[1])

    fig, axes  = plt.subplots(nrows=n_rows, ncols=n_cols,)
    axes = axes.flatten()

    fig.subplots_adjust(left=0.1, bottom=0.1, right=0.9, top=0.95, wspace=0.0)

    # Intialise axis counter
    ax_i = 0

    #--------------------------------------------------------------------------
    # Teff
    #--------------------------------------------------------------------------
    for source in teff_sources:
        teff_mask = ~np.isnan(obs_join["teff_{}".format(source)].values)

        if np.sum(teff_mask) == 0:
            continue

        pplt.plot_std_comp_generic(
            fig=fig,
            axis=axes[ax_i],
            lit=label_values[:,0][teff_mask],
            e_lit=e_label_values[:,0][teff_mask],
            fit=label_pred[:,0][teff_mask],
            e_fit=e_label_pred[:,0][teff_mask],
            colour=colours["teff"][teff_mask],
            fit_label=r"$T_{\rm eff}$ (K, $\it{Cannon}$)",
            lit_label=r"$T_{{\rm eff}}$ (K, {})".format(source),
            cb_label=cb_labels["teff"],
            x_lims=teff_lims,
            y_lims=teff_lims,
            cmap=cb_cmaps["teff"],
            show_offset=show_offset,
            ticks=teff_ticks,
            panel_label=panel_label,)
        
        ax_i += 1

    #--------------------------------------------------------------------------
    # [Fe/H]
    #--------------------------------------------------------------------------
    for source in Fe_H_sources:
        feh_mask = ~np.isnan(obs_join["Fe_H_{}".format(source)].values)

        pplt.plot_std_comp_generic(
            fig=fig,
            axis=axes[ax_i],
            lit=label_values[:,2][feh_mask],
            e_lit=e_label_values[:,2][feh_mask],
            fit=label_pred[:,2][feh_mask],
            e_fit=e_label_pred[:,2][feh_mask],
            colour=colours["Fe_H"][feh_mask],
            fit_label=r"[Fe/H] ($\it{Cannon}$)",
            lit_label=r"[Fe/H] ({})".format(source),
            cb_label=cb_labels["Fe_H"],
            x_lims=feh_lims,
            y_lims=feh_lims,
            cmap=cb_cmaps["Fe_H"],
            show_offset=show_offset,
            ticks=feh_ticks,
            panel_label=panel_label,
            plot_resid_y_label=False,)
        
        ax_i += 1

    #--------------------------------------------------------------------------
    # CPM and mid-K [Fe/H]
    #--------------------------------------------------------------------------
    # CPM [Fe/H]
    feh_mask = obs_join["is_cpm"].values

    pplt.plot_std_comp_generic(
        fig=fig,
        axis=axes[ax_i],
        lit=label_values[:,2][feh_mask],
        e_lit=e_label_values[:,2][feh_mask],
        fit=label_pred[:,2][feh_mask],
        e_fit=e_label_pred[:,2][feh_mask],
        colour=colours["Fe_H"][feh_mask],
        fit_label=r"[Fe/H] ($\it{Cannon}$)",
        lit_label=r"[Fe/H] (Binary Primary)",
        cb_label=cb_labels["Fe_H"],
        x_lims=feh_lims,
        y_lims=feh_lims,
        cmap=cb_cmaps["Fe_H"],
        show_offset=show_offset,
        ticks=feh_ticks,
        panel_label=panel_label,
        plot_y_label=True,
        plot_resid_y_label=False,)
    
    ax_i += 1

    # Mid-K dwarfs [Fe/H]
    if do_plot_mid_K:
        feh_mask = obs_join["is_mid_k_dwarf"].values

        pplt.plot_std_comp_generic(
            fig=fig,
            axis=axes[ax_i],
            lit=label_values[:,2][feh_mask],
            e_lit=e_label_values[:,2][feh_mask],
            fit=label_pred[:,2][feh_mask],
            e_fit=e_label_pred[:,2][feh_mask],
            colour=colours["Fe_H"][feh_mask],
            fit_label=r"[Fe/H] ($\it{Cannon}$)",
            lit_label=r"[Fe/H] (Mid-K Literature)",
            cb_label=cb_labels["Fe_H"],
            x_lims=feh_lims,
            y_lims=feh_lims,
            cmap=cb_cmaps["Fe_H"],
            show_offset=show_offset,
            ticks=feh_ticks,
            panel_label=panel_label,
            plot_y_label=True,
            plot_resid_y_label=False,)
        
        ax_i += 1
    
    #--------------------------------------------------------------------------
    # [X/Fe]
    #--------------------------------------------------------------------------
    for ii, label in enumerate(label_names[3:]):
        label_i = ii + 3
        
        label_txt = label.replace("_", "/")

        # Grab binary mask
        is_cpm = obs_join["is_cpm"].values

        # Directly measured [X/Fe]
        X_Fe_direct = np.logical_and(
            ~is_cpm,
            obs_join["label_source_{}".format(label)].values != "CD_KM",)

        if np.sum(X_Fe_direct) > 0:
            #X_Fe_mask = obs_join["is_mid_k_dwarf"].values

            pplt.plot_std_comp_generic(
                fig=fig,
                axis=axes[ax_i],
                lit=label_values[:,label_i][X_Fe_direct],
                e_lit=e_label_values[:,label_i][X_Fe_direct],
                fit=label_pred[:,label_i][X_Fe_direct],
                e_fit=e_label_pred[:,label_i][X_Fe_direct],
                colour=colours["X_Fe"][X_Fe_direct],
                fit_label=r"[{}] ($\it{{Cannon}}$)".format(label_txt),
                lit_label=r"[{}] (Literature)".format(label_txt),
                cb_label=cb_labels["X_Fe"],
                x_lims=X_Fe_lims,
                y_lims=X_Fe_lims,
                cmap=cb_cmaps["X_Fe"],
                show_offset=show_offset,
                ticks=X_Fe_ticks,
                panel_label=panel_label,
                plot_y_label=True,
                plot_resid_y_label=False,)
            
            ax_i += 1

        # Binary [X/Fe]
        if np.sum(is_cpm) > 0:
            pplt.plot_std_comp_generic(
                fig=fig,
                axis=axes[ax_i],
                lit=label_values[:,label_i][is_cpm],
                e_lit=e_label_values[:,label_i][is_cpm],
                fit=label_pred[:,label_i][is_cpm],
                e_fit=e_label_pred[:,label_i][is_cpm],
                colour=colours["X_Fe"][is_cpm],
                fit_label=r"[{}] ($\it{{Cannon}}$)".format(label_txt),
                lit_label=r"[{}] (Binary Primary)".format(label_txt),
                cb_label=cb_labels["X_Fe"],
                x_lims=X_Fe_lims,
                y_lims=X_Fe_lims,
                cmap=cb_cmaps["X_Fe"],
                show_offset=show_offset,
                ticks=X_Fe_ticks,
                panel_label=panel_label,
                plot_y_label=True,
                plot_resid_y_label=False,)
            
            ax_i += 1

        # Chemodynamic [X/Fe]
        X_Fe_CD = obs_join["{}_CD_KM".format(label)].values
        e_X_Fe_CD = obs_join["e_{}_CD_KM".format(label)].values
        X_Fe_mask = ~np.isnan(X_Fe_CD)

        pplt.plot_std_comp_generic(
            fig=fig,
            axis=axes[ax_i],
            lit=X_Fe_CD[X_Fe_mask],
            e_lit=e_X_Fe_CD[X_Fe_mask],
            fit=label_pred[:,label_i][X_Fe_mask],
            e_fit=e_label_pred[:,label_i][X_Fe_mask],
            colour=colours["X_Fe"][X_Fe_mask],
            fit_label=r"[{}] ($\it{{Cannon}}$)".format(label_txt),
            lit_label=r"[{}] (Chemodynamic)".format(label_txt),
            cb_label=cb_labels["X_Fe"],
            x_lims=X_Fe_lims,
            y_lims=X_Fe_lims,
            cmap=cb_cmaps["X_Fe"],
            show_offset=show_offset,
            ticks=X_Fe_ticks,
            panel_label=panel_label,
            plot_resid_y_label=False,)
        
        ax_i += 1

        #--------------------------------------------------------------------------
        # [Optional Specific [X/Fe] samples
        #--------------------------------------------------------------------------
        """
        for source in Fe_H_sources:
            feh_mask = ~np.isnan(obs_join["Fe_H_{}".format(source)].values)

            pplt.plot_std_comp_generic(
                fig=fig,
                axis=axes[ax_i],
                lit=label_values[:,2][feh_mask],
                e_lit=e_label_values[:,2][feh_mask],
                fit=label_pred[:,2][feh_mask],
                e_fit=e_label_pred[:,2][feh_mask],
                colour=label_values[:,0][feh_mask],
                fit_label=r"[Fe/H] ($\it{Cannon}$)",
                lit_label=r"[Fe/H] ({})".format(source),
                cb_label=r"$T_{\rm eff}$ (K, Adopted)",
                x_lims=feh_lims,
                y_lims=feh_lims,
                cmap="magma",
                show_offset=show_offset,
                ticks=feh_ticks,
                panel_label=panel_label,
                plot_resid_y_label=False,)
            
            ax_i += 1
            """
    for ii in range(ax_i, len(axes)):
        axes[ii].set_visible(False) 

    fig.set_size_inches(15, 3*n_rows)
    fig.tight_layout()

    # Save plot
    if not os.path.isdir(plot_folder):
        os.mkdir(plot_folder)

    plot_fn = os.path.join(
        plot_folder,
        "cannon_param_recovery_ps{}{}".format(fn_suffix, chi2_suffix))

    plt.savefig("{}.pdf".format(plot_fn))
    plt.savefig("{}.png".format(plot_fn), dpi=300)


def plot_label_recovery_abundances(
    label_values,
    e_label_values,
    label_pred,
    e_label_pred,
    obs_join,
    abundance_labels,
    plot_reduced_chi2_cb=False,
    reduced_chi2=None,
    X_Fe_lims=(-1.0,0.75),
    show_offset=True,
    fn_suffix="",
    X_Fe_ticks=(0.5,0.25,0.5,0.25),
    plot_folder="plots/",):
    """Plot label recovery for all [X/Fe].

    Saves as <plot_folder>/
        cannon_param_recovery_abundance<fn_suffix><chi2>.<pdf/png>.

    Where chi2 is either '_rchi2' or '' depending on plot_reduced_chi2_cb.

    Parameters
    ----------
    label_values, e_label_values: 2D float array
        Adopted label value and uncertainty arrays, of shape [n_star, n_label].
        
    label_pred, e_label_pred: 2D numpy array
        Predicted label values and uncertainty arrays of shape 
        [n_star, n_label].
    
    obs_join: pandas DataFrame
        Dataframe of stellar properties.

    abundance_labels: 1D str array
        List of abundance labels, e.g. ['Ti_Fe', 'Mg_Fe', 'Ca_Fe'].

    plot_reduced_chi2_cb: boolean, default: False
        Uses the reduced chi^2 to colour code the label recovery plots instead
        of Teff or [Fe/H] as usual. For this to work, reduced_chi2 must not be
        None.

    reduced_chi2: 1D float array, default: None
        Reduced chi^2 values from fitting the spectra, of shape [n_star].

    X_Fe_lims: float array, default:(-1.0,0.75)
        Axis limits for [X/Fe] respectively.

    show_offset: bool, default: False
        Whether to plot the median offset as text.

    fn_suffix: string, default: ''
        Suffix to append to saved figures.

    X_Fe_ticks: float array, default: (0.2,0.1,0.4,0.2)
        Ticks for [X/Fe] subplot of form 
        (xy_major, xy_minor, resid_major, resid_minor).

    plot_folder: str, default: "plots/"
        Folder to save plots to. By default just a subdirectory called plots.
    """
    #--------------------------------------------------------------------------
    # Colourbar Setup
    #--------------------------------------------------------------------------
    # [Optional] Diagnostic plot with reduced chi^2 on the colourbar instead
    if plot_reduced_chi2_cb:
        colours = reduced_chi2
        cb_label = REDUCED_CHI2_CB_LABEL["X_Fe"]
        cb_cmap = REDUCED_CHI2_CMAP["X_Fe"]
        chi2_suffix = "_rchi2"

    # Otherwise plot with the standard set of labels on the colourbar
    else:
        colours = label_values[:,0]
        cb_label = STANDARD_CB_LABEL["X_Fe"]
        cb_cmap = STANDARD_CMAP["X_Fe"]
        chi2_suffix = ""

    #--------------------------------------------------------------------------
    # Plotting
    #--------------------------------------------------------------------------
    plt.close("all")

    # Panel label with n_labels
    panel_label = "{:0.0f} Label".format(label_pred.shape[1])

    n_abundances = len(abundance_labels)

    if n_abundances == 0:
        print("No abundances to plot!")
        return

    # Make plot
    fig, axes = plt.subplots(1, n_abundances)
    fig.subplots_adjust(left=0.1, bottom=0.1, right=0.9, top=0.95, wspace=0.5)

    if n_abundances == 1:
        axes = [axes]

    # Plot each abundance
    for abundance_i, abundance in enumerate(abundance_labels):
        label_i = 3 + abundance_i

        if "H" in abundance:
            abundance_label = "[{}/H]".format(abundance.split("_")[0])
        else:
            abundance_label = "[{}/Fe]".format(abundance.split("_")[0])
        
        abund_sources = obs_join["label_source_{}".format(abundance)]

        abundance_mask = np.array([src != "" for src in abund_sources])

        #~np.isnan(obs_join["label_adopt_{}".format(abundance)])

        pplt.plot_std_comp_generic(
            fig=fig,
            axis=axes[abundance_i],
            lit=label_values[:,label_i][abundance_mask],
            e_lit=e_label_values[:,label_i][abundance_mask],
            fit=label_pred[:,label_i][abundance_mask],
            e_fit=e_label_pred[:,label_i][abundance_mask],
            colour=colours[abundance_mask],
            fit_label=r"{} ($\it{{Cannon}}$)".format(abundance_label),
            lit_label=r"{} (Adopted)".format(abundance_label),
            cb_label=cb_label,
            x_lims=X_Fe_lims,
            y_lims=X_Fe_lims,
            cmap=cb_cmap,
            show_offset=show_offset,
            ticks=X_Fe_ticks,
            panel_label=panel_label,)
    
    fig.set_size_inches(4*n_abundances, 3)
    fig.tight_layout()
    
    # Save plot
    if not os.path.isdir(plot_folder):
        os.mkdir(plot_folder)

    plot_fn = os.path.join(
        plot_folder,
        "cannon_param_recovery_abundance{}{}".format(fn_suffix, chi2_suffix))

    plt.savefig("{}.pdf".format(plot_fn))
    plt.savefig("{}.png".format(plot_fn), dpi=300)


def plot_cannon_cmd(
    benchmark_colour,
    benchmark_mag,
    benchmark_feh,
    science_colour=None,
    science_mag=None,
    x_label=r"$BP-RP$",
    y_label=r"$M_{K_S}$",
    highlight_mask=None,
    highlight_mask_label="",
    highlight_mask_2=None,
    highlight_mask_label_2="",
    bp_rp_cutoff=0,
    plot_folder="plots/",):
    """Plots a colour magnitude diagram using the specified columns and saves
    the result as paper/{label}_cmd.pdf. Optionally can plot a second set of
    stars for e.g. comparison with standards.

    Parameters
    ----------
    info_cat: pandas.DataFrame
        Table of stellar literature info.

    info_cat_2: pandas.DataFrame, default: None
        Table of stellar literature info for second set of stars (e.g. 
        standards). Optional.

    plot_toi_ids: bool, default: False
        Plot the TOI IDs on top of the points for diagnostic purposes.

    colour: string, default: 'Bp-Rp'
        Column name for colour (x) axis of CMD.

    abs_mag: string, default: 'G_mag_abs'
        Column name for absolute magnitude (y) axis of CMD.

    x_label, y_label: string, default: r'$B_P-R_P$', r'$M_{\rm G}$'
        Axis labels for X and Y axis respectively.

    label: string, default: 'tess'
        Label to use in filename, e.g. {label}_cmd.pdf

    plot_folder: str, default: "plots/"
        Folder to save plots to. By default just a subdirectory called plots.
    """
    plt.close("all")
    fig, axis = plt.subplots()

    vmin, vmax = np.nanmin(benchmark_feh), np.nanmax(benchmark_feh)

    # Plot benchmarks
    scatter = axis.scatter(
        benchmark_colour, 
        benchmark_mag, 
        zorder=1,
        c=benchmark_feh,
        label="{} ({})".format("Benchmark", len(benchmark_colour)),
        alpha=0.9,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )

    cb = fig.colorbar(scatter, ax=axis)
    cb.ax.set_title("[Fe/H]")

    # Plot science targets, making sure to not plot any science targets beyond
    # the extent of our benchmarks
    if (science_colour is not None and science_mag is not None 
        and len(science_colour) > 0 and len(science_mag) > 0):
        scatter = axis.scatter(
            science_colour[science_colour > bp_rp_cutoff],
            science_mag[science_colour > bp_rp_cutoff],
            marker="o",
            edgecolor="black",#"#ff7f0e",
            #facecolors="none",
            zorder=2,
            alpha=0.6,
            label="Science",)

    # If we've been given a highlight mask, plot for diagnostic reasons
    if highlight_mask is not None:
        label = "{} ({})".format(
            highlight_mask_label, int(np.sum(highlight_mask)))
        
        scatter = axis.scatter(
            benchmark_colour[highlight_mask],
            benchmark_mag[highlight_mask],
            marker="o",
            c=benchmark_feh[highlight_mask],
            edgecolor="k",
            linewidths=1.2,
            zorder=1,
            label=label,
            vmin=vmin,
            vmax=vmax,)
        
    # If we've been given a *second* highlight mask, also plot (but only if it
    # isn't empty).
    if highlight_mask_2 is not None and np.sum(highlight_mask_2) != 0:
        label = "{} ({})".format(
            highlight_mask_label_2, int(np.sum(highlight_mask_2)))
        scatter = axis.scatter(
            benchmark_colour[highlight_mask_2],
            benchmark_mag[highlight_mask_2],
            marker="o",
            c=benchmark_feh[highlight_mask_2],
            edgecolor="k",
            linewidths=1.2,
            linestyle= (0, (1, 1)),
            zorder=1,
            label=label,
            vmin=vmin,
            vmax=vmax,)

    plt.legend(loc="best", fontsize="large")
    
    # Flip magnitude axis
    ymin, ymax = axis.get_ylim()
    axis.set_ylim((ymax, ymin))

    axis.set_xlabel(x_label, fontsize="large")
    axis.set_ylabel(y_label, fontsize="large")

    axis.tick_params(axis='both', which='major', labelsize="large")

    axis.xaxis.set_major_locator(plticker.MultipleLocator(base=0.5))
    axis.xaxis.set_minor_locator(plticker.MultipleLocator(base=0.25))

    axis.yaxis.set_major_locator(plticker.MultipleLocator(base=1.0))
    axis.yaxis.set_minor_locator(plticker.MultipleLocator(base=0.5))

    fig.tight_layout()

    # Save plot
    if not os.path.isdir(plot_folder):
        os.mkdir(plot_folder)

    plot_fn = os.path.join(
        plot_folder,
        "cannon_cmd")

    plt.savefig("{}.pdf".format(plot_fn))
    plt.savefig("{}.png".format(plot_fn), dpi=300)


def plot_kiel_diagram(
    teffs,
    e_teffs,
    loggs,
    e_loggs,
    fehs,
    max_teff=4200,
    label="",):
    """
    """
    plt.close("all")
    fig, axis = plt.subplots()

    # Mask only those stars within the bounds of our trained Cannon model
    mask = teffs < max_teff

    # Plot 
    scatter = axis.scatter(
        teffs[mask],
        loggs[mask],
        zorder=1,
        c=fehs[mask],
        cmap="viridis",
    )

    cb = fig.colorbar(scatter, ax=axis)
    cb.set_label("[Fe/H]")

    axis.errorbar(
        x=teffs[mask],
        y=loggs[mask],
        xerr=e_teffs[mask],
        yerr=e_loggs[mask],
        zorder=0,
        ecolor="black",
        elinewidth=0.4,
        fmt=".",
    )

    # Flip axes
    ymin, ymax = axis.get_ylim()
    axis.set_ylim((ymax, ymin))

    xmin, xmax = axis.get_xlim()
    axis.set_xlim((xmax, xmin))

    axis.set_xlabel(r"$T_{\rm eff}$ (K)", fontsize="large")
    axis.set_ylabel(r"$\log g$", fontsize="large")

    axis.tick_params(axis='both', which='major', labelsize="large")

    axis.xaxis.set_major_locator(plticker.MultipleLocator(base=200))
    axis.xaxis.set_minor_locator(plticker.MultipleLocator(base=100))

    axis.yaxis.set_major_locator(plticker.MultipleLocator(base=0.1))
    axis.yaxis.set_minor_locator(plticker.MultipleLocator(base=0.05))

    fig.tight_layout()
    plt.savefig("paper/cannon_kiel_{}.png".format(label), dpi=200)
    plt.savefig("paper/cannon_kiel_{}.pdf".format(label))


def plot_theta_coefficients(
    sm,
    teff_scale=0.3,
    x_lims=(5700,6400),
    y_spec_lims=(0,2.5),
    y_theta_linear_lims=(-0.1,0.1),
    y_theta_quadratic_lims=(-0.1,0.1),
    y_theta_cross_lims=(-0.1,0.1),
    y_s2_lims=(-0.001,0.01),
    x_ticks=(500,100),
    linewidth=0.5,
    alpha=0.9,
    fn_label="",
    fn_suffix="",
    leg_loc="upper center",
    line_list=None,
    line_list_cm="cubehelix",
    species_to_plot=[],
    species_line_width=0.75,
    species_line_lims_spec=(1.6,2.0),
    species_line_lims_scatter=(0.003,0.004),
    only_plot_first_order_coeff=True,
    sm2=None,
    sm1_label="",
    sm2_label="",
    use_logarithmic_scale_axis=False,
    plot_folder="plots/",):
    """Plot fluxes, values of first order theta coefficients for Teff, logg,
    and [Fe/H], as well as model scatter - all against wavelength.

    Parameters
    ----------
    TODO

    plot_folder: str, default: "plots/"
        Folder to save plots to. By default just a subdirectory called plots.
    """
    # -------------------------------------------------------------------------
    # Setup
    # -------------------------------------------------------------------------
    plt.close("all")
    # Three axes if plotting only spectra, first order coeff, and the scatter
    if only_plot_first_order_coeff or sm.O == 1:
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(16, 6))
    
    # Five axes if we're plotting all theta coefficients
    else:
        fig, axes = plt.subplots(5, 1, sharex=True, figsize=(16, 7.5))

    fig.subplots_adjust(
        left=0.05,
        bottom=0.075,
        right=0.98,
        top=0.975,
        hspace=0.000,
        wspace=0.001)

    axes = axes.flatten()

    # We want to avoid plotting lines across the gaps we've excluded, so we're
    # going to insert nans in the breaks so that matplotlib leaves a gap. This
    # is a bit clunky, but this involves looping over each gap and inserting a
    # fake wavelength value and corresponding nan for the theta and scatter 
    # arrays.
    gap_px = np.argwhere(
        np.abs(sm.masked_wl[:-1] - sm.masked_wl[1:]) > 1.0)[:,0]
    gap_px = np.concatenate((gap_px+1, [sm.P]))

    px_min = 0

    wave = []
    theta = []
    scatter = []

    for px_max in gap_px:
        wave.append(np.concatenate(
            (sm.masked_wl[px_min:px_max], [sm.masked_wl[px_max-1]+1])))
        theta.append(np.concatenate(
            (sm.theta[px_min:px_max],
                np.atleast_2d(np.full(sm.N_COEFF, np.nan)))))
        scatter.append(np.concatenate((sm.s2[px_min:px_max], [np.nan])))

        px_min = px_max

    wave = np.concatenate(wave)
    theta = np.concatenate(theta)
    scatter = np.concatenate(scatter)

    # Adjust scale
    theta[:,1] *= teff_scale

    # Grab each set of coefficients (linear, quadratic, cross-term) and format
    # as appropriate for plotting
    vectorizer = PolynomialVectorizer(sm.label_names, 2)
    theta_lvec = vectorizer.get_human_readable_label_vector()

    # Format for plotting
    theta_lvec = theta_lvec.replace("teff", r"$T_{eff}$")
    theta_lvec = theta_lvec.replace("logg", r"$\log g$")
    theta_lvec = theta_lvec.replace("Fe_H", "[Fe/H]")

    if sm.L > 3:
        for abundance_i, abundance in enumerate(sm.label_names[3:]):
            label_i = 4 + abundance_i
            
            abundance_label = "[{}]".format(abundance.replace("_", "/"))

            theta_lvec =  \
                theta_lvec.replace(abundance, abundance_label)
    
    theta_lvec = theta_lvec.replace("*", r"$\times$")
    theta_lvec =  theta_lvec.replace("^2", r"$^2$")
    
    theta_lvec = theta_lvec.split(" + ")

    linear_term_ii = np.arange(sm.L) + 1
    quad_term_ii = np.array(
        [i for i in range(len(theta_lvec)) if "^" in theta_lvec[i]])
    cross_term_ii = np.array(
        [i for i in range(len(theta_lvec)) if "times" in theta_lvec[i]])

    # -------------------------------------------------------------------------
    # Panel 1: Spectra
    # -------------------------------------------------------------------------
    # Initialise teff colours
    cmap = cm.get_cmap("magma")
    teff_min = np.min(sm.training_labels[:,0])
    teff_max = np.max(sm.training_labels[:,0])

    # Do bad px masking
    masked_spectra = sm.training_data.copy()
    masked_spectra[sm.bad_px_mask] = np.nan

    # First plot spectra
    for star_i, star in enumerate(masked_spectra):
        teff = sm.training_labels[star_i, 0]
        colour = cmap((teff-teff_min)/(teff_max-teff_min))

        axes[0].plot(sm.wavelengths, star, linewidth=0.2, c=colour)

    # Only show teff_scale if != 1.0
    if teff_scale == 1.0:
        teff_label =  r"$T_{\rm eff}$"
    else:
        teff_label =  r"$T_{\rm eff} \times$" + "{:0.1f}".format(teff_scale)

    # -------------------------------------------------------------------------
    # Panel 2: First Order Coefficients
    # -------------------------------------------------------------------------
    labels = [teff_label, r"$\log g$", "[Fe/H]"]

    for label_i in linear_term_ii:
        axes[1].plot(
            wave,
            theta[:,label_i],
            linewidth=linewidth,
            alpha=alpha,
            label=theta_lvec[label_i],)

    axes[1].hlines(0, 3400, 7100, linestyles="dashed", linewidth=0.1)

    # -------------------------------------------------------------------------
    # [Optional] Panel 4 + 5: Quadratic + cross term coefficients
    # -------------------------------------------------------------------------
    if not only_plot_first_order_coeff and sm.O > 1:
        # Plot quadratic coefficents
        for quad_coeff_i in quad_term_ii:
            axes[2].plot(
                wave,
                theta[:,quad_coeff_i],
                linewidth=linewidth,
                alpha=alpha,
                label=theta_lvec[quad_coeff_i],)

        # Plos cross-term coefficients
        for cross_coeff_i in cross_term_ii:
            axes[3].plot(
                wave,
                theta[:,cross_coeff_i],
                linewidth=linewidth,
                alpha=alpha,
                label=theta_lvec[cross_coeff_i],)
        
        axes[2].set_ylabel(r"$\theta_{\rm Quadratic}$")
        axes[3].set_ylabel(r"$\theta_{\rm Cross}$")

        axes[2].set_ylim(y_theta_quadratic_lims)
        axes[3].set_ylim(y_theta_cross_lims)


    # -------------------------------------------------------------------------
    # Final Panel: Scatter
    # -------------------------------------------------------------------------
    axes[-1].plot(
        wave,
        scatter,
        linewidth=linewidth,
        label=sm1_label,
        alpha=alpha,
        color="darkturquoise")

    # If we've been given a second Stannon model, plot its scatter as well
    if sm2 is not None:
        scatter_sm2 = scatter.copy()
        scatter_sm2[~np.isnan(scatter_sm2)] = sm2.s2
        axes[-1].plot(
            wave,
            scatter_sm2,
            linewidth=linewidth,
            label=sm2_label,
            alpha=alpha,
            color="firebrick")

    if use_logarithmic_scale_axis:
        axes[-1].set_yscale("log")

    # -------------------------------------------------------------------------
    # [Optional] Atomic line plot
    # -------------------------------------------------------------------------
    # Overplot line list on spectrum and scatter subplots
    if line_list is not None and len(species_to_plot) > 0:
        # Remove any species not in our list
        species_mask = np.isin(line_list["ion"].values, species_to_plot)
        line_list_adopt = line_list[species_mask].copy()

        # Count how many unique species are in the line list
        unique_species = list(set(line_list_adopt["ion"].values))
        unique_species.sort()
        n_unique_species = len(unique_species)
        colour_i = np.arange(len(unique_species))/n_unique_species
        species_mapping_dict = OrderedDict(zip(unique_species, colour_i))

        # Get the colour map for our lines
        cmap = cm.get_cmap(line_list_cm)

        # Only print those in our wavelength range
        line_mask = np.logical_and(
            line_list_adopt["wl"].values > x_lims[0],
            line_list_adopt["wl"].values < x_lims[1],)
        
        for line_i, line_data in line_list_adopt[line_mask].iterrows():
            # Change arabic numbers to roman numerals
            species_str = line_data["ion"].replace("1", "I").replace("2", "II")

            # Label lines on spectral plot
            axes[0].vlines(
                x=line_data["wl"],
                ymin=species_line_lims_spec[0],
                ymax=species_line_lims_spec[1],
                linewidth=species_line_width,
                colors=cmap(species_mapping_dict[line_data["ion"]]),
                label=species_str,
                alpha=0.6,)
            
            # Label lines on scatter plot
            axes[-1].vlines(
                x=line_data["wl"],
                ymin=species_line_lims_scatter[0],
                ymax=species_line_lims_scatter[1],
                linewidth=species_line_width,
                colors=cmap(species_mapping_dict[line_data["ion"]]),
                label=species_str,
                alpha=0.6,)

    else:
        n_unique_species = 0

    # -------------------------------------------------------------------------
    # Final Setup
    # -------------------------------------------------------------------------
    for axis in axes:
        # Mask emission and telluric regions for all panels
        pplt.shade_excluded_regions(
            wave=sm.wavelengths,
            bad_px_mask=~sm.adopted_wl_mask,
            axis=axis,
            res_ax=None,
            colour="red",
            alpha=0.25,
            hatch=None)
        
        # Legend
        handles, labels = axis.get_legend_handles_labels()
        by_label = OrderedDict(zip(labels, handles))
        leg = axis.legend(
            handles=by_label.values(),
            labels=by_label.keys(),
            loc=leg_loc,
            ncol=np.max([sm.L+2, n_unique_species]),
            fontsize="small",)
        
        for legobj in leg.legendHandles:
            legobj.set_linewidth(1.5)

    axes[0].set_xlim(x_lims)
    axes[0].set_ylim(y_spec_lims)
    axes[1].set_ylim(y_theta_linear_lims)
    axes[-1].set_ylim(y_s2_lims)

    axes[0].set_ylabel(r"Flux (Norm.)")
    axes[1].set_ylabel(r"$\theta_{\rm Linear}$")
    axes[-1].set_ylabel(r"Scatter")

    axes[0].yaxis.set_major_locator(plticker.MultipleLocator(base=0.5))
    axes[0].yaxis.set_minor_locator(plticker.MultipleLocator(base=0.25))

    for ax in axes[1:-1]:
        ax.yaxis.set_major_locator(plticker.MultipleLocator(base=0.05))
        ax.yaxis.set_minor_locator(plticker.MultipleLocator(base=0.025))

    axes[-1].xaxis.set_major_locator(plticker.MultipleLocator(base=x_ticks[0]))
    axes[-1].xaxis.set_minor_locator(plticker.MultipleLocator(base=x_ticks[1]))

    plt.xlabel(r"Wavelength (${\rm \AA}$)")
    
    # Save plot
    if not os.path.isdir(plot_folder):
        os.mkdir(plot_folder)

    plot_fn = os.path.join(
        plot_folder,
        "theta_coefficients_{}{}.pdf".format(fn_label, fn_suffix))

    plt.savefig("{}.pdf".format(plot_fn))
    plt.savefig("{}.png".format(plot_fn), dpi=300)


def plot_spectra_comparison(
    sm,
    obs_join,
    fluxes,
    bad_px_masks,
    labels_all,
    source_ids,
    y_offset=1.8,
    x_lims=(5400,7000),
    x_ticks=(200,100),
    fn_label="",
    data_label="",
    star_name_col="simbad_name",
    sort_col_name=None,
    do_reverse_sort=True,
    do_plot_eps=False,
    fig_size=(12,8),
    data_plot_label="Observed",
    data_plot_colour="k",
    bp_rp_col="BP_RP_dr3",
    fluxes_2=None,
    fluxes_2_plot_label="",
    fluxes_2_plot_colour="",
    do_plot_galah_bands=False,
    n_leg_col=2,
    plot_folder="plots/",
    use_scatter_as_line_width=False,
    scatter_as_line_width_scale=1000,
    linewidth=0.2,):
    """Plot a set of observed spectra against their Cannon generated spectra
    equivalents.

    Parameters
    ----------
    TODO

    star_name_col: str, default: 'simbad_name'
        Column name to use for annotating the star name. If None, we use the
        index instead.

    plot_folder: str, default: "plots/"
        Folder to save plots to. By default just a subdirectory called plots.
    """
    # Intialise
    plt.close("all")

    # If plotting diagnostic plot, use custom size
    if fn_label == "d":
        n_inches = len(source_ids) * 2# / 3
        fig, ax = plt.subplots(1, 1, figsize=(12, n_inches))
    else:
        fig, ax = plt.subplots(1, 1, figsize=fig_size,)
    fig.subplots_adjust(hspace=0.001, wspace=0.001)

    # We want to sort based on a given column, but it's tricky since we have
    # multiple data stuctures. So what we'll do is to use the sort order
    # indices as the y axis offsets.
    if sort_col_name is not None and sort_col_name in obs_join.columns.values:
        # First reduce obs_join down to just the selected source_ids
        selected_mask = np.isin(obs_join.index, source_ids)

        sorted_indices = np.argsort(
            obs_join[selected_mask][sort_col_name].values)

        if do_reverse_sort:
            sorted_indices = sorted_indices[::-1]

        obs_join = obs_join[selected_mask].iloc[sorted_indices]
        fluxes = fluxes[selected_mask][sorted_indices]
        bad_px_masks = bad_px_masks[selected_mask][sorted_indices]
        labels_all = labels_all[selected_mask][sorted_indices]
        source_ids = obs_join.index.values

        if fluxes_2 is not None:
            fluxes_2 = fluxes_2[selected_mask][sorted_indices]

    # Mask out emission and telluric regions
    pplt.shade_excluded_regions(
        wave=sm.wavelengths,
        bad_px_mask=~sm.adopted_wl_mask,
        axis=ax,
        res_ax=None,
        colour="red",
        alpha=0.25,
        hatch=None)

    if do_plot_galah_bands:
        bands = {
            "blue":((4718, 4903), "dodgerblue"),
            "green":((5649,5873), "forestgreen"),
            "red":((6481, 6739), "tomato"),}
        
        for band in bands.keys():
            banded_region = np.logical_and(
                sm.wavelengths > bands[band][0][0],
                sm.wavelengths < bands[band][0][1],
            )
            pplt.shade_excluded_regions(
                wave=sm.wavelengths,
                bad_px_mask=banded_region,
                axis=ax,
                res_ax=None,
                colour=bands[band][1],
                alpha=0.2,
                hatch=None)

    # Do bad px masking
    masked_spectra = fluxes.copy()
    masked_spectra[bad_px_masks] = np.nan

    if fluxes_2 is not None:
        fluxes_2_masked = fluxes_2.copy()
        fluxes_2_masked[bad_px_masks] = np.nan

    # For every star in source_ids, plot blue and red spectra
    for star_i, source_id in enumerate(source_ids):
        # Get the index of the particular benchmark
        bm_i = int(np.argwhere(obs_join.index == source_id))

        # Generate a model spectrum (with nans for our excluded regions)
        labels = labels_all[bm_i]

        spec_gen = np.full(fluxes.shape[1], np.nan)
        spec_gen[sm.adopted_wl_mask] = sm.generate_spectra(labels)

        # Plot observed spectrum
        ax.plot(
            sm.wavelengths,
            masked_spectra[bm_i] + star_i*y_offset,
            linewidth=linewidth,
            c=data_plot_colour,
            label=data_plot_label,)

        # Plot model spectrum
        ax.plot(
            sm.wavelengths,
            spec_gen + star_i*y_offset,
            linewidth=linewidth,
            c="tomato",
            label=r"$\it{Cannon}$",)
        
        # [Optional] Plot the model scatter as uncertainties
        if use_scatter_as_line_width:
            s2 = np.full_like(sm.wavelengths, np.nan)
            s2[sm.adopted_wl_mask] = sm.s2 * scatter_as_line_width_scale

            ax.fill_between(
                x=sm.wavelengths,
                y1=spec_gen + star_i*y_offset + s2/2,
                y2=spec_gen + star_i*y_offset - s2/2,
                #linewidth=0.2,
                edgecolor=None,
                facecolor="tomato",
                #color="tomato",
                alpha=0.2,
                #interpolate=True,
                zorder=100)
        
        # [Optional] Plot third set of spectra
        if fluxes_2 is not None:
            ax.plot(
                sm.wavelengths,
                fluxes_2_masked[bm_i] + star_i*y_offset,
                linewidth=linewidth,
                c=fluxes_2_plot_colour,
                label=fluxes_2_plot_label,)

        # Label spectrum
        star_txt = (
            r"{}, $T_{{\rm eff}}={:0.0f}\,$K, "
            r"[Fe/H]$ = ${:+.2f}, $(BP-RP)={:0.2f}$")

        # Option to allow using the index column
        if star_name_col is None:
            name = obs_join.loc[source_id].name
        else: 
            name = obs_join.loc[source_id][star_name_col]
        
        star_txt = star_txt.format(
            name,
            labels[0],
            labels[2],
            obs_join.loc[source_id][bp_rp_col],)

        ax.text(
            x=x_lims[0]+(x_lims[1]-x_lims[0])/2,
            y=star_i*y_offset+1.6,
            s=star_txt,
            horizontalalignment="center",
        )

        # Only plot one set of legend items
        if star_i == 0:
            leg = ax.legend(loc="upper right", ncol=n_leg_col,)

            for legobj in leg.legendHandles:
                legobj.set_linewidth(1.5)
    
    ax.set_yticks([])
    ax.set_xlim(x_lims)
    ax.set_ylim((0, star_i*y_offset+2.4))

    ax.xaxis.set_major_locator(plticker.MultipleLocator(base=x_ticks[0]))
    ax.xaxis.set_minor_locator(plticker.MultipleLocator(base=x_ticks[1]))

    ax.set_xlabel(r"Wavelength (${\rm \AA}$)")
    plt.tight_layout()

    # Save plot
    if not os.path.isdir(plot_folder):
        os.mkdir(plot_folder)

    plot_fn = os.path.join(
        plot_folder,
        "cannon_spectra_comp_{}_{}".format(
            data_label, fn_label).replace("__", "_"))

    plt.savefig("{}.pdf".format(plot_fn))

    # Don't plot a PNG for the diagnostic plot of all spectra since the image
    # dimensions will be excessively large
    if fn_label != "d":
        plt.savefig("{}.png".format(plot_fn), dpi=300)

    if do_plot_eps:
        plt.savefig("{}.eps".format(plot_fn))



def plot_label_uncertainty_adopted_vs_true_labels(
    sm,
    n_bins=20,
    fn_label="",
    plot_folder="plots/",):
    """Function to plot histograms comparing the adopted and true label
    distributions (+the difference between them) at the conclusion of training
    a label uncertainties model. Currently works for three parameter and four
    parameter models.

    Parameters
    ----------
    sm: Stannon Model
        Trained *label uncertainties* Stannon model.

    n_bins: float, default: 20

    fn_label: string, default: ""
        Label of the filename.

    plot_folder: str, default: "plots/"
        Folder to save plots to. By default just a subdirectory called plots.
    """
    if sm.model_type != "label_uncertainties":
        raise ValueError("Stannon model must be label_uncertainties.")
    
    labels_adopt = sm.masked_labels.copy()
    labels_true = (sm.true_labels * sm.std_labels + sm.mean_labels).copy()

    delta_labels = labels_adopt - labels_true

    med_dl = np.median(delta_labels, axis=0)
    std_dl = np.std(delta_labels, axis=0)

    plt.close("all")
    if sm.L == 3:
        fig, ((ax_t, ax_g, ax_f), (ax_dt, ax_dg, ax_df)) = \
            plt.subplots(2, 3, figsize=(9, 6))
    else:
        fig, ((ax_t, ax_g, ax_f, ax_ti), (ax_dt, ax_dg, ax_df, ax_dti)) = \
            plt.subplots(2, 4, figsize=(12, 6))

    # -------------------------------------------------------------------------
    # Teff
    # -------------------------------------------------------------------------
    # Plot histogram for adopted and true labels
    _ = ax_t.hist(
        labels_adopt[:,0],
        bins=n_bins,
        alpha=0.5,
        label=r"$T_{\rm eff, adopt}$")
    
    _ = ax_t.hist(
        labels_true[:,0],
        bins=n_bins,
        alpha=0.5,
        label=r"$T_{\rm eff, true}$")
    
    ax_t.legend(loc="best")
    ax_t.set_xlabel(r"$T_{\rm eff}$")

    # Plot histogram of the *difference* between these two sets of labels
    _ = ax_dt.hist(delta_labels[:,0], bins=n_bins, alpha=0.5)
    ax_dt.set_xlabel(r"${\Delta}T_{\rm eff}$")

    # Plot text for median +/- std
    x_lims = ax_dt.get_xlim()
    y_lims = ax_dt.get_ylim()
    text = r"${:0.0f}\pm{:0.0f}\,K$".format(med_dl[0], std_dl[0])
    ax_dt.text(
        x=((x_lims[1]-x_lims[0])/2 + x_lims[0]), 
        y=0.5*(y_lims[1]-y_lims[0])+y_lims[0],
        s=text,
        horizontalalignment="center",)

    # -------------------------------------------------------------------------
    # logg
    # -------------------------------------------------------------------------
    # Plot histogram for adopted and true labels
    _ = ax_g.hist(
        labels_adopt[:,1],
        bins=n_bins,
        alpha=0.5,
        label=r"$\log g_{\rm adopt}$")
    
    _ = ax_g.hist(
        labels_true[:,1],
        bins=n_bins,
        alpha=0.5,
        label=r"$\log g_{\rm true}$")
    
    ax_g.legend(loc="best")
    ax_g.set_xlabel(r"$\log g$")

    # Plot histogram of the *difference* between these two sets of labels
    _ = ax_dg.hist(delta_labels[:,1], bins=n_bins, alpha=0.5)
    ax_dg.set_xlabel(r"$\Delta\log g$")

    # Plot text for median +/- std
    x_lims = ax_dg.get_xlim()
    y_lims = ax_dg.get_ylim()
    text = r"${:0.3f}\pm{:0.3f}\,$dex".format(med_dl[1], std_dl[1])
    ax_dg.text(
        x=((x_lims[1]-x_lims[0])/2 + x_lims[0]), 
        y=0.5*(y_lims[1]-y_lims[0])+y_lims[0],
        s=text,
        horizontalalignment="center",)

    # -------------------------------------------------------------------------
    # [Fe/H]
    # -------------------------------------------------------------------------
    # Plot histogram for adopted and true labels
    _ = ax_f.hist(
        labels_adopt[:,2],
        bins=n_bins,
        alpha=0.5,
        label=r"[Fe/H]$_{adopt}$")
    
    _ = ax_f.hist(
        labels_true[:,2],
        bins=n_bins,
        alpha=0.5,
        label=r"[Fe/H]$_{true}$")
    
    ax_f.legend(loc="best")
    ax_f.set_xlabel(r"[Fe/H]]")

    # Plot histogram of the *difference* between these two sets of labels
    _ = ax_df.hist(delta_labels[:,2], bins=n_bins, alpha=0.5)
    ax_df.set_xlabel(r"$\Delta$[Fe/H]")

    # Plot text for median +/- std
    x_lims = ax_df.get_xlim()
    y_lims = ax_df.get_ylim()
    text = r"${:0.3f}\pm{:0.3f}\,$dex".format(med_dl[2], std_dl[2])
    ax_df.text(
        x=((x_lims[1]-x_lims[0])/2 + x_lims[0]), 
        y=0.5*(y_lims[1]-y_lims[0])+y_lims[0],
        s=text,
        horizontalalignment="center",)

    # -------------------------------------------------------------------------
    # [Ti/H]
    # -------------------------------------------------------------------------
    # Plot histogram for adopted and true labels
    if sm.L == 4:
        _ = ax_ti.hist(
            labels_adopt[:,3],
            bins=n_bins,
            alpha=0.5,
            label=r"[Ti/H]$_{adopt}$")
        
        _ = ax_ti.hist(
            labels_true[:,3],
            bins=n_bins,
            alpha=0.5,
            label=r"[Ti/H]$_{true}$")
        
        ax_ti.legend(loc="best")
        ax_ti.set_xlabel(r"[Ti/H]]")

        # Plot histogram of the *difference* between these two sets of labels
        _ = ax_dti.hist(delta_labels[:,3], bins=n_bins, alpha=0.5)
        ax_dti.set_xlabel(r"$\Delta$[Ti/H]")

        # Plot text for median +/- std
        x_lims = ax_dti.get_xlim()
        y_lims = ax_dti.get_ylim()
        text = r"${:0.3f}\pm{:0.3f}\,$dex".format(med_dl[3], std_dl[3])
        ax_dti.text(
            x=((x_lims[1]-x_lims[0])/2 + x_lims[0]), 
            y=0.5*(y_lims[1]-y_lims[0])+y_lims[0],
            s=text,
            horizontalalignment="center",)

    # -------------------------------------------------------------------------
    # Tidy up and save
    # -------------------------------------------------------------------------
    plt.tight_layout()
    
    # Save plot
    if not os.path.isdir(plot_folder):
        os.mkdir(plot_folder)

    plot_fn = os.path.join(
        plot_folder,
        "adopted_vs_true_label_hists{}.pdf".format(fn_label))

    plt.savefig("{}.pdf".format(plot_fn))
    plt.savefig("{}.png".format(plot_fn), dpi=300)


def plot_delta_cannon_vs_marcs(
    obs_join,
    sm,
    fluxes_marcs_norm,
    delta_thresholds=(0.1, 0.05, 0.02),
    fig_size=(12,3),
    plot_smooth_interpolated_fluxes=False,
    s=None,
    bp_rp_col="BP_RP_dr3",
    wave_extent=(3500,7000),
    x_lims=(4000, 7000),
    xticks=(200,100),
    plot_folder="plots/",):
    """Plots a series of comparisons of Cannon vs MARCS spectra below the
    provided set of fractional flux tolerances.

    Parameters
    ----------
    obs_join: pandas DataFrame
        Dataframe of stellar properties.
    
    sm: Stannon object
        Trained Stannon model.

    fluxes_marcs_norm: 2D float array
        Normalised array of MARCS fluxes of shape [N_benchmark, N_lambda] 
        corresponding to the benchmarks used to train the Cannon model.

    delta_thresholds: float array, default: (0.1, 0.05, 0.02)
        Fractional flux thresholds to plot, where each value results in a
        subplot panel. For instance, delta_thresholds = (0.1, 0.05, 0.02) plots
        three panels showing only those wavelengths with fluxes within 10%, 5%,
        and 2%.

    fig_size: float tuple, default: (12, 6)
            Size of the figure.

    plot_smooth_interpolated_fluxes: boolean, default: False
        If True, we interpolate the fluxes so that the colour dimension is
        smoothly sampled.

    s: float, default: None
        Smoothing value to pass to scipy.interpolate.splrep if we have set
        plot_smooth_interpolated_fluxes = True.

    bp_rp_col: str, default: 'BP_RP_dr3'
        The column name to use for BP-RP.
        
    wave_extent: float tuple, default: (3500,7000)
        The full range of the wavelength scale used to train the Cannon.

    x_lims: float tuple, default: (4000, 7000)
        Limits on the wavelength scale to use when plotting.

    xticks: float tuple, default: (200, 100)
        Major and minor ticks to use for the wavelength axis.

    plot_folder: str, default: "plots/"
        Folder to save plots to. By default just a subdirectory called plots.
    """
    # Sort our benchmarks by their BP-RP colour
    is_cannon_benchmark = obs_join["is_cannon_benchmark"].values

    bprp = obs_join[is_cannon_benchmark][bp_rp_col].values
    bprp_ii = np.argsort(bprp)

    spec_cannon_all = np.vstack(
        [sm.generate_spectra(sm.training_labels[i]) for i in range(sm.S)])

    # Make sure gaps due to telluric regions are still present
    masked_cannon_fluxes = np.full_like(sm.training_data, np.nan)
    masked_cannon_fluxes[:, sm.adopted_wl_mask] = spec_cannon_all

    # Sort
    cannon_fluxes_sorted = masked_cannon_fluxes[bprp_ii]
    marcs_fluxes_sorted = fluxes_marcs_norm[bprp_ii]

    # Compute the fractional flux difference
    delta = (cannon_fluxes_sorted - marcs_fluxes_sorted) / cannon_fluxes_sorted

    # TODO
    if plot_smooth_interpolated_fluxes:
        n_bprp = sm.S
        bp_rp_sampled = np.linspace(np.min(bprp), np.max(bprp), n_bprp)

        delta_new = np.full_like(delta, np.nan)

        # Interpolate each spectral pixel
        for px_i in range(delta.shape[1]):
            tck_s = splrep(bprp[bprp_ii], delta[:,px_i], s=s)
            yy = BSpline(*tck_s)(bp_rp_sampled)
            delta_new[:,px_i] = yy
        
        delta = delta_new

    plt.close("all")
    fig, axes = plt.subplots(
        len(delta_thresholds),
        figsize=fig_size,
        sharex=True)

    # Plot one panel per provided flux threshold
    for dt_i, (dt, ax) in enumerate(zip(delta_thresholds, axes)):
        # Create a mask of the excluded regions to plot that is red where we
        # don't have Cannon spectra, and nan otherwise
        excl = np.isnan(cannon_fluxes_sorted)
        
        rgb_mask = np.array((
            excl*np.full_like(sm.training_data, 255),
            excl*np.full_like(sm.training_data, 0),
            excl*np.full_like(sm.training_data, 0)))
        rgb_mask = np.transpose(rgb_mask, (1,2,0))

        ax.imshow(rgb_mask,
            aspect="auto",
            extent=(wave_extent[0], wave_extent[1], bprp.max(), bprp.min()),
            interpolation="none")

        # Plot data
        dm = np.abs(delta) > dt
        delta_masked = delta.copy()
        delta_masked[dm] = np.nan
        
        ss = ax.imshow(
            delta_masked*100,
            aspect="auto",
            extent=(wave_extent[0], wave_extent[1], bprp.max(), bprp.min()),
            interpolation="none",
            cmap="PRGn")
        
        # Other plot formatting
        ax.set_xlim(x_lims[0], x_lims[1])
        ax.set_title(
            r"$\Delta{{\rm Flux}} < $ {:0.0f}%".format(dt*100),
            fontsize="small")

        fmt = lambda x, pos: r'${:+2.1f}$'.format(x)
        cb = fig.colorbar(
            ss, ax=ax, pad=0.01, fraction=0.05, aspect=5, format=fmt,)
        cb.ax.minorticks_on()
        cb.set_label(r"$\Delta{\rm Flux}$ (%)")
        
        ax.xaxis.set_major_locator(plticker.MultipleLocator(base=xticks[0]))
        ax.xaxis.set_minor_locator(plticker.MultipleLocator(base=xticks[1]))

        ax.yaxis.set_major_locator(plticker.MultipleLocator(base=1.0))
        ax.yaxis.set_minor_locator(plticker.MultipleLocator(base=0.5))

        if dt_i < len(delta_thresholds) - 1:
            ax.set_xticks([])

    # Final formatting + saving
    fig.subplots_adjust(
        wspace=0.1, hspace=0.5, right=0.98, left=0.05, top=0.90, bottom=0.20)
    fig.supylabel(r"$BP-RP$")
    ax.set_xlabel("Wavelength")
    plt.tight_layout()
    
    # Save plot
    if not os.path.isdir(plot_folder):
        os.mkdir(plot_folder)

    plot_fn = os.path.join(
        plot_folder,
        "cannon_vs_marcs_delta_flux")

    plt.savefig("{}.pdf".format(plot_fn))
    plt.savefig("{}.png".format(plot_fn), dpi=300)


def plot_scatter_histogram_comparison(
    sm1,
    sm2,
    sm_1_label,
    sm_2_label,
    n_bins=250,
    hist_bin_lims=(0, 0.0005),
    plot_folder="plots/",):
    """Plots a histogram comparison of the fitted model scatters for two 
    different trained Cannon models.

    Parameters
    ----------
    sm1, sm2: Stannon object
        Trained Stannon objects to compare.
    
    sm_1_label, sm_2_label: str
        Model labels to plot on legend.

    n_bins: int, default: 250
        Number of histogram bins.

    his_bin_lims: foat tuple, default (0, 0.0005)
        Lower and upper scatter limits to consider.

    plot_folder: str, default: "plots/"
        Folder to save plots to. By default just a subdirectory called plots.
    """
    bins = np.linspace(hist_bin_lims[0], hist_bin_lims[1], n_bins)
    plt.close("all")

    fig, ax = plt.subplots(1, figsize=(12, 4))
    _ = ax.hist(sm1.s2, bins=bins, label=sm_1_label, alpha=0.5)
    _ = ax.hist(sm2.s2, bins=bins, label=sm_2_label, alpha=0.5)
    ax.legend()
    ax.set_xlim(-0.000005, hist_bin_lims[1])

    plt.tight_layout()

    # Save plot
    if not os.path.isdir(plot_folder):
        os.mkdir(plot_folder)

    plot_fn = os.path.join(
        plot_folder,
        "cannon_model_scatter_comparison_hist",)

    plt.savefig("{}.pdf".format(plot_fn))
    plt.savefig("{}.png".format(plot_fn), dpi=300)


def plot_abundance_trend_recovery(
    obs_join,
    vf05_full_file,
    vf05_sampled_file,
    vf05_teff_lim=4500,
    vf05_logg_lim=3.0,
    vf05_feh_lim=-1.0,
    X_Fe_lims=(-0.275,0.45),
    show_offset=True,
    X_Fe_ticks=(0.2,0.1,0.2,0.1),
    plot_folder="plots/",):
    """Function to compare literature [Ti/Fe] to that predicted from GALAH-Gaia
    chemodynamic relations, and overplot the adopted sample of binary benchmark
    FGK primaries. The literature sample is Valenti & Fischer 2005.

    Note: Currently only [Ti/Fe] is supported.

    Parameters
    ----------
    obs_join: pandas DataFrame
        Dataframe of stellar properties.

    vf05_full_file: str
        Filepath to Valenti & Fischer 2005 data with Gaia DR3 crossmatch.

    vf05_sampled_file: str
        Filepath to sampled/predicted parameters for VF05 stars.
    
    vf05_teff_lim: int, default: 4500
        Lower temperature limit to adopt when plotting VF05 stars.

    vf05_logg_lim: float, default: 3.0
        Lower logg limit to adopt when plotting VF05 stars.

    vf05_feh_lim: float, default: -1.0
        Lower [Fe/H] limit to adopt when plotting VF05 stars.

    X_Fe_lims: float tuple, default: (-0.275,0.45)
        Lower and upper limits to adopt for [X/Fe] when plotting.

    show_offset: bool, default: True
        Whether to print offset +/- std on plot.

    X_Fe_ticks: float tuple, default: (0.2,0.1,0.2,0.1)
        [X/Fe] major and minor ticks for each axis.

    plot_folder: str, default: "plots/"
        Folder to save plots to. By default just a subdirectory called plots.
    """
    # Import VF05 full file
    vf05_full = pd.read_csv(vf05_full_file, sep="\t", dtype={"source_id":str})
    vf05_full.set_index("source_id", inplace=True)
    
    # Import VF05 sampled file
    vf05_sampled = pd.read_csv(
        vf05_sampled_file,
        delim_whitespace=True,
        dtype={"GaiaID":str})
    
    vf05_sampled.rename(columns={"GaiaID":"source_id"}, inplace=True)
    vf05_sampled.set_index("source_id", inplace=True)

    # Join both these together
    vf05_join = vf05_full.join(vf05_sampled, "source_id")

    # Create a mask on Teff and logg to match the valid range of the mapping
    in_range = np.logical_and(
        vf05_join["[Fe/H]"].values > vf05_feh_lim,
        np.logical_and(
            vf05_join["Teff"].values > vf05_teff_lim,
            vf05_join["log(g)"].values > vf05_logg_lim))

    n_stars = np.sum(~np.isnan(vf05_join["[Fe/H]"].values[in_range]))
    print("{} stars".format(n_stars))

    # Make plot
    plt.close("all")
    fig, axis = plt.subplots()
    fig.subplots_adjust(left=0.1, bottom=0.1, right=0.9, top=0.95, wspace=0.5)

    # TODO: proper uncertainties?
    sigmas = np.zeros_like(vf05_join["[Ti/Fe]_true"].values[in_range])

    axis, resid_ax = pplt.plot_std_comp_generic(
        fig=fig,
        axis=axis,
        lit=vf05_join["[Ti/Fe]_true"].values[in_range],
        e_lit=sigmas,
        fit=vf05_join["[Ti/Fe]_pred"].values[in_range],
        e_fit=sigmas,
        colour=vf05_join["[Fe/H]"].values[in_range],
        fit_label=r"[Ti/Fe] (Predicted)",
        lit_label=r"[Ti/Fe] (Valenti & Fischer 2005)",
        cb_label=r"[Fe/H]",
        x_lims=X_Fe_lims,
        y_lims=X_Fe_lims,
        cmap="viridis",
        show_offset=show_offset,
        ticks=X_Fe_ticks,
        return_axes=True,
        scatter_label="Valenti & Fischer 2005",)

    # Print offset
    delta_Ti_Fe_vf05 = (vf05_join["[Ti/Fe]_true"].values[in_range]
                        - vf05_join["[Ti/Fe]_pred"].values[in_range])
    
    print("Δ[Ti/Fe] = {:+0.3f} +/- {:0.3f}".format(
        np.nanmedian(delta_Ti_Fe_vf05), np.nanstd(delta_Ti_Fe_vf05)))

    # Plot the overlapping points
    feh_min = np.nanmin(vf05_join["[Fe/H]"].values[in_range])
    feh_max = np.nanmax(vf05_join["[Fe/H]"].values[in_range])
    norm = plt.Normalize(feh_min, feh_max)

    is_binary = obs_join["is_cpm"].values

    _ = axis.scatter(
        x=obs_join[is_binary]["label_adopt_Ti_Fe"].values,
        y=obs_join[is_binary]["Ti_Fe_monty"].values,
        c=obs_join[is_binary]["label_adopt_feh"].values,
        norm=norm,
        edgecolor="k",
        linewidths=1.5,
        label="Observed")
    
    delta_Ti_Fe = (obs_join[is_binary]["label_adopt_Ti_Fe"].values
                    - obs_join[is_binary]["Ti_Fe_monty"].values)
    
    _ = resid_ax.scatter(
        x=obs_join[is_binary]["label_adopt_Ti_Fe"].values,
        y=delta_Ti_Fe,
        c=obs_join[is_binary]["label_adopt_feh"].values,
        norm=norm,
        edgecolor="k",
        linewidths=1.5,)

    resid_ax.set_ylabel(r"${\rm lit}-{\rm pred}$")

    resid_ax.yaxis.set_major_formatter(
        plticker.StrMethodFormatter(r"${x:+.1f}$"))

    #leg = axis.legend(loc="best")
    plt.tight_layout()

    # Save plot
    if not os.path.isdir(plot_folder):
        os.mkdir(plot_folder)

    plot_fn = os.path.join(
        plot_folder,
        "vf05_Ti_Fe_vs_predicted")

    plt.savefig("{}.pdf".format(plot_fn))
    plt.savefig("{}.png".format(plot_fn), dpi=300)


def plot_spectra_comp_with_atomic_features(
    sm,
    wave_marcs,
    fluxes_marcs_norm,
    wave_min,
    wave_max,
    star_names,
    BP_RP,
    n_panels=1,
    fig_size=(16,7.5),
    linewidth=0.5,
    alpha=0.6,
    fn_label="",
    fn_suffix="",
    plot_folder="plots/",
    leg_loc="lower center",
    line_list=None,
    line_list_cm="cubehelix",
    species_to_plot=["Ca 1", "Ti 1", "Fe 1", "Mg 1", "Al 1", "Na 1",],
    species_line_width=0.75,
    species_line_lims_spec=(1.6,2.0),):
    """Plots a comparison of pseudo-continuum normalised observed, Cannon, and
    synthetic spectra over many panels with overplotted atomic absorption
    features.

    Plots are saved as:
        <plot_folder>/spec_comparison_<source_id><fn_label><fn_suffix>.pdf

    Parameters
    ----------
    sm: Stannon object
        Trained Stannon object.

    wave_marcs, fluxes_marcs_norm: 2D float array
        Wavelength scale and spectra for MARCS synthetic spectra, of shape
        [n_star, n_px_marcs].

    wave_min, wave_max: float
        Minimum and maximum wavelengths to plot.

    plot_folder: str, default: "plots/"
        Folder to save plots to. By default just a subdirectory called plots.

    star_names: str list
        List of human readable star names to add to the plot, of shape 
        [n_star].

    BP_RP: float list
        BP-RP values for each star to add to the plot, of shape [n_star].

    n_panels: int, default: 1
        Number of panels to have, where wavelength_range / n_panels is the
        width of each panel.

    fig_size: float tuple, default: (16,7.5)
        Size of the figure.

    linewidth: float, default: 0.5
        Linewidth of spectra when plotting.

    alpha: float, default: 0.6
        Alpha value for spectra when plotting.

    fn_label, fn_suffix: str, default: ""
        String label components of filename, see above.

    plot_folder: str, default: "plots/"
        Relative or absolute filepath to save plots to.

    leg_loc: str, default: "lower center"
        Legend location when plotting.

    line_list: pd.DataFrame, default: None
        DataFrame of line list data. If None, no lines are plotted.

    line_list_cm: default: "cubehelix"
        Colourmap to use for the line list.

    species_to_plot: str list default: ["Ca 1", "Ti 1", "Fe 1", "Mg 1",]
        List of atomic species to plot.

    species_line_width: float, default: 0.75
        Width of atomic line absorption markers.
    
    species_line_lims_spec: float list, default: species_line_lims_spec
        Lower and upper y axis limits of atomic line aborption markers.
    """
    # -------------------------------------------------------------------------
    # Setup
    # -------------------------------------------------------------------------
    # We want to avoid plotting lines across the gaps we've excluded, so we're
    # going to insert nans in the breaks so that matplotlib leaves a gap. This
    # is a bit clunky, but this involves looping over each gap and inserting a
    # fake wavelength value and corresponding nan for the theta and scatter 
    # arrays.
    gap_px = np.argwhere(
        np.abs(sm.masked_wl[:-1] - sm.masked_wl[1:]) > 1.0)[:,0]
    gap_px = np.concatenate((gap_px+1, [sm.P]))

    px_min = 0

    wave = []

    for px_max in gap_px:
        wave.append(np.concatenate(
            (sm.masked_wl[px_min:px_max], [sm.masked_wl[px_max-1]+1])))

        px_min = px_max

    wave = np.concatenate(wave)

    # -------------------------------------------------------------------------
    # Panel 1: Spectra
    # -------------------------------------------------------------------------
    # Do bad px masking
    masked_spectra = sm.training_data.copy()
    masked_spectra[sm.bad_px_mask] = np.nan

    # First plot spectra
    for star_i, _ in enumerate(masked_spectra):
        # Initialise plot
        plt.close("all")

        # Either one panel or many panels
        if n_panels == 1:
            fig, axes = plt.subplots(1, 1, figsize=fig_size)
            wave_bounds_all = np.array((wave_min, wave_max,))
            axes = [axes]
        else:
            fig, axes = plt.subplots(nrows=n_panels, ncols=1, figsize=fig_size)
            wave_bounds_all = np.linspace(wave_min, wave_max, n_panels+1,)

        source_id = sm.training_ids[star_i]

        # Generate a model spectrum (with nans for our excluded regions)
        labels = sm.training_labels[star_i]

        spec_gen = np.full(masked_spectra.shape[1], np.nan)
        spec_gen[sm.adopted_wl_mask] = sm.generate_spectra(labels)

        for panel_i in range(n_panels):
            wave_bounds = (
                wave_bounds_all[panel_i], wave_bounds_all[panel_i+1])

            # Create masks
            obs_wl_mask = np.logical_and(
                sm.wavelengths >= wave_bounds[0],
                sm.wavelengths < wave_bounds[1],)
            
            marcs_wl_mask = np.logical_and(
                wave_marcs >= wave_bounds[0],
                wave_marcs < wave_bounds[1],)

            # observed spectrum
            axes[panel_i].plot(
                sm.wavelengths[obs_wl_mask],
                masked_spectra[star_i][obs_wl_mask],
                linewidth=linewidth,
                alpha=alpha,
                c="k",
                label="Observed",)

            # Cannon spectrum
            axes[panel_i].plot(
                sm.wavelengths[obs_wl_mask],
                spec_gen[obs_wl_mask],
                linewidth=linewidth,
                alpha=alpha,
                c="r",
                label="Cannon",)

            # model spectrum
            axes[panel_i].plot(
                wave_marcs[marcs_wl_mask],
                fluxes_marcs_norm[star_i][marcs_wl_mask],
                linewidth=linewidth,
                alpha=alpha,
                c="b",
                label="MARCS",)

            # -----------------------------------------------------------------
            # [Optional] Atomic line plot
            # -----------------------------------------------------------------
            # Overplot line list on spectrum and scatter subplots
            if line_list is not None and len(species_to_plot) > 0:
                # Remove any species not in our list
                species_mask = np.isin(line_list["ion"].values, species_to_plot)
                line_list_adopt = line_list[species_mask].copy()

                # Count how many unique species are in the line list
                unique_species = list(set(line_list_adopt["ion"].values))
                unique_species.sort()
                n_unique_species = len(unique_species)
                colour_i = np.arange(len(unique_species))/n_unique_species
                species_mapping_dict = \
                    OrderedDict(zip(unique_species, colour_i))

                # Get the colour map for our lines
                cmap = cm.get_cmap(line_list_cm)

                # Only print those in our wavelength range
                line_mask = np.logical_and(
                    line_list_adopt["wl"].values >= wave_bounds[0],
                    line_list_adopt["wl"].values < wave_bounds[1],)
                
                for line_i, line_data in line_list_adopt[line_mask].iterrows():
                    # Change arabic numbers to roman numerals
                    species_str = \
                        line_data["ion"].replace("1", "I").replace("2", "II")

                    # Label lines on spectral plot
                    axes[panel_i].vlines(
                        x=line_data["wl"],
                        ymin=species_line_lims_spec[0],
                        ymax=species_line_lims_spec[1],
                        linewidth=species_line_width,
                        colors=cmap(species_mapping_dict[line_data["ion"]]),
                        label=species_str,
                        alpha=0.6,)
                    
                    axes[panel_i].text(
                        x=line_data["wl"],
                        y=species_line_lims_spec[1],
                        s=line_data["ion"],
                        fontsize="xx-small",
                        horizontalalignment="center")
            else:
                n_unique_species = 0

            # -----------------------------------------------------------------
            # Final Setup
            # -----------------------------------------------------------------
            # Mask emission and telluric regions for all panels
            pplt.shade_excluded_regions(
                wave=sm.wavelengths[obs_wl_mask],
                bad_px_mask=~sm.adopted_wl_mask[obs_wl_mask],
                axis=axes[panel_i],
                res_ax=None,
                colour="red",
                alpha=0.25,
                hatch=None)
            
            # Legend
            handles, leg_labels = axes[panel_i].get_legend_handles_labels()
            by_label = OrderedDict(zip(leg_labels, handles))
            leg = axes[panel_i].legend(
                handles=by_label.values(),
                labels=by_label.keys(),
                loc=leg_loc,
                ncol=n_unique_species+3,
                fontsize="x-small",)
            
            for legobj in leg.legendHandles:
                legobj.set_linewidth(1.5)

            axes[panel_i].set_xlim((wave_bounds[0], wave_bounds[1]))
            axes[panel_i].set_ylim((-0.1, 2.1))
            #axes[0].set_ylim(y_spec_lims)

            #axes[0].set_ylabel(r"Flux (Norm.)")

            axes[panel_i].xaxis.set_major_locator(
                plticker.MultipleLocator(base=1))
            axes[panel_i].xaxis.set_minor_locator(
                plticker.MultipleLocator(base=0.5))
        
        # Title
        star_txt = (
            r"{} ({}), $T_{{\rm eff}}={:0.0f}\,$K, "
            r"[Fe/H]$ = ${:+.2f}, $(BP-RP)={:0.2f}$")
        star_txt = star_txt.format(
            star_names[star_i],
            source_id,
            labels[0],
            labels[2],
            BP_RP[star_i],)
        
        axes[0].set_title(star_txt)

        plt.xlabel(r"Wavelength (${\rm \AA}$)")
        
        plt.tight_layout()

        # Save plot
        if not os.path.isdir(plot_folder):
            os.mkdir(plot_folder)

        plot_fn = os.path.join(
            plot_folder,
            "spec_comparison_{}{}{}".format(source_id, fn_label, fn_suffix))

        plt.savefig("{}.pdf".format(plot_fn))
        plt.savefig("{}.png".format(plot_fn), dpi=500)


def plot_theta_coefficient_barcode_plot(
    sm,
    do_sort_theta_coeff=True,
    x_binning=1,
    x_lims=(5000,6800),
    y_spec_lims=(0,2.5),
    x_ticks=(100,25),
    figsize=(18, 6),
    fn_label="",
    fn_suffix="",
    plot_folder="plots/",):
    """Plot theta 'barcode'plot with two panels: 
        1) pseudocontinuum normalised training fluxes (coloured by Teff).
        2) 'barcode' plot of theta coefficients for all Cannon terms and all
           pixels, shown using a diverging colour map and ordered by the 
           standard deviation of each term (as a proxy for its importance).

    Saved as:
    <plot_folder>/barcode_<L>L_<S>S_<S>P_binning_x<B>_<fn_label><fn_suffix>.pdf

    Where L, S, P, and B are the number of labels, size of the training sample,
    number of pixels, and binning to be applied to the theta coefficients for
    aiding visualisation when plotting high resolution spectra.

    Parameters
    ----------
    sm: Stannon object
        Trained Stannon object.

    do_sort_theta_coeff: boolean, defaullt: True
        Whether to order theta coefficients by their standard deviation.
        
    x_binning: int, default: 1
        Binning to apply to theta coefficients.

    x_lims: float tuple, default: (5000,6000)
        X axis wavelength limits when plotting.

    y_spec_lims: float tuple, default: (0,2.5)
        Y axis flux limits when plotting.

    x_ticks: float tuple, default: (200,100)
        X axis major and minor ticks to use when plotting.

    fig_size: float tuple, default: (16,7.5)
        Size of the figure.

    fn_label, fn_suffix: str, default: ""
        String label components of filename, see above.

    plot_folder: str, default: "plots/"
        Relative or absolute filepath to save plots to.
    """
    # -------------------------------------------------------------------------
    # Setup
    # -------------------------------------------------------------------------
    plt.close("all")
    
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=figsize,)
    
    fig.subplots_adjust(
        left=0.08,
        bottom=0.1,
        right=0.98,
        top=0.925,
        hspace=0.04,
        wspace=0.001)

    axes = axes.flatten()

    # We want to avoid plotting lines across the gaps we've excluded, so we're
    # going to insert nans in the breaks so that matplotlib leaves a gap. This
    # is a bit clunky, but this involves looping over each gap and inserting a
    # fake wavelength value and corresponding nan for the theta and scatter 
    # arrays.
    gap_px = np.argwhere(
        np.abs(sm.masked_wl[:-1] - sm.masked_wl[1:]) > 1.0)[:,0]
    gap_px = np.concatenate((gap_px+1, [sm.P]))

    px_min = 0

    wave = []
    theta = []
    scatter = []

    for px_max in gap_px:
        wave.append(np.concatenate(
            (sm.masked_wl[px_min:px_max], [sm.masked_wl[px_max-1]+1])))
        theta.append(np.concatenate(
            (sm.theta[px_min:px_max],
                np.atleast_2d(np.full(sm.N_COEFF, np.nan)))))
        scatter.append(np.concatenate((sm.s2[px_min:px_max], [np.nan])))

        px_min = px_max

    wave = np.concatenate(wave)
    theta = np.concatenate(theta)
    scatter = np.concatenate(scatter)

    # [Optional] Binning
    if x_binning > 1:
        bin_means, bin_edges, bin_num = binned_statistic(
            x=wave,
            values=theta.T,
            statistic="mean",
            bins=len(wave)//x_binning,)
        
        theta_unbinnned = theta.copy()
        theta = bin_means.T

        wave_unbinned = wave.copy()
        wave = bin_edges[:-1] + np.nanmedian(np.diff(wave))/2

    # Wavelength mask
    wave_mask = np.logical_and(wave > x_lims[0], wave < x_lims[1])
    wave = wave[wave_mask]
    theta = theta[wave_mask]

    # Grab each set of coefficients (linear, quadratic, cross-term) and format
    # as appropriate for plotting
    vectorizer = PolynomialVectorizer(sm.label_names, sm.O)
    theta_lvec = vectorizer.get_human_readable_label_vector()

    # Format for plotting
    theta_lvec = theta_lvec.replace("teff", r"$T_{eff}$")
    theta_lvec = theta_lvec.replace("logg", r"$\log g$")
    theta_lvec = theta_lvec.replace("Fe_H", "[Fe/H]")

    if sm.L > 3:
        for abundance_i, abundance in enumerate(sm.label_names[3:]):
            label_i = 4 + abundance_i
            
            abundance_label = "[{}]".format(abundance.replace("_", "/"))

            theta_lvec =  \
                theta_lvec.replace(abundance, abundance_label)
    
    theta_lvec = theta_lvec.replace("*", r"$\times$")
    theta_lvec =  theta_lvec.replace("^2", r"$^2$")
    
    theta_lvec = theta_lvec.split(" + ")

    # Sort theta coefficients by standard deviation
    n_coeff = sm.theta.shape[1]

    if do_sort_theta_coeff:
        theta_std = np.nanstd(theta, axis=0)
        ii = np.argsort(theta_std)
    else:
        ii = np.arange(0, n_coeff)

    # -------------------------------------------------------------------------
    # Panel 1: Spectra
    # -------------------------------------------------------------------------
    # Initialise teff colours
    cmap = cm.get_cmap("magma")
    teff_min = np.min(sm.training_labels[:,0])
    teff_max = np.max(sm.training_labels[:,0])

    # Do bad px masking
    masked_spectra = sm.training_data.copy()
    masked_spectra[sm.bad_px_mask] = np.nan

    # First plot spectra
    for star_i, spectrum in enumerate(masked_spectra):
        teff = sm.training_labels[star_i, 0]
        colour = cmap((teff-teff_min)/(teff_max-teff_min))

        axes[0].plot(sm.wavelengths, spectrum, linewidth=0.2, c=colour)

    # -------------------------------------------------------------------------
    # Panel 2: Coefficients
    # -------------------------------------------------------------------------
    theta_min = np.nanmin(theta[:,1:])
    theta_max = np.nanmax(theta[:,1:])
    theta_scaled = (theta - theta_min) / (theta_max - theta_min)

    # Sort
    theta_lvec = np.array(theta_lvec)[ii]
    theta_scaled = theta_scaled[:,ii]

    cmap_theta = cm.get_cmap("PRGn")

    # Loop over all coefficients
    for coeff_i in range(n_coeff-1):

        desc = "Plotting barcode coeffs for {}/{}".format(coeff_i+1, n_coeff-1)

        # Loop over all pixels, draw a rectangle for each. We need to be
        # careful about computing delta wave in the presence of the dummy NaN
        # pixels we inserted
        for px_i in tqdm(range(len(wave)), desc=desc, leave=False):
            # Skip if we encounter one of our fake 'NaN' pixels
            if theta[px_i, coeff_i] == np.nan:
                continue

            if px_i == 0:
                delta_wave = wave[px_i+1] - wave[px_i]

            elif px_i == len(wave)-1:
                delta_wave = wave[px_i] - wave[px_i-1]

            else:
                delta_wave = np.min((
                    wave[px_i+1] - wave[px_i],
                    wave[px_i] - wave[px_i-1],))

            rect = Rectangle(
                xy=(wave[px_i]-delta_wave/2, coeff_i),
                width=delta_wave,
                height=1,
                facecolor=cmap_theta(theta_scaled[px_i, coeff_i]),
                edgecolor=None,
                linewidth=None,)
            
            axes[1].add_patch(rect)

    axes[1].set_yticks(np.arange(0.5,n_coeff-0.5))
    axes[1].set_yticklabels(theta_lvec[:-1])

    # -------------------------------------------------------------------------
    # Final Setup
    # -------------------------------------------------------------------------
    # Mask emission and telluric regions for all panels
    for axis in axes:
        pplt.shade_excluded_regions(
            wave=sm.wavelengths,
            bad_px_mask=~sm.adopted_wl_mask,
            axis=axis,
            res_ax=None,
            colour="red",
            alpha=0.25,
            hatch=None)
    
    # Title
    base_labels = [r"$T_{\rm eff}$", "log g"]

    chemical_labels = \
        ["[{}]".format(X.replace("_", "/")) for X in sm.label_names[2:]]
    
    formatted_labels = ", ".join(base_labels + chemical_labels)

    title = "{}O, {}L, {}S, {}P: {}".format(
        sm.O, sm.L, sm.S, sm.P, formatted_labels)

    axes[0].set_title(title)

    axes[0].set_xlim(x_lims)
    axes[0].set_ylim(y_spec_lims)

    axes[1].set_ylim(0,n_coeff-1)

    axes[0].set_ylabel(r"Flux (Norm.)")
    axes[1].set_ylabel(r"$\theta$")

    axes[0].yaxis.set_major_locator(plticker.MultipleLocator(base=0.5))
    axes[0].yaxis.set_minor_locator(plticker.MultipleLocator(base=0.25))

    axes[1].xaxis.set_major_locator(plticker.MultipleLocator(base=x_ticks[0]))
    axes[1].xaxis.set_minor_locator(plticker.MultipleLocator(base=x_ticks[1]))

    axes[1].tick_params(axis='both', which='major', labelsize="small")
    axes[1].tick_params(axis='y', which='major', labelsize="xx-small")

    plt.xlabel(r"Wavelength (${\rm \AA}$)")
    
    # Save plot
    if not os.path.isdir(plot_folder):
        os.mkdir(plot_folder)

    plot_fn = os.path.join(
        plot_folder,
        "barcode_{}L_{}S_{}P_binning_x{}{}{}".format(
            sm.L,
            sm.S,
            sm.P,
            x_binning,
            fn_label,
            fn_suffix))

    plt.savefig("{}.pdf".format(plot_fn))


def plot_label_resid_vs_snr(
    sm,
    snr,
    resid,
    n_per_snr_slice=50,
    figsize=(12, 6),
    plot_folder="plots/",):
    """Plots a 3 panel plot (Teff, logg, chemistry) of label recovery residuals
    in cross-validation as a function of spectral SNR. Stars are grouped into
    sets of n_per_snr_slice stars, with a median and standard deviation
    computed for each SNR slice. The median is plotted as a scatter plot, and
    shaded regions are plotted to correspond to the standard deviation of each
    slice.

    Parameters
    ----------
    sm: Stannon object
        Trained Stannon object.

    snr: 1D float array
        SNR of the training star specta.

    resid: 2D float array
        Residuals between input training labels and cross-validation label
        recovery, of shape [N_star, N_label].

    n_per_snr_slice: int, default: 50
        Number of stars to include for each SNR slice.

    fig_size: float tuple, default: (12, 6)
        Size of the figure.

    plot_folder: str, default: "plots/"
        Relative or absolute filepath to save plots to.
    """
    # Sort in SNR order
    snr_ii = np.argsort(snr)
    snr = snr[snr_ii]
    resid = resid[snr_ii]

    # Work out how many slices
    rmdr = sm.S % n_per_snr_slice
    n_slices = \
        sm.S // n_per_snr_slice if rmdr == 0 else sm.S // n_per_snr_slice + 1

    # Create new arrays
    snr_slices = np.array(
        [np.nanmedian(snr[si*n_per_snr_slice:(si+1)*n_per_snr_slice]) 
         for si in range(n_slices)])
    resid_slices = np.zeros( (n_slices, sm.L),)
    std_slices = np.zeros( (n_slices, sm.L),)

    # Intialise plot
    plt.close("all")
    fig, (ax_teff, ax_logg, ax_chem) = plt.subplots(
        nrows=3, sharex=True, figsize=figsize)

    # Grab Matplotlib default colour cycle, and use this to ensure that the
    # point/line colour matches the shaded region.
    colours = plt.rcParams['axes.prop_cycle'].by_key()["color"]

    # Loop over each label
    for lbl_i, label in enumerate(sm.label_names):
        # Compute median and standard deviation for each SNR slice
        xx = np.abs(resid[:, lbl_i])
        xx_med = np.array(
            [np.nanmedian(xx[si*n_per_snr_slice:(si+1)*n_per_snr_slice])
            for si in range(n_slices)])
        xx_std = np.array(
            [np.nanstd(xx[si*n_per_snr_slice:(si+1)*n_per_snr_slice])
            for si in range(n_slices)])

        # Store
        resid_slices[:, lbl_i] = xx_med
        std_slices[:, lbl_i] = xx_std

        # Plot median line and standard deviation shaded region
        if label == "teff":
            ax = ax_teff
            plt_lbl = r"$T_{\rm eff}$"
        elif label == "logg":
            ax = ax_logg
            plt_lbl = r"$\log g$"
        else:
            ax = ax_chem
            plt_lbl = "[{}]".format(label.replace("_", "/"))
        
        ax.plot(
            snr_slices,
            resid_slices[:,lbl_i],
            marker=".",
            label=plt_lbl,
            alpha=0.7,
            linewidth=1.0,
            c=colours[lbl_i])

        ax.fill_between(
            x=snr_slices,
            y1=xx_med + xx_std/2,
            y2=xx_med - xx_std/2,
            edgecolor=None,
            facecolor=colours[lbl_i],
            alpha=0.1,
            zorder=100)

        ax.legend(loc="upper center", ncol=sm.L)

    ax_teff.set_ylabel(r"$\Delta T_{\rm eff}$ (K)")
    ax_logg.set_ylabel(r"$\Delta \log g$ (dex)")
    ax_chem.set_ylabel(r"$\Delta$[Fe/H] or $\Delta$[X/Fe] (dex)")
    ax.set_xlabel("SNR (RVS)")

    ax.set_xlim(snr.min(), snr_slices[-1]*1.01)

    ax_teff.set_ylim(-1, resid_slices[0,0]+std_slices[0,0]/2)
    ax_logg.set_ylim(-0.01, resid_slices[0,1]+std_slices[0,1]/2)
    ax_chem.set_ylim(-0.01, np.nanmax(resid_slices[0,2:]+std_slices[0,2:]/2))

    ax.xaxis.set_major_locator(plticker.MultipleLocator(base=100))
    ax.xaxis.set_minor_locator(plticker.MultipleLocator(base=25))

    ax_teff.yaxis.set_major_locator(plticker.MultipleLocator(base=40))
    ax_teff.yaxis.set_minor_locator(plticker.MultipleLocator(base=10))
    ax_logg.yaxis.set_major_locator(plticker.MultipleLocator(base=0.05))
    ax_logg.yaxis.set_minor_locator(plticker.MultipleLocator(base=0.01))
    ax_chem.yaxis.set_major_locator(plticker.MultipleLocator(base=0.05))
    ax_chem.yaxis.set_minor_locator(plticker.MultipleLocator(base=0.01))

    plt.tight_layout()

    # Save plot
    if not os.path.isdir(plot_folder):
        os.mkdir(plot_folder)

    plot_fn = os.path.join(
        plot_folder,
        "snr_vs_delta_label_{}_per_slice".format(n_per_snr_slice))

    plt.savefig("{}.pdf".format(plot_fn))
    plt.savefig("{}.png".format(plot_fn), dpi=300)


def plot_chi2_hists(
    sm,
    n_slices=4,
    n_bins=100,
    figsize=(20,3),
    plot_folder="plots/",):
    """Plots histograms of the chi^2 of each label, grouped into n_slices per
    label.

    Parameters
    ----------
    sm: Stannon object
        Trained Stannon object.

    n_slices: int, default: 4
        Number of groups to slice each label into for plotting chi^2.

    n_bins: int, default: 100
        Number of bins to use when plotting histograms, where bin edges are
        consistent for all labels.

    fig_size: float tuple, default: (12, 6)
        Size of the figure.

    plot_folder: str, default: "plots/"
        Relative or absolute filepath to save plots to.
    """
    n_per_slice = sm.S // n_slices

    plt.close("all")
    fig, axes = plt.subplots(ncols=sm.L, sharey=True, figsize=figsize)

    fig.subplots_adjust(left=0.02, bottom=0.1, right=0.99, top=0.9, wspace=0.1)

    chi2 = sm.cross_val_chi2
    bins = np.linspace(np.nanmin(chi2), np.nanmax(chi2), n_bins)

    for label_i, label in enumerate(sm.label_names):
        label_values = sm.training_labels[:,label_i]

        # Sort
        ii = np.argsort(label_values)

        for slice_i in range(n_slices):
            lv = label_values[ii][slice_i*n_per_slice:(slice_i+1)*n_per_slice]
            c2 = chi2[ii][slice_i*n_per_slice:(slice_i+1)*n_per_slice]

            if label == "teff":
                label_fmt = r"$T_{\rm eff}$"
                plt_label = r"${:0.0f} \leq T_{{\rm eff}} \leq{:0.0f}$".format(
                    lv.min(), lv.max())

            elif label == "logg":
                label_fmt = r"$\log g$"
                plt_label = r"${:0.2f} \leq$ {} $\leq {:0.2f}$".format(
                    lv.min(), label, lv.max())

            else:
                label_fmt = "[{}]".format(label.replace("_", "/"))
                plt_label = r"${:+0.2f} \leq$ {} $\leq {:+0.2f}$".format(
                    lv.min(), label, lv.max())

                

            axes[label_i].hist(c2, bins, alpha=0.4, label=plt_label)

        axes[label_i].legend(fontsize="small")
        axes[label_i].set_title(label_fmt)
        axes[label_i].loglog()

    # Save plot
    if not os.path.isdir(plot_folder):
        os.mkdir(plot_folder)

    plot_fn = os.path.join(
        plot_folder,
        "chi2_histograms_per_label")

    plt.savefig("{}.pdf".format(plot_fn))
    plt.savefig("{}.png".format(plot_fn), dpi=300)


def plot_cluster_chemical_recovery(
    sm,
    obs_join,
    label_pred,
    e_label_pred,
    chi2_all,
    n_cols=3,
    figsize=(16,8),
    gc_Fe_H_catalogue_fn="data/GC_parameters_VAC-v1_1.fits",
    plot_folder="plots/",):
    """Multi-panel chemistry diagnostic plot of predicted labels for globular
    cluster stars. The first row is 3x CMDs, with colour bars of [Fe/H], SNR,
    and chi^2 respectively. All other panels are then [Fe/H] or [X/Fe] as a 
    function of BP-RP, all colour-coded by chi^2. The [Fe/H] panel plots the
    expected [Fe/H] +/- sigma from the APOGEE VAC.

    Parameters
    ----------
    sm: Stannon object
        Trained Stannon object.

    obs_join: pandas DataFrame
        Dataframe of stellar properties.

    label_pred, e_label_pred: 2D numpy array
        Predicted label values and uncertainty arrays of shape 
        [n_star, n_label].

    chi2_all: 1D numpy array
        chi^2 associated with predicted labels, of shape [n_star].

    n_cols: int, default: 3
        Number of columns for the plot.

    figsize: float tuple, default: (16, 8)
        Size of the figure.

    gc_Fe_H_catalogue_fn: str, default: 'data/GC_parameters_VAC-v1_1.fits'
        Path to the APOGEE Schiavon+24 GC VAC fits file.

    plot_folder: str, default: "plots/"
        Folder to save plots to. By default just a subdirectory called plots.
    """
    # Close all previous plots, but we'll keep all the new cluster plots open.
    plt.close("all")

    # Grab the sample of GCs
    clusters = set(obs_join["vb21_cluster_name"].values)

    """
    # Import cluster [Fe/H] reference. We only care about 'Part II', so we skip
    # all lines above and below this. We've also removed any spaces in the GC
    # names to simplify the delim_whitespace based import.
    # https://physics.mcmaster.ca/~harris/mwgc.dat
    h10_gc_df = pd.read_csv(
        gc_Fe_H_catalogue_fn,
        skiprows=250,
        skipfooter=183,
        delim_whitespace=True,
        index_col="ID",
        engine="python",)
    """

    # Open the APOGEE VAC of GC properties (Schiavon+24), which we use for
    # their reported [Fe/H] on the APOGEE scale, which should be the same as
    # our Cannon model:
    # https://www.sdss4.org/dr17/data_access/value-added-catalogs/
    # ?vac_id=apogee-globular-cluster-members-catalog
    with fits.open(gc_Fe_H_catalogue_fn) as fits_file:
        gc_tab = Table(fits_file[1].data)
        gc_df = gc_tab.to_pandas()
        gc_df.set_index("GC_name", inplace=True)

    for cluster in clusters:
        # Create a mask of the stars in this GC
        cm = obs_join["vb21_cluster_name"].values == cluster

        # To grab the GC [Fe/H] from Schiavon+24, we need to format the names
        # such that they're the same. We need to remove underscores, and if
        # necessary add a leading '0' to the NGC numbers.
        gc_name_fmt = cluster.split("_")[0] + cluster.split("_")[1]

        # Add leading zero if necessary
        if "NGC" in gc_name_fmt and len(gc_name_fmt) < 7:
            gc_name_fmt = gc_name_fmt.replace("NGC", "NGC0")

        if gc_name_fmt in gc_df.index.values:
            gc_Fe_H = gc_df.loc[gc_name_fmt]["Fe_H_med"]
            gc_e_Fe_H = gc_df.loc[gc_name_fmt]["Fe_H_sig"]
        else:
            gc_Fe_H = np.nan
            gc_e_Fe_H = np.nan

        # Grab arrays for x/y/colour bars
        bp_rp = obs_join["bp_rp"].values[cm]
        M_G = obs_join["M_G"].values[cm]
        Fe_H = label_pred[cm,2]
        snr = obs_join["rvs_snr"].values[cm]
        chi2 = chi2_all[cm]

        n_panels = sm.L - 2 + 3

        fig, axes = plt.subplots(
            nrows=int(np.ceil(n_panels/n_cols)),
            ncols=n_cols,
            figsize=figsize,
            sharex=True,)

        fig.subplots_adjust(
            left=0.075,
            bottom=0.075,
            right=0.98,
            top=0.95,
            hspace=0.15,
            wspace=0.15)

        axes = axes.flatten()

        # ---------------------------------------------------------------------
        # Plot CMD
        # ---------------------------------------------------------------------
        cbvs = [Fe_H, snr, chi2]
        cb_lbls = ["[Fe/H]", "SNR", r"$\chi^2$"]
        cmaps = ["viridis", "plasma", "cividis"]
        for cmd_i, (cbv, cb_lbl, cmap) in enumerate(zip(cbvs, cb_lbls, cmaps)):
            scatter = axes[cmd_i].scatter(
                bp_rp, 
                M_G,
                c=cbv,
                alpha=0.9,
                cmap=cmap,)
            
            cb = fig.colorbar(scatter, ax=axes[cmd_i])
            cb.ax.set_title(cb_lbl)
            
            # Flip magnitude axis
            ymin, ymax = axes[cmd_i].get_ylim()
            axes[cmd_i].set_ylim((ymax, ymin))

            axes[cmd_i].set_ylabel(r"$M_G$", fontsize="large")

        # ---------------------------------------------------------------------
        # Plot chemistry
        # ---------------------------------------------------------------------
        # Plot one panel for each chemical dimension in our Cannon model
        for species_i in range(sm.L-2):
            panel_i = 3 + species_i
            lbl_i = 2+species_i
            species = "[{}]".format(sm.label_names[lbl_i].replace("_", "/"))
            chem = label_pred[cm,lbl_i]
            e_chem = e_label_pred[cm,lbl_i]

            axes[panel_i].errorbar(
                x=bp_rp,
                y=chem,
                yerr=e_chem,
                label=species,
                zorder=0,
                linestyle="",
                ecolor="k",
                elinewidth=0.2,
                capsize=1.5,)

            scatter = axes[panel_i].scatter(
                bp_rp, 
                chem,
                c=chi2,
                alpha=0.9,
                zorder=1,
                cmap="cividis",)

            # Add text for the median +/- std of our Cannon labels.
            label = r"{}$={:0.2f}\pm{:0.2f}$".format(
                species, np.nanmedian(chem), np.nanstd(chem))

            axes[panel_i].text(
                x=0.5,
                y=0.10,
                s=label,
                horizontalalignment="center",
                verticalalignment="center",
                transform=axes[panel_i].transAxes,)

            axes[panel_i].set_ylabel(species)
            cb = fig.colorbar(scatter, ax=axes[panel_i])
            cb.ax.set_title(r"$\chi^2$")

        # Now for the [Fe/H] panel specifically, plot the expected cluster 
        # [Fe/H] from Schiavon+24 as a horizontal line with shaded region
        # denoting the uncertainties.
        axes[3].hlines(
            y=gc_Fe_H,
            xmin=np.nanmin(bp_rp),
            xmax=np.nanmax(bp_rp),
            linestyles="--",
            colors="k",
            linewidth=0.5,)

        axes[3].fill_between(
            x=[np.nanmin(bp_rp), np.nanmax(bp_rp)],
            y1=gc_Fe_H+gc_e_Fe_H,
            y2=gc_Fe_H-gc_e_Fe_H,
            color="grey",
            zorder=-1,
            alpha=0.5,)

        Fe_H_label = \
            r"[Fe/H]$_{{\rm Schiavon+24}}={:0.2f}\pm{:0.2f}$".format(
                gc_Fe_H, gc_e_Fe_H)

        axes[3].text(
            x=0.05,
            y=0.95,
            s=Fe_H_label,
            fontsize="small",
            horizontalalignment="left",
            verticalalignment="center",
            transform=axes[3].transAxes,)

        # Add the (formatted) cluster name to the top of the plot
        cs = cluster.split("_")
        if len(cs) == 2:
            cluster_fmt = cs[0] + cs[1]
        elif len(cs) == 3:
            cluster_fmt = cs[0] + cs[1] + " ({})".format(cs[2])
        elif len(cs) == 4:
            cluster_fmt = cs[0] + cs[1] + " ({}{})".format(cs[2], cs[3])
        else:
            raise Exception("Unexpected cluster name format!")

        fig.suptitle(cluster_fmt)

        # Add BP-RP labels only to the bottom three panels
        for panel_i in [-3,-2,-1]:
            axes[panel_i].set_xlabel(r"$BP-RP$", fontsize="large")

        # Save plot
        if not os.path.isdir(plot_folder):
            os.mkdir(plot_folder)
    
        plot_fn = os.path.join(
            plot_folder,
            "cluster_chemical_recovery_{}".format(gc_name_fmt))
    
        plt.savefig("{}.pdf".format(plot_fn))
        plt.savefig("{}.png".format(plot_fn), dpi=300)