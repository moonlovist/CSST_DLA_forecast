#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot DLA correlation-function multipoles with jackknife error bars.

The plotting convention follows the DESI BAO configuration-space presentation:
show s^2 xi_ell(s) for ell = 0, 2, with error bars from the diagonal of the
covariance matrix. Here the covariance is the jackknife covariance produced by
compute_DLA_cf_jackknife.py.
"""

import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_CF = (
    "/global/cfs/cdirs/desi/users/tingtan/CSST_forecast/CSST_DLA_forecast/"
    "correlations/dla_auto_multipoles.npz"
)
DEFAULT_JK = (
    "/global/cfs/cdirs/desi/users/tingtan/CSST_forecast/CSST_DLA_forecast/"
    "correlations/dla_auto_jackknife_cov.npz"
)
DEFAULT_OUT = (
    "/global/cfs/cdirs/desi/users/tingtan/CSST_forecast/CSST_DLA_forecast/"
    "figures/dla_auto_cf_with_jackknife.png"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot DLA CF with jackknife error bars.")
    parser.add_argument("--cf", default=DEFAULT_CF, help="Input CF multipoles npz.")
    parser.add_argument("--jackknife", default=DEFAULT_JK, help="Input jackknife covariance npz.")
    parser.add_argument("--output", default=DEFAULT_OUT, help="Output figure path.")
    parser.add_argument("--xlim", nargs=2, type=float, default=(20.0, 200.0))
    parser.add_argument(
        "--plot-jk-mean",
        action="store_true",
        help="Plot jackknife mean instead of the full-sample CF values.",
    )
    return parser.parse_args()


def load_main_cf(path):
    res = np.load(path)
    s = np.asarray(res["s"], dtype=float)
    xi0 = np.asarray(res["xi0"], dtype=float)
    xi2 = np.asarray(res["xi2"], dtype=float)

    if s.ndim == 2:
        s = s[:, 0]
    if xi0.ndim != 1 or xi2.ndim != 1:
        raise ValueError("Expected 1D xi0 and xi2 arrays in the CF npz file")

    return s, xi0, xi2


def load_jackknife_errors(path, n_s):
    jk = np.load(path)

    if "covariance" in jk:
        cov = np.asarray(jk["covariance"], dtype=float)
        if cov.shape != (2 * n_s, 2 * n_s):
            raise ValueError(f"Unexpected covariance shape {cov.shape}; expected {(2 * n_s, 2 * n_s)}")
        err = np.sqrt(np.diag(cov))
        err0 = err[:n_s]
        err2 = err[n_s:]
    elif "error_xi0" in jk and "error_xi2" in jk:
        err0 = np.asarray(jk["error_xi0"], dtype=float)
        err2 = np.asarray(jk["error_xi2"], dtype=float)
    else:
        raise KeyError("Jackknife npz must contain covariance or error_xi0/error_xi2")

    xi0_mean = np.asarray(jk["xi0_mean"], dtype=float) if "xi0_mean" in jk else None
    xi2_mean = np.asarray(jk["xi2_mean"], dtype=float) if "xi2_mean" in jk else None

    return err0, err2, xi0_mean, xi2_mean


def main():
    args = parse_args()

    s, xi0, xi2 = load_main_cf(args.cf)
    err0, err2, xi0_jk_mean, xi2_jk_mean = load_jackknife_errors(args.jackknife, len(s))

    if args.plot_jk_mean:
        if xi0_jk_mean is None or xi2_jk_mean is None:
            raise KeyError("--plot-jk-mean requested, but xi0_mean/xi2_mean are absent")
        y0 = xi0_jk_mean
        y2 = xi2_jk_mean
        label_suffix = "JK mean"
    else:
        y0 = xi0
        y2 = xi2
        label_suffix = "full sample"

    s2 = s**2
    y0_plot = s2 * y0
    y2_plot = s2 * y2
    e0_plot = s2 * err0
    e2_plot = s2 * err2

    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    ax.errorbar(
        s,
        y0_plot,
        yerr=e0_plot,
        fmt="o",
        ms=3.8,
        lw=1.2,
        capsize=2.0,
        color="tab:blue",
        label=rf"$s^2\xi_0(s)$ ({label_suffix})",
    )
    ax.errorbar(
        s,
        y2_plot,
        yerr=e2_plot,
        fmt="s",
        ms=3.4,
        lw=1.2,
        capsize=2.0,
        color="tab:orange",
        label=rf"$s^2\xi_2(s)$ ({label_suffix})",
    )

    # DESI-style plots usually emphasize the points/error bars; thin lines help
    # guide the eye without replacing the binned measurement.
    ax.plot(s, y0_plot, color="tab:blue", lw=1.0, alpha=0.7)
    ax.plot(s, y2_plot, color="tab:orange", lw=1.0, alpha=0.7)
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)

    ax.set_xlabel(r"$s\ [h^{-1}\,\mathrm{Mpc}]$")
    ax.set_ylabel(r"$s^2\,\xi_\ell(s)\ [(h^{-1}\,\mathrm{Mpc})^2]$")
    ax.set_xlim(args.xlim)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=200)
    print(f"Figure saved to {args.output}")


if __name__ == "__main__":
    main()
