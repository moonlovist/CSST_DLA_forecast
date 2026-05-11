#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick diagnostics for DLA correlation-function outputs and catalog selection.

This script is intentionally lightweight: it first inspects the saved npz
multipoles, then optionally compares data/random RA, DEC, and redshift
distributions. A monotonic s^2 xi curve is often caused by a broadband offset
in xi from mismatched randoms.
"""

import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description="Diagnose DLA CF and random catalog selection.")
    parser.add_argument("--npz", required=True, help="Input dla_auto_multipoles.npz.")
    parser.add_argument("--outdir", required=True, help="Directory for diagnostic figures.")
    parser.add_argument("--data-file", default=None, help="Optional DLA data FITS catalog.")
    parser.add_argument("--random-file", default=None, help="Optional DLA random FITS catalog.")
    parser.add_argument("--data-zcol", default="Z_DLA_RSD")
    parser.add_argument("--random-zcol", default="Z_DLA_RSD")
    parser.add_argument("--max-read", type=int, default=None, help="Optional max rows per catalog.")
    return parser.parse_args()


def load_npz(path):
    res = np.load(path)
    s = np.asarray(res["s"])
    xi0 = np.asarray(res["xi0"])
    xi2 = np.asarray(res["xi2"])
    if s.ndim == 2:
        s = s[:, 0]
    return s, xi0, xi2


def print_xi_summary(s, xi0, xi2):
    print("CF summary")
    print(f"  s range      : {s.min():.3f} -- {s.max():.3f}")
    print(f"  xi0 range    : {np.nanmin(xi0):.6e} -- {np.nanmax(xi0):.6e}")
    print(f"  xi2 range    : {np.nanmin(xi2):.6e} -- {np.nanmax(xi2):.6e}")
    for lo, hi in ((20, 60), (60, 100), (100, 140), (140, 200)):
        mask = (s >= lo) & (s < hi)
        if np.any(mask):
            print(f"  median xi0 {lo:3d}-{hi:3d}: {np.nanmedian(xi0[mask]): .6e}")

    large = (s >= 140) & (s <= 200)
    if np.any(large):
        offset = np.nanmedian(xi0[large])
        print(f"  large-scale xi0 offset estimate: {offset:.6e}")
        print(f"  offset * 200^2                : {offset * 200.0**2:.6e}")


def plot_cf(s, xi0, xi2, outdir):
    os.makedirs(outdir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].plot(s, xi0, marker="o", ms=3, lw=1.5, label=r"$\xi_0$")
    axes[0].plot(s, xi2, marker="o", ms=3, lw=1.5, label=r"$\xi_2$")
    axes[0].axhline(0.0, color="k", lw=0.8, alpha=0.5)
    axes[0].set_xlabel(r"$s\ [h^{-1}{\rm Mpc}]$")
    axes[0].set_ylabel(r"$\xi_\ell(s)$")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(s, s**2 * xi0, marker="o", ms=3, lw=1.5, label=r"$s^2\xi_0$")
    axes[1].plot(s, s**2 * xi2, marker="o", ms=3, lw=1.5, label=r"$s^2\xi_2$")
    axes[1].axhline(0.0, color="k", lw=0.8, alpha=0.5)
    axes[1].set_xlabel(r"$s\ [h^{-1}{\rm Mpc}]$")
    axes[1].set_ylabel(r"$s^2\xi_\ell(s)$")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    outfile = os.path.join(outdir, "dla_cf_diagnostic_xi_and_s2xi.png")
    fig.savefig(outfile, dpi=200)
    print(f"Saved {outfile}")


def read_catalog(path, zcol, max_read, label):
    from astropy.table import Table

    tbl = Table.read(path, hdu=1)
    n_total = len(tbl)
    print(f"\n{label} file: {path}")
    print(f"  rows before sampling: {n_total:,d}")
    print(f"  columns: {tbl.colnames}")

    missing = [col for col in ("RA", "DEC", zcol) if col not in tbl.colnames]
    if missing:
        raise KeyError(f"{label} catalog is missing required columns: {missing}")

    if max_read is not None and len(tbl) > max_read:
        rng = np.random.default_rng(12345)
        tbl = tbl[rng.choice(len(tbl), size=max_read, replace=False)]
        print(f"  rows after random subsampling: {len(tbl):,d}")

    ra = np.asarray(tbl["RA"], dtype=float)
    dec = np.asarray(tbl["DEC"], dtype=float)
    z = np.asarray(tbl[zcol], dtype=float)

    finite = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(z)
    print(f"  finite RA/DEC/{zcol} rows: {finite.sum():,d}")
    if finite.sum() == 0:
        raise ValueError(f"{label} catalog has no finite RA/DEC/{zcol} rows")

    ra = ra[finite]
    dec = dec[finite]
    z = z[finite]
    return ra, dec, z


def common_edges(a, b, nbins):
    lo = np.nanmin([np.nanmin(a), np.nanmin(b)])
    hi = np.nanmax([np.nanmax(a), np.nanmax(b)])
    if not np.isfinite(lo) or not np.isfinite(hi):
        raise ValueError("Cannot build histogram edges from non-finite values")
    if lo == hi:
        lo -= 0.5
        hi += 0.5
    return np.linspace(lo, hi, nbins + 1)


def compare_catalogs(args, outdir):
    if args.data_file is None or args.random_file is None:
        return

    ra_d, dec_d, z_d = read_catalog(args.data_file, args.data_zcol, args.max_read, "data")
    ra_r, dec_r, z_r = read_catalog(args.random_file, args.random_zcol, args.max_read, "random")
    print("\nCatalog summary")
    print(f"  data   N={len(z_d):,d}, z=[{z_d.min():.5f}, {z_d.max():.5f}]")
    print(f"  random N={len(z_r):,d}, z=[{z_r.min():.5f}, {z_r.max():.5f}]")
    if len(z_d) == len(z_r):
        same_ra = np.mean(ra_d == ra_r)
        same_dec = np.mean(dec_d == dec_r)
        same_z = np.mean(z_d == z_r)
        print("  exact row-wise equality fraction:")
        print(f"    RA  : {same_ra:.6f}")
        print(f"    DEC : {same_dec:.6f}")
        print(f"    z   : {same_z:.6f}")

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.6), height_ratios=(3.0, 1.2))
    z_edges = common_edges(z_d, z_r, 80)
    ra_edges = common_edges(ra_d, ra_r, 80)
    dec_edges = common_edges(dec_d, dec_r, 80)

    hist_specs = (
        (z_d, z_r, z_edges, "z"),
        (ra_d, ra_r, ra_edges, "RA [deg]"),
        (dec_d, dec_r, dec_edges, "DEC [deg]"),
    )
    for i, (data_values, random_values, edges, xlabel) in enumerate(hist_specs):
        ax = axes[0, i]
        h_r, _ = np.histogram(random_values, bins=edges, density=True)
        h_d, _ = np.histogram(data_values, bins=edges, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])

        ax.step(centers, h_r, where="mid", lw=1.4, color="tab:orange", label="random")
        ax.step(centers, h_d, where="mid", lw=1.6, color="tab:blue", label="data", alpha=0.75)
        ax.set_xlabel(xlabel)
        if i == 0:
            ax.set_ylabel("normalized counts")
        ax.grid(alpha=0.3)
        ax.legend()

        ratio_ax = axes[1, i]
        ratio = np.full_like(h_d, np.nan, dtype=float)
        valid = h_d > 0
        ratio[valid] = h_r[valid] / h_d[valid]
        ratio_ax.axhline(1.0, color="k", lw=0.8, alpha=0.5)
        ratio_ax.step(centers, ratio, where="mid", lw=1.3, color="tab:green")
        ratio_ax.set_xlabel(xlabel)
        if i == 0:
            ratio_ax.set_ylabel("random/data")
        ratio_ax.set_ylim(0.0, 2.5)
        ratio_ax.grid(alpha=0.3)

    for ax in axes.ravel():
        ax.grid(alpha=0.3)

    fig.tight_layout()
    outfile = os.path.join(outdir, "dla_data_random_selection_compare.png")
    fig.savefig(outfile, dpi=200)
    print(f"Saved {outfile}")

    rng = np.random.default_rng(12345)
    n_scatter = min(200000, len(ra_d), len(ra_r))
    idx_d = rng.choice(len(ra_d), size=n_scatter, replace=False)
    idx_r = rng.choice(len(ra_r), size=n_scatter, replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), sharex=True, sharey=True)
    axes[0].scatter(ra_d[idx_d], dec_d[idx_d], s=0.15, alpha=0.25, rasterized=True)
    axes[0].set_title("data")
    axes[1].scatter(ra_r[idx_r], dec_r[idx_r], s=0.15, alpha=0.25, rasterized=True, color="tab:orange")
    axes[1].set_title("random")
    for ax in axes:
        ax.set_xlabel("RA [deg]")
        ax.set_ylabel("DEC [deg]")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    outfile = os.path.join(outdir, "dla_data_random_sky_scatter.png")
    fig.savefig(outfile, dpi=200)
    print(f"Saved {outfile}")


def main():
    args = parse_args()
    s, xi0, xi2 = load_npz(args.npz)
    print_xi_summary(s, xi0, xi2)
    plot_cf(s, xi0, xi2, args.outdir)
    compare_catalogs(args, args.outdir)


if __name__ == "__main__":
    main()
