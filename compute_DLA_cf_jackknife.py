#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Estimate jackknife covariance for DLA correlation-function multipoles.

This is intended as a practical diagnostic/error-bar estimate for a single
catalog. For final BAO parameter errors, prefer many independent mocks or a
survey-geometry-aware semi-analytic covariance such as RascalC.
"""

import argparse
import os
import time

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table
from pycorr import TwoPointCorrelationFunction


H = 0.6736
OM0 = 0.315
COSMO = FlatLambdaCDM(H0=100 * H, Om0=OM0)

#S_EDGES = np.arange(20.0, 200.0 + 1e-9, 8.0)
#MU_EDGES = np.linspace(0.0, 1.0, 61)

S_EDGES = np.arange(20., 200. + 1e-9, 4.0)
MU_EDGES = np.linspace(0., 1., 121)
def parse_args():
    parser = argparse.ArgumentParser(description="DLA auto-correlation jackknife covariance.")
    parser.add_argument("--data-file", required=True)
    parser.add_argument("--random-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-zcol", default="Z_DLA_RSD")
    parser.add_argument("--random-zcol", default="Z_DLA_RSD")
    parser.add_argument("--n-jackknife", type=int, default=64)
    parser.add_argument("--region-column", default=None, help="Optional existing catalog column for regions.")
    parser.add_argument("--los", choices=("midpoint", "endpoint", "firstpoint", "x", "y", "z"), default="midpoint")
    parser.add_argument("--nthreads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "64")))
    return parser.parse_args()


def z_to_chi_hinv(z):
    return COSMO.comoving_distance(z).value * H


def radec_chi_to_xyz(ra_deg, dec_deg, z):
    chi = z_to_chi_hinv(z)
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    cdec = np.cos(dec)
    return (
        (chi * cdec * np.cos(ra)).astype("f4"),
        (chi * cdec * np.sin(ra)).astype("f4"),
        (chi * np.sin(dec)).astype("f4"),
    )


def load_catalog(path, zcol):
    tbl = Table.read(path, hdu=1)
    missing = [col for col in ("RA", "DEC", zcol) if col not in tbl.colnames]
    if missing:
        raise KeyError(f"{path} missing columns {missing}")

    ra = np.asarray(tbl["RA"], dtype="f8")
    dec = np.asarray(tbl["DEC"], dtype="f8")
    z = np.asarray(tbl[zcol], dtype="f8")
    mask = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(z)
    if mask.sum() != len(tbl):
        tbl = tbl[mask]
        ra = ra[mask]
        dec = dec[mask]
        z = z[mask]

    xyz = radec_chi_to_xyz(ra, dec, z)
    return tbl, ra, dec, z, xyz


def assign_regions_from_column(data_tbl, random_tbl, column, n_regions):
    if column not in data_tbl.colnames or column not in random_tbl.colnames:
        raise KeyError(f"Region column {column!r} must exist in both catalogs")

    all_values = np.unique(np.concatenate((np.asarray(data_tbl[column]), np.asarray(random_tbl[column]))))
    if len(all_values) < n_regions:
        raise ValueError(f"Only {len(all_values)} unique {column} values; cannot make {n_regions} regions")

    value_to_region = {value: i % n_regions for i, value in enumerate(np.sort(all_values))}
    map_region = np.vectorize(value_to_region.__getitem__)
    return map_region(np.asarray(data_tbl[column])), map_region(np.asarray(random_tbl[column]))


def assign_regions_from_radec(ra_data, dec_data, ra_rand, dec_rand, n_regions):
    """Build contiguous-ish RA/DEC regions with roughly equal object counts."""
    ra_all = np.concatenate((ra_data, ra_rand))
    dec_all = np.concatenate((dec_data, dec_rand))

    n_dec = max(1, int(round(np.sqrt(n_regions / 2.0))))
    n_ra = int(np.ceil(n_regions / n_dec))
    n_total = n_dec * n_ra

    dec_edges = np.quantile(dec_all, np.linspace(0.0, 1.0, n_dec + 1))
    dec_edges[0] -= 1e-8
    dec_edges[-1] += 1e-8

    def assign_one(ra, dec):
        dec_bin = np.searchsorted(dec_edges, dec, side="right") - 1
        dec_bin = np.clip(dec_bin, 0, n_dec - 1)
        regions = np.empty(len(ra), dtype=np.int64)
        for ibin in range(n_dec):
            mask = dec_bin == ibin
            ra_ref = ra_all[(dec_all >= dec_edges[ibin]) & (dec_all < dec_edges[ibin + 1])]
            if len(ra_ref) == 0:
                ra_edges = np.linspace(0.0, 360.0, n_ra + 1)
            else:
                ra_edges = np.quantile(ra_ref, np.linspace(0.0, 1.0, n_ra + 1))
            ra_edges[0] -= 1e-8
            ra_edges[-1] += 1e-8
            ra_bin = np.searchsorted(ra_edges, ra[mask], side="right") - 1
            ra_bin = np.clip(ra_bin, 0, n_ra - 1)
            regions[mask] = ibin * n_ra + ra_bin
        return np.minimum(regions, n_regions - 1)

    data_regions = assign_one(ra_data, dec_data)
    random_regions = assign_one(ra_rand, dec_rand)

    # If n_dec * n_ra exceeds n_regions, fold the tail into the last requested region.
    if n_total != n_regions:
        data_regions = np.minimum(data_regions, n_regions - 1)
        random_regions = np.minimum(random_regions, n_regions - 1)
    return data_regions, random_regions


def compute_poles(data_xyz, random_xyz, nthreads, los):
    result = TwoPointCorrelationFunction(
        mode="smu",
        edges=(S_EDGES, MU_EDGES),
        data_positions1=data_xyz,
        randoms_positions1=random_xyz,
        estimator="landyszalay",
        engine="corrfunc",
        nthreads=nthreads,
        position_type="xyz",
        bin_type="lin",
        compute_sepsavg=True,
        los=los,
    )
    s, poles = result.get_corr(return_sep=True, mode="poles", ells=(0, 2))
    return np.asarray(s), np.asarray(poles[0]), np.asarray(poles[1])


def subset_xyz(xyz, mask):
    return tuple(coord[mask] for coord in xyz)


def main():
    args = parse_args()
    if args.n_jackknife < 3:
        raise ValueError("--n-jackknife must be >= 3")

    t0 = time.time()
    print("Loading catalogs")
    data_tbl, ra_d, dec_d, _, data_xyz = load_catalog(args.data_file, args.data_zcol)
    rand_tbl, ra_r, dec_r, _, rand_xyz = load_catalog(args.random_file, args.random_zcol)
    print(f"  data   N={len(ra_d):,d}")
    print(f"  random N={len(ra_r):,d}")

    if args.region_column:
        data_region, random_region = assign_regions_from_column(
            data_tbl, rand_tbl, args.region_column, args.n_jackknife
        )
    else:
        data_region, random_region = assign_regions_from_radec(
            ra_d, dec_d, ra_r, dec_r, args.n_jackknife
        )

    regions = np.arange(args.n_jackknife)
    print("Region counts:")
    for region in regions:
        print(
            f"  {region:03d}: data={(data_region == region).sum():8d}, "
            f"random={(random_region == region).sum():8d}"
        )

    xi0_jk = []
    xi2_jk = []
    s_ref = None
    for i, region in enumerate(regions):
        keep_data = data_region != region
        keep_random = random_region != region
        if keep_data.sum() == 0 or keep_random.sum() == 0:
            raise ValueError(f"Jackknife region {region} leaves an empty data/random catalog")

        print(f"[{i + 1}/{len(regions)}] delete region {region}", flush=True)
        s, xi0, xi2 = compute_poles(
            subset_xyz(data_xyz, keep_data),
            subset_xyz(rand_xyz, keep_random),
            args.nthreads,
            args.los,
        )
        if s_ref is None:
            s_ref = s
        xi0_jk.append(xi0)
        xi2_jk.append(xi2)

    xi0_jk = np.asarray(xi0_jk)
    xi2_jk = np.asarray(xi2_jk)
    data_vector_jk = np.concatenate((xi0_jk, xi2_jk), axis=1)
    mean_vector = data_vector_jk.mean(axis=0)
    delta = data_vector_jk - mean_vector
    n_jk = len(regions)
    covariance = (n_jk - 1.0) / n_jk * delta.T.dot(delta)
    error = np.sqrt(np.diag(covariance))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(
        args.output,
        s=s_ref,
        xi0_jackknife=xi0_jk,
        xi2_jackknife=xi2_jk,
        xi0_mean=mean_vector[: len(s_ref)],
        xi2_mean=mean_vector[len(s_ref) :],
        covariance=covariance,
        error_xi0=error[: len(s_ref)],
        error_xi2=error[len(s_ref) :],
        n_jackknife=n_jk,
        s_edges=S_EDGES,
        mu_edges=MU_EDGES,
    )
    print(f"Saved {args.output}")
    print(f"Done in {(time.time() - t0) / 60.0:.2f} min")


if __name__ == "__main__":
    main()
