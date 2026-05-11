#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DLA 自相关多极矩计算 (MPI + OpenMP 并行版本 + 测试子样本模式)
/global/cfs/cdirs/desi/users/tingtan/CSST_forecast/DLA_forecast/
示例运行方式：
  # 正式跑
  export OMP_NUM_THREADS=32
  srun -n 4 -c 32 python -u /global/cfs/cdirs/desi/users/tingtan/CSST_forecast/DLA_forecast/compute_DLA_cf_fixed.py

  # 测试模式：只用 1% 数据
  srun -n 4 -c 32 python -u /global/cfs/cdirs/desi/users/tingtan/CSST_forecast/DLA_forecast/compute_DLA_cf_fixed.py --test-fraction 0.01

  # 或者用最多 50000 个 DLA
  srun -n 4 -c 32 python -u /global/cfs/cdirs/desi/users/tingtan/CSST_forecast/DLA_forecast/compute_DLA_cf_fixed.py --test-max-dla 50000
"""

import os
import time
import json
import argparse
import numpy as np
from astropy.table import Table
from astropy.cosmology import FlatLambdaCDM
from pycorr import TwoPointCorrelationFunction

# ========== MPI Setup ==========
try:
    from mpi4py import MPI
    COMM = MPI.COMM_WORLD
    RANK = COMM.Get_rank()
    SIZE = COMM.Get_size()
    HAS_MPI = True
except ImportError:
    COMM = None
    RANK = 0
    SIZE = 1
    HAS_MPI = False

# ========== Configuration ==========
DIR_ROOT = "/global/cfs/cdirs/desi/users/tingtan/CSST_forecast/Colore_CSST/lyacolore_output_noisy_1-2_8A_DLA_pyigm"
DIR_ROOT_random = "/global/cfs/cdirs/desi/users/tingtan/CSST_forecast/Colore_CSST/lyacolore_output_noisy_1-2_8A_DLA_random"
DIR_ROOT_OUT = "/global/cfs/cdirs/desi/users/tingtan/CSST_forecast/CSST_DLA_forecast/correlations"

F_DLA = f"{DIR_ROOT}/master_DLA.fits"
F_DLA_RAND = f"{DIR_ROOT_random}/random_multi_factor20.fits"
F_OUT_NPZ = f"{DIR_ROOT_OUT}/dla_auto_multipoles_norsd.npz"
F_OUT_META = f"{DIR_ROOT_OUT}/dla_auto_meta_norsd.json"

# Cosmology (DESI fiducial)
h = 0.6736
Om0 = 0.315
cosmo = FlatLambdaCDM(H0=100 * h, Om0=Om0)

# Binning
s_edges = np.arange(20., 200. + 1e-9, 4.0)  # h^-1 Mpc
mu_edges = np.linspace(0., 1., 121)          # μ ∈ [0,1]

# Threading
nthreads = int(os.environ.get("OMP_NUM_THREADS", "64"))


# ========== Utility Functions ==========

def log(msg):
    """仅 rank 0 输出日志"""
    if RANK == 0:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] {msg}", flush=True)


def get_column_safe(tbl, candidates):
    """
    安全地获取列，按候选列表顺序查找
    """
    for col_name in candidates:
        if col_name in tbl.colnames:
            return np.asarray(tbl[col_name], dtype=np.float64), col_name
    raise KeyError(f"None of {candidates} found in table columns")


def z_to_chi_hinv(z):
    """
    Redshift to comoving distance in h^-1 Mpc
    chi[h^-1 Mpc] = chi[Mpc] * h
    """
    chi_mpc = cosmo.comoving_distance(z).value  # Mpc
    return chi_mpc * h                          # Mpc/h


def radec_chi_to_cartesian(ra_rad, dec_rad, chi_hinv):
    """
    将球坐标 (RA, DEC, chi) 转换为笛卡尔坐标
    所有输入角度单位为 radians
    """
    cdec, sdec = np.cos(dec_rad), np.sin(dec_rad)
    cra, sra = np.cos(ra_rad), np.sin(ra_rad)

    x = chi_hinv * cdec * cra
    y = chi_hinv * cdec * sra
    z = chi_hinv * sdec

    return x, y, z


def extract_weights(tbl, colname="WEIGHT"):
    """
    提取权重列，如果不存在或全为 1 则返回 None
    """
    if colname not in tbl.colnames:
        return None

    w = np.asarray(tbl[colname], dtype=np.float32)

    # 如果权重全为 1，则不使用权重
    if np.allclose(w, 1.0):
        return None

    return w


def load_and_convert_catalog(fits_file, zcol_candidates, label="catalog"):
    """
    读取 FITS catalog 并转换为笛卡尔坐标
    返回：x, y, z (笛卡尔坐标), weights
    只在 rank 0 调用；其它 rank 不调用这个函数
    """
    log(f"Reading {label}: {fits_file}")
    tbl = Table.read(fits_file, hdu=1)
    log(f"  Loaded {len(tbl):,d} objects")

    # 提取坐标和 redshift
    ra_deg = np.asarray(tbl["RA"], dtype=np.float64)
    dec_deg = np.asarray(tbl["DEC"], dtype=np.float64)
    z_red, zcol_name = get_column_safe(tbl, zcol_candidates)

    log(f"  Using redshift column: {zcol_name}")
    log(f"  Redshift range: [{z_red.min():.4f}, {z_red.max():.4f}]")

    # 转换到共动距离 (h^-1 Mpc)
    chi = z_to_chi_hinv(z_red)
    log(f"  Chi range: [{chi.min():.1f}, {chi.max():.1f}] h^-1 Mpc")

    # 转换到笛卡尔坐标
    ra_rad = np.deg2rad(ra_deg)
    dec_rad = np.deg2rad(dec_deg)
    x, y, z = radec_chi_to_cartesian(ra_rad, dec_rad, chi)

    # 转成 float32（如果担心精度，可改成 float64）
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    z = z.astype(np.float32)

    # 提取权重
    weights = extract_weights(tbl, "WEIGHT")
    if weights is not None:
        log(f"  Using weights: range=[{weights.min():.3f}, {weights.max():.3f}]")
    else:
        log("  No weights applied")

    # 清理 NaN/inf
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if weights is not None:
        mask &= np.isfinite(weights)
        weights = weights[mask]

    n_bad = (~mask).sum()
    if n_bad > 0:
        log(f"  Warning: removed {n_bad} objects with invalid coordinates")

    x, y, z = x[mask], y[mask], z[mask]
    log(f"  Final sample: {len(x):,d} objects")

    return x, y, z, weights


def downsample_catalog(x, y, z, w, frac=None, max_n=None, seed=12345, label="catalog"):
    """
    对 catalog 做子样本抽样（用于测试模式）：
    - 如果给了 max_n，则先用 max_n 计算 frac = min(1, max_n / N)
    - 再用 frac 抽样
    - 对 data 和 random 都用同一个 frac，保持相对密度
    """
    N = len(x)
    if N == 0:
        return x, y, z, w, 1.0

    if frac is None and max_n is None:
        return x, y, z, w, 1.0

    if max_n is not None:
        frac_from_max = min(1.0, max_n / float(N))
        frac = frac_from_max if frac is None else min(frac, frac_from_max)

    if frac is None or frac >= 1.0:
        return x, y, z, w, 1.0

    n_keep = max(1, int(round(N * frac)))
    rng = np.random.default_rng(seed)

    idx = rng.choice(N, size=n_keep, replace=False)
    x_sub = x[idx]
    y_sub = y[idx]
    z_sub = z[idx]
    w_sub = w[idx] if w is not None else None

    log(f"[Test mode] Downsample {label}: {N:,d} -> {n_keep:,d}  (frac={frac:.4f})")

    return x_sub, y_sub, z_sub, w_sub, frac


def compute_correlation_function(xd, yd, zd, xR, yR, zR, w_d, w_r, los):
    """
    计算两点相关函数，使用 pycorr + Corrfunc
    - MPI: 使用 mpicomm=COMM, mpiroot=0
    - 只在 mpiroot=0 上提供完整 positions，其它 rank 传 None
    """
    mpicomm = COMM if HAS_MPI and SIZE > 1 else None
    mpiroot = 0 if mpicomm is not None else None

    if mpicomm is not None:
        if RANK == mpiroot:
            data_positions1 = (xd, yd, zd)
            data_weights1 = w_d
            randoms_positions1 = (xR, yR, zR)
            randoms_weights1 = w_r
            nd = len(xd)
            nr = len(xR)
        else:
            data_positions1 = None
            data_weights1 = None
            randoms_positions1 = None
            randoms_weights1 = None
            nd = nr = 0
    else:
        data_positions1 = (xd, yd, zd)
        data_weights1 = w_d
        randoms_positions1 = (xR, yR, zR)
        randoms_weights1 = w_r
        nd = len(xd)
        nr = len(xR)

    if RANK == 0:
        log("Starting correlation function calculation...")
        log(f"  MPI ranks: {SIZE}, OpenMP threads: {nthreads}")
        log(f"  N_data   = {nd:,d}")
        log(f"  N_random = {nr:,d}")

    t_start = time.time()

    res = TwoPointCorrelationFunction(
        mode='smu',
        edges=(s_edges, mu_edges),
        data_positions1=data_positions1,
        data_weights1=data_weights1,
        randoms_positions1=randoms_positions1,
        randoms_weights1=randoms_weights1,
        estimator='landyszalay',
        engine='corrfunc',
        nthreads=nthreads,
        position_type='xyz',
        mpicomm=mpicomm,
        mpiroot=mpiroot,
        bin_type='lin',
        compute_sepsavg=True,
        los=los
    )

    t_end = time.time()
    dt = t_end - t_start

    if RANK == 0:
        log(f"Correlation function computed in {dt:.2f} s ({dt / 60:.2f} min)")

    return res, dt


def save_multipoles_to_npz_and_log(res):
    """
    从 pycorr 结果中提取 multipoles，写 npz，并打印一些 BAO 相关的诊断
    """
    s, xi_ells = res.get_corr(return_sep=True, mode='poles', ells=(0, 2))
    xi0, xi2 = xi_ells  # monopole, quadrupole

    s = np.asarray(s, dtype=np.float64)
    xi0 = np.asarray(xi0, dtype=np.float64)
    xi2 = np.asarray(xi2, dtype=np.float64)

    os.makedirs(os.path.dirname(F_OUT_NPZ), exist_ok=True)
    log(f"Saving multipoles to: {F_OUT_NPZ}")
    np.savez(F_OUT_NPZ, s=s, xi0=xi0, xi2=xi2)

    # 一些简单诊断
    s_bao_mask = (s >= 90) & (s <= 130)
    if np.any(s_bao_mask):
        s_bao = s[s_bao_mask]
        xi0_bao = xi0[s_bao_mask]
        idx_bao = np.argmax(xi0_bao)
        log(f"  BAO peak (90-130 h^-1 Mpc): s = {s_bao[idx_bao]:.1f} h^-1 Mpc")

    s_large_mask = (s >= 160) & (s <= 200)
    if np.any(s_large_mask):
        xi0_large = xi0[s_large_mask]
        log(f"  Large-scale (160-200 h^-1 Mpc): median xi0 = {np.median(xi0_large):.6f}")

    return s, xi0, xi2


def write_meta(timer_dict, test_info, run_config):
    """
    保存元数据（仅 rank 0 调用）
    """
    meta = {
        'cosmology': {
            'h': h,
            'Om0': Om0
        },
        'binning': {
            's_edges': s_edges.tolist(),
            'mu_edges': mu_edges.tolist(),
            'n_bins_s': len(s_edges) - 1,
            'n_bins_mu': len(mu_edges) - 1
        },
        'parallelization': {
            'mpi_ranks': SIZE,
            'omp_threads': nthreads
        },
        'timing': timer_dict,
        'files': {
            'dla_catalog': F_DLA,
            'dla_random': F_DLA_RAND,
            'output_npz': F_OUT_NPZ
        },
        'run_config': run_config,
        'test_mode': test_info,
        'notes': "MPI+OpenMP computation using pycorr+Corrfunc. Landy-Szalay estimator. Distances in h^-1 Mpc."
    }

    os.makedirs(os.path.dirname(F_OUT_META), exist_ok=True)
    log(f"Saving metadata to: {F_OUT_META}")
    with open(F_OUT_META, 'w') as f:
        json.dump(meta, f, indent=2)
    log("Metadata saved successfully")


def parse_args():
    """
    解析命令行参数 + 环境变量
    """
    parser = argparse.ArgumentParser(
        description="DLA auto-correlation with MPI+OpenMP (CSST forecast)"
    )
    parser.add_argument(
        "--test-fraction", type=float, default=None,
        help="Use only a fraction of the catalog (0<frac<=1) for quick tests."
    )
    parser.add_argument(
        "--test-max-dla", type=int, default=None,
        help="Use at most N DLA objects (will derive an effective fraction)."
    )
    parser.add_argument(
        "--test-seed", type=int, default=12345,
        help="Random seed for test-mode sub-sampling."
    )
    parser.add_argument(
        "--dla-file", default=F_DLA,
        help="DLA data catalog FITS file."
    )
    parser.add_argument(
        "--random-file", default=F_DLA_RAND,
        help="DLA random catalog FITS file."
    )
    parser.add_argument(
        "--output-npz", default=F_OUT_NPZ,
        help="Output NPZ file for xi multipoles."
    )
    parser.add_argument(
        "--output-meta", default=F_OUT_META,
        help="Output JSON metadata file."
    )
    parser.add_argument(
        "--data-zcol", default="Z_DLA_RSD",
        help="Redshift column for the DLA data catalog."
    )
    parser.add_argument(
        "--random-zcol", default="Z_DLA_RSD",
        help="Redshift column for the DLA random catalog."
    )
    parser.add_argument(
        "--los", choices=("midpoint", "endpoint", "firstpoint", "x", "y", "z"),
        default="midpoint",
        help="Line-of-sight convention for pycorr multipoles."
    )

    args = parser.parse_args()

    # 允许用环境变量覆盖/提供
    env_frac = os.environ.get("TEST_FRACTION", None)
    if env_frac is not None and args.test_fraction is None:
        try:
            args.test_fraction = float(env_frac)
        except ValueError:
            pass

    env_max = os.environ.get("TEST_MAX_DLA", None)
    if env_max is not None and args.test_max_dla is None:
        try:
            args.test_max_dla = int(env_max)
        except ValueError:
            pass

    return args


# ========== Main Program ==========

def main():
    global F_DLA, F_DLA_RAND, F_OUT_NPZ, F_OUT_META

    args = parse_args()
    F_DLA = args.dla_file
    F_DLA_RAND = args.random_file
    F_OUT_NPZ = args.output_npz
    F_OUT_META = args.output_meta

    timer = {}
    t_total_start = time.time()

    if RANK == 0:
        log("=" * 70)
        log("DLA Auto-Correlation Function (MPI + OpenMP)")
        log("=" * 70)
        log("Configuration:")
        log(f"  MPI ranks:            {SIZE}")
        log(f"  OMP threads per rank: {nthreads}")
        log(f"  s range: [{s_edges.min():.1f}, {s_edges.max():.1f}] h^-1 Mpc")
        log(f"  Number of s bins:     {len(s_edges) - 1}")
        log(f"  LOS convention:       {args.los}")
        if args.test_fraction is not None or args.test_max_dla is not None:
            log("-" * 70)
            log("Test mode enabled:")
            log(f"  test_fraction = {args.test_fraction}")
            log(f"  test_max_dla  = {args.test_max_dla}")
            log(f"  test_seed     = {args.test_seed}")
        log("=" * 70)

    # 1. 读取和转换 catalog（只在 rank 0 读）
    t_io_start = time.time()

    if HAS_MPI and SIZE > 1:
        if RANK == 0:
            xd, yd, zd, w_d = load_and_convert_catalog(
                F_DLA,
                [args.data_zcol],
                label="DLA catalog"
            )
            xR, yR, zR, w_r = load_and_convert_catalog(
                F_DLA_RAND,
                [args.random_zcol],
                label="DLA random catalog"
            )

            # ---- 测试模式子样本 ----
            frac_data = 1.0
            frac_rand = 1.0
            if args.test_fraction is not None or args.test_max_dla is not None:
                xd, yd, zd, w_d, frac_data = downsample_catalog(
                    xd, yd, zd, w_d,
                    frac=args.test_fraction,
                    max_n=args.test_max_dla,
                    seed=args.test_seed,
                    label="DLA"
                )
                # 对 random 用同样的 fraction 保持 n_rand / n_data 比例
                xR, yR, zR, w_r, frac_rand = downsample_catalog(
                    xR, yR, zR, w_r,
                    frac=frac_data,   # 强行用 data 的 frac
                    max_n=None,
                    seed=args.test_seed + 1,
                    label="Random"
                )
        else:
            xd = yd = zd = w_d = None
            xR = yR = zR = w_r = None
            frac_data = frac_rand = 1.0
    else:
        # 单进程 / 没有 mpi4py 的 fallback
        xd, yd, zd, w_d = load_and_convert_catalog(
            F_DLA,
            [args.data_zcol],
            label="DLA catalog"
        )
        xR, yR, zR, w_r = load_and_convert_catalog(
            F_DLA_RAND,
            [args.random_zcol],
            label="DLA random catalog"
        )

        frac_data = frac_rand = 1.0
        if args.test_fraction is not None or args.test_max_dla is not None:
            xd, yd, zd, w_d, frac_data = downsample_catalog(
                xd, yd, zd, w_d,
                frac=args.test_fraction,
                max_n=args.test_max_dla,
                seed=args.test_seed,
                label="DLA"
            )
            xR, yR, zR, w_r, frac_rand = downsample_catalog(
                xR, yR, zR, w_r,
                frac=frac_data,
                max_n=None,
                seed=args.test_seed + 1,
                label="Random"
            )

    t_io_end = time.time()
    if RANK == 0:
        timer['io'] = t_io_end - t_io_start
        log(f"Data loading completed in {timer['io']:.2f} s")

    # 2. 计算相关函数（所有 rank 一起调用，使用 mpicomm）
    res, dt_corr = compute_correlation_function(xd, yd, zd, xR, yR, zR, w_d, w_r, args.los)
    if RANK == 0:
        timer['correlation'] = dt_corr

    # 3. 同步所有 rank
    if COMM is not None:
        COMM.Barrier()

    # 4. 保存结果 / meta（仅 rank 0）
    if RANK == 0:
        t_save_start = time.time()

        _ = save_multipoles_to_npz_and_log(res)

        t_save_end = time.time()
        timer['save'] = t_save_end - t_save_start

        t_total_end = time.time()
        timer['total'] = t_total_end - t_total_start

        test_info = {
            'fraction_data': frac_data,
            'fraction_random': frac_rand,
            'arg_test_fraction': args.test_fraction,
            'arg_test_max_dla': args.test_max_dla,
            'test_seed': args.test_seed
        }
        run_config = {
            'data_zcol': args.data_zcol,
            'random_zcol': args.random_zcol,
            'los': args.los,
            'estimator': 'landyszalay'
        }

        write_meta(timer, test_info, run_config)

        log("=" * 70)
        log("Timing summary:")
        log(f"  I/O:           {timer['io']:.2f} s")
        log(f"  Correlation:   {timer['correlation']:.2f} s")
        log(f"  Save:          {timer['save']:.2f} s")
        log(f"  Total:         {timer['total']:.2f} s ({timer['total']/60:.2f} min)")
        log("=" * 70)
        log("All done!")
        log("=" * 70)


if __name__ == "__main__":
    main()
