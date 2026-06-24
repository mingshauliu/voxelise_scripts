#!/usr/bin/env python
"""Electron density voxelization. Replaces EAGLE_ne.py / Magneticum_ne.py / IllustrisTNG50_ne.py.

Two stages (idempotent / resumable), mirroring voxelise/voxelise_nbody_vel.py:
  1. (default)  per-cube voxelisation -> {root_out}/{sim}/ne_{grid}_{ii}_z={z}.npy.
                Parallel-safe: split [--start,--end) across array tasks / disBatch.
  2. --stack    assemble the 1000 per-cube LH cubes -> a single stacked grid the FM
                cache (prep_cache.py --with_ne) reads:
                {stack_dir}/Grids_ne_{sim}_LH_{grid}_z=0.0.npy  (N_LH, grid^3, f32).

Usage:
    python voxelize_ne.py --sim IllustrisTNG --suite LH --snapnum 90 --grid 128 \
        --root_out /mnt/home/mliu1/ceph/CAMELS-L25n256/ne_percube --start 0 --end 1000
    python voxelize_ne.py --sim IllustrisTNG --stack \
        --root_out /mnt/home/mliu1/ceph/CAMELS-L25n256/ne_percube      # after all cubes exist
"""
import argparse, os, sys
import numpy as np
from numpy.lib.format import open_memmap
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from voxlib import generate_ne_grids, SIM_SPECS

DEFAULT_STACK_DIR = "/mnt/ceph/users/mliu1/CAMELS-L25n256"
N_LH = 1000


def percube_path(root_out, sim, grid, i, z=0.0):
    # mirrors voxlib.pipeline._out_path(root_out, sim, "ne", grid, ii="LH_{i}", redshift)
    return os.path.join(root_out, sim, f"ne_{grid}_LH_{i}_z={z:.1f}.npy")


def stack_sim(sim, root_out, grid, stack_dir, n_lh=N_LH, z=0.0):
    os.makedirs(stack_dir, exist_ok=True)
    out = os.path.join(stack_dir, f"Grids_ne_{sim}_LH_{grid}_z={z:.1f}.npy")
    arr = open_memmap(out, mode="w+", dtype=np.float32, shape=(n_lh, grid, grid, grid))
    missing = []
    for i in range(n_lh):
        p = percube_path(root_out, sim, grid, i, z)
        if not os.path.exists(p):
            missing.append(i); continue
        arr[i] = np.load(p).astype(np.float32)
    arr.flush(); del arr
    if missing:
        print(f"[{sim}] WARNING {len(missing)} cubes missing (zero-filled): "
              f"{missing[:10]}{'...' if len(missing) > 10 else ''}")
    print(f"[{sim}] stacked {n_lh - len(missing)}/{n_lh} -> {out}")


def main():
    ap = argparse.ArgumentParser(description="Voxelize electron density (ne) field.")
    ap.add_argument("--sim", required=True, choices=list(SIM_SPECS))
    ap.add_argument("--suite", default="LH", choices=["LH", "CV", "1P", "EX", "SB35"])
    ap.add_argument("--snapnum", type=int, default=90)
    ap.add_argument("--grid", type=int, default=128, choices=[128, 256, 512])
    ap.add_argument("--root", default="/mnt/ceph/users/camels/Sims")
    ap.add_argument("--root_out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--kNN_k", type=int, default=32)
    ap.add_argument("--kNN_threads", type=int, default=128)
    ap.add_argument("--no_skip_existing", action="store_true")
    ap.add_argument("--stack", action="store_true",
                    help="assemble per-cube LH cubes -> stacked Grids_ne_{sim}_LH file")
    ap.add_argument("--stack_dir", default=DEFAULT_STACK_DIR,
                    help="output dir for the stacked grid (default: %(default)s)")
    args = ap.parse_args()

    if args.stack:
        stack_sim(args.sim, args.root_out, args.grid, args.stack_dir)
        return

    generate_ne_grids(
        root=args.root, root_out=args.root_out,
        sim=args.sim, suite=args.suite, snapnum=args.snapnum, grid=args.grid,
        kNN_k=args.kNN_k, kNN_threads=args.kNN_threads,
        start=args.start, end=args.end,
        skip_existing=not args.no_skip_existing,
    )


if __name__ == "__main__":
    main()
