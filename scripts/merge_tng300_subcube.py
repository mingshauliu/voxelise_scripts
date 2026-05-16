#!/usr/bin/env python
"""Merge N_sub^3 subcube-grid .npy files into final (global_grid)^3 grid.

Each input sub_{i:03d}.npy has shape (subcube_grid + 2*halo_vox)^3 covering global
voxel range [ix*subcube_grid - halo_vox, ix*subcube_grid + subcube_grid + halo_vox]
per axis, with periodic wrap mod global_grid.

Sums all contributions: regions where adjacent subcubes' halos overlap accumulate
correctly (mass deposited in those voxels by neighbor's own particles).
"""
import os, sys, argparse, time
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="/mnt/home/mliu1/ceph/TNG300-DARK/subcube_grids")
    ap.add_argument("--out", default="/mnt/home/mliu1/ceph/TNG300-DARK/Nbody_768_TNG300-1-Dark_z=0.0_kNN.npy")
    ap.add_argument("--N_sub", type=int, default=6)
    ap.add_argument("--subcube_grid", type=int, default=128)
    ap.add_argument("--halo_vox", type=int, default=16)
    ap.add_argument("--global_grid", type=int, default=768)
    args = ap.parse_args()

    G = np.zeros((args.global_grid,) * 3, dtype=np.float64)  # accumulate in float64 for stability
    extent = args.subcube_grid + 2 * args.halo_vox
    NS = args.N_sub

    t0 = time.time()
    for i in range(NS ** 3):
        ix = i // (NS * NS)
        iy = (i // NS) % NS
        iz = i % NS
        sub = np.load(f"{args.in_dir}/sub_{i:03d}.npy").astype(np.float64)
        if sub.shape != (extent,) * 3:
            raise RuntimeError(f"sub {i} shape mismatch: {sub.shape} vs {(extent,)*3}")
        x0 = ix * args.subcube_grid - args.halo_vox
        y0 = iy * args.subcube_grid - args.halo_vox
        z0 = iz * args.subcube_grid - args.halo_vox
        xs = (np.arange(extent) + x0) % args.global_grid
        ys = (np.arange(extent) + y0) % args.global_grid
        zs = (np.arange(extent) + z0) % args.global_grid
        G[np.ix_(xs, ys, zs)] += sub
        if i % 24 == 0 or i == NS ** 3 - 1:
            print(f"[merge] sub {i:3d} cumul sum={G.sum():.6e} elapsed={time.time()-t0:.1f}s")

    G32 = G.astype(np.float32)
    np.save(args.out, G32)
    print(f"saved {args.out} shape={G32.shape} sum={G32.sum():.6e} (float64 accum sum={G.sum():.6e})")


if __name__ == "__main__":
    main()
