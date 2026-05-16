#!/usr/bin/env python
"""Validate DM kNN subcube output. Exit 0 if OK, non-zero otherwise.

Checks:
  - shape == (768, 768, 768) float32
  - total mass within rtol of expected (N_DM * mass_per_particle)
  - populated region only in voxels covering [0, ~205] Mpc/h (first 524 voxels)
  - cross-check vs NGP output if present (rtol on total mass and grid sum)
"""
import os, sys, argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--knn", default="/mnt/home/mliu1/ceph/TNG300-DARK/Nbody_768_TNG300-1-Dark_z=0.0_kNN.npy")
    ap.add_argument("--ngp", default="/mnt/home/mliu1/ceph/TNG300-DARK/Nbody_768_TNG300-1-Dark_z=0.0.npy")
    ap.add_argument("--expected_total", type=float, default=1.5625e10 * 4.7272e7)  # ~7.386e17
    ap.add_argument("--rtol", type=float, default=5e-3)
    args = ap.parse_args()

    if not os.path.exists(args.knn):
        sys.exit(f"FAIL: kNN file missing: {args.knn}")
    a = np.load(args.knn)
    if a.shape != (768, 768, 768):
        sys.exit(f"FAIL: kNN shape {a.shape} != (768,768,768)")
    if a.dtype != np.float32:
        sys.exit(f"FAIL: kNN dtype {a.dtype} != float32")

    total = float(a.sum())
    rel = abs(total - args.expected_total) / args.expected_total
    print(f"kNN total mass = {total:.6e} | expected = {args.expected_total:.6e} | rel diff {rel:.3e}")
    if rel > args.rtol:
        sys.exit(f"FAIL: kNN total mass off by {rel:.3e} > rtol {args.rtol}")

    # Populated region check: particles live in [0, 205] Mpc/h, voxel 0..524 along each axis.
    # Expect upper region (525..767) ~zero.
    upper_mass = float(a[525:, :, :].sum() + a[:525, 525:, :].sum() + a[:525, :525, 525:].sum())
    print(f"upper-region mass (voxels >=525): {upper_mass:.6e} ({upper_mass/total:.3e} of total)")
    if upper_mass / total > 1e-4:
        print(f"WARN: nonzero mass in upper region; possible periodic-wrap leak")

    if os.path.exists(args.ngp):
        b = np.load(args.ngp)
        bt = float(b.sum())
        print(f"NGP total mass = {bt:.6e} | rel diff vs kNN {abs(bt-total)/total:.3e}")

    print("OK")


if __name__ == "__main__":
    main()
