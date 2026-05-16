#!/usr/bin/env python
"""Worker: voxelize one TNG300-1 gas subcube via kNN spherical-kernel deposit.

Reads own + 26 neighbor subcubes (pos + mass for own, pos only for halo),
KDTree on (own+halo), kNN-32 radii for own only, deposit per-particle mass
via voxelize_stack into a padded local grid, extract central own+halo region.
"""
import os, sys, argparse, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from voxlib.core import voxelize_stack, compute_radii, voxel_volume


def load_subcube_bin_pm(path):
    """Load (N,4): pos + mass. Returns (pos, mass)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    arr = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    return arr[:, :3].copy(), arr[:, 3].copy()


def load_subcube_bin_pos(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    arr = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    return arr[:, :3].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage_dir", default="/mnt/home/mliu1/ceph/TNG300-FIELD/subcube_stage_gas")
    ap.add_argument("--out_dir", default="/mnt/home/mliu1/ceph/TNG300-FIELD/subcube_grids_gas")
    ap.add_argument("--subcube_idx", type=int, required=True)
    ap.add_argument("--N_sub", type=int, default=6)
    ap.add_argument("--sub_size", type=float, default=50.0)
    ap.add_argument("--global_box", type=float, default=300.0)
    ap.add_argument("--subcube_grid", type=int, default=128)
    ap.add_argument("--halo_vox", type=int, default=16)
    ap.add_argument("--pad_vox", type=int, default=16)
    ap.add_argument("--kNN_k", type=int, default=32)
    ap.add_argument("--kNN_threads", type=int, default=128)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    voxsize = args.sub_size / args.subcube_grid
    local_grid = args.subcube_grid + 2 * (args.halo_vox + args.pad_vox)
    local_box = local_grid * voxsize
    shift = (args.halo_vox + args.pad_vox) * voxsize
    halo_filter_mpc = args.halo_vox * voxsize

    i = args.subcube_idx
    NS = args.N_sub
    ix = i // (NS * NS); iy = (i // NS) % NS; iz = i % NS
    origin = np.array([ix, iy, iz], dtype=np.float32) * args.sub_size
    print(f"subcube {i} = ({ix},{iy},{iz}) origin={origin}")
    print(f"voxsize={voxsize:.6f} local_grid={local_grid} local_box={local_box:.6f}")

    out_extent = args.subcube_grid + 2 * args.halo_vox
    out_path = f"{args.out_dir}/sub_{i:03d}.npy"

    t0 = time.time()
    own_pos, own_mass = load_subcube_bin_pm(f"{args.stage_dir}/sub_{i:03d}.bin")
    print(f"own gas particles: {len(own_pos)}")
    if len(own_pos) == 0:
        np.save(out_path, np.zeros((out_extent,) * 3, dtype=np.float32))
        print(f"empty subcube; wrote zero grid {out_extent}^3")
        return

    halos = []
    for dix in (-1, 0, 1):
        for diy in (-1, 0, 1):
            for diz in (-1, 0, 1):
                if dix == 0 and diy == 0 and diz == 0:
                    continue
                nx = (ix + dix) % NS
                ny = (iy + diy) % NS
                nz = (iz + diz) % NS
                ni = nx * (NS * NS) + ny * NS + nz
                pos = load_subcube_bin_pos(f"{args.stage_dir}/sub_{ni:03d}.bin")
                if len(pos) == 0:
                    continue
                rel = pos - origin
                rel = rel - np.round(rel / args.global_box) * args.global_box
                in_halo = np.all(
                    (rel >= -halo_filter_mpc - 1e-3) &
                    (rel <= args.sub_size + halo_filter_mpc + 1e-3),
                    axis=1,
                )
                if in_halo.any():
                    halos.append(rel[in_halo])
    halo = np.concatenate(halos, axis=0) if halos else np.zeros((0, 3), dtype=np.float32)
    print(f"halo particles after filter: {len(halo)} (elapsed {time.time()-t0:.1f}s)")

    own_local = (own_pos - origin + shift).astype(np.float32)
    halo_local = (halo + shift).astype(np.float32)
    combined = np.concatenate([own_local, halo_local], axis=0)
    print(f"combined: {len(combined)} (own={len(own_local)} halo={len(halo_local)})")

    R = compute_radii(combined, args.kNN_k, local_box, args.kNN_threads, verbose=True, eps=1e-8)
    R_own = R[: len(own_local)].astype(np.float32)
    print(f"R_own: min={R_own.min():.4e} max={R_own.max():.4e} median={np.median(R_own):.4e}")

    Vv = voxel_volume(local_box, local_grid)
    fields = voxelize_stack({"Mgas": own_mass.astype(np.float32)}, own_local, R_own, local_box, Vv, local_grid, strict=False)
    g = fields["Mgas"]
    print(f"local grid {g.shape} sum {g.sum():.6e}")

    lo = args.pad_vox
    hi = args.pad_vox + 2 * args.halo_vox + args.subcube_grid
    out = g[lo:hi, lo:hi, lo:hi]
    np.save(out_path, out)
    print(f"saved {out.shape} sum={out.sum():.6e} total elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
