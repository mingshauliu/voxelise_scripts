#!/usr/bin/env python
"""Worker: voxelize one TNG300-Dark subcube via kNN spherical-kernel deposit.

For subcube index i = ix*N_sub^2 + iy*N_sub + iz:
  - load own subcube positions from stage_dir/sub_{i:03d}.bin
  - load 26 neighbor subcubes, periodic-shift into own local frame, filter to
    within `halo_vox*voxsize` of own subcube boundary
  - build KDTree on (own + halo) via CL.KDTree_distance under periodic local box
  - take kNN-32 radii for own particles only
  - voxelize_stack with own particles into a (local_grid)^3 grid where
    local_grid = subcube_grid + 2*(halo_vox + pad_vox), padded with pad_vox
    zero-voxels per side to suppress voxelize's periodic wrap
  - extract central (subcube_grid + 2*halo_vox)^3 (own + halo overflow region)
  - save to out_dir/sub_{i:03d}.npy

Mass of each DM particle is uniform (MassTable[1]*1e10).
"""
import os, sys, argparse, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from voxlib.core import voxelize_stack, compute_radii, voxel_volume


def load_subcube_bin(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    return np.fromfile(path, dtype=np.float32).reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage_dir", default="/mnt/home/mliu1/ceph/TNG300-DARK/subcube_stage")
    ap.add_argument("--out_dir", default="/mnt/home/mliu1/ceph/TNG300-DARK/subcube_grids")
    ap.add_argument("--subcube_idx", type=int, required=True)
    ap.add_argument("--N_sub", type=int, default=6)
    ap.add_argument("--sub_size", type=float, default=50.0)
    ap.add_argument("--global_box", type=float, default=300.0)
    ap.add_argument("--subcube_grid", type=int, default=128)
    ap.add_argument("--halo_vox", type=int, default=16)
    ap.add_argument("--pad_vox", type=int, default=16)
    ap.add_argument("--mass_per_particle", type=float, default=4.7272e7)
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
    ix = i // (NS * NS)
    iy = (i // NS) % NS
    iz = i % NS
    origin = np.array([ix, iy, iz], dtype=np.float32) * args.sub_size
    print(f"subcube {i} = ({ix},{iy},{iz}) origin={origin}")
    print(f"voxsize={voxsize:.6f} local_grid={local_grid} local_box={local_box:.6f}")
    print(f"shift={shift:.6f} halo_filter_mpc={halo_filter_mpc:.6f}")

    out_extent = args.subcube_grid + 2 * args.halo_vox
    out_path = f"{args.out_dir}/sub_{i:03d}.npy"

    t0 = time.time()
    own = load_subcube_bin(f"{args.stage_dir}/sub_{i:03d}.bin")
    print(f"own particles: {len(own)}")
    if len(own) == 0:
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
                pos = load_subcube_bin(f"{args.stage_dir}/sub_{ni:03d}.bin")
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

    own_local = (own - origin + shift).astype(np.float32)
    halo_local = (halo + shift).astype(np.float32)
    combined = np.concatenate([own_local, halo_local], axis=0)
    print(f"combined: {len(combined)} (own={len(own_local)} halo={len(halo_local)})")

    R = compute_radii(combined, args.kNN_k, local_box, args.kNN_threads, verbose=True, eps=1e-8)
    R_own = R[: len(own_local)].astype(np.float32)
    print(f"R_own: min={R_own.min():.4e} max={R_own.max():.4e} median={np.median(R_own):.4e}")

    Mc = np.full(len(own_local), args.mass_per_particle, dtype=np.float32)
    Vv = voxel_volume(local_box, local_grid)
    fields = voxelize_stack({"Mcdm": Mc}, own_local, R_own, local_box, Vv, local_grid, strict=False)
    g = fields["Mcdm"]
    print(f"local grid {g.shape} sum {g.sum():.6e}")

    lo = args.pad_vox
    hi = args.pad_vox + 2 * args.halo_vox + args.subcube_grid
    out = g[lo:hi, lo:hi, lo:hi]
    np.save(out_path, out)
    print(f"saved {out.shape} sum={out.sum():.6e} total elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
