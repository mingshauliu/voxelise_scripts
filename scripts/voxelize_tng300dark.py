#!/usr/bin/env python
"""Voxelize TNG300-Dark single snapshot at 768^3 (matches L50/128 voxel size).

TNG300-1-Dark: BoxSize=205 cMpc/h, 2500^3 DM (~1.56e10), 75 chunks. Uniform DM mass.

Two algorithms:

  --algo kNN  (default): voxlib.core.voxelize_stack with k=32 radii via CL.KDTree_distance.
              Concatenates all chunks into one (N,3) array, then global KDTree.
              Memory: pos (~187 GB) + radii (~62 GB) + tree internal + working.
              Plan for ~600+ GB RAM and several hours runtime.

  --algo NGP/CIC/TSC/PCS: MAS_library chunk-by-chunk deposit. O(N) memory bound to one chunk.
              Cheap (~10 min). Use as fallback if kNN OOMs.
"""
import os, sys, argparse
import numpy as np
import h5py


def _read_header(first):
    with h5py.File(first, "r") as f:
        BoxSize = float(f["Header"].attrs["BoxSize"]) / 1e3
        redshift = float(f["Header"].attrs["Redshift"])
        Masses = f["Header"].attrs["MassTable"][:] * 1e10
        Ntot = f["Header"].attrs["NumPart_Total"]
        Ntot_hw = f["Header"].attrs["NumPart_Total_HighWord"] if "NumPart_Total_HighWord" in f["Header"].attrs else None
    Npart = int(Ntot[1])
    if Ntot_hw is not None:
        Npart += int(Ntot_hw[1]) << 32
    return BoxSize, redshift, Masses, Npart


def _chunk_paths(root, snapnum, num_chunks):
    return [f"{root}/snap_{snapnum:03d}.{c}.hdf5" for c in range(num_chunks)]


def _validate_chunks(paths, require):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing and require:
        sys.exit(f"missing {len(missing)} chunk(s); aborting (--require_complete). first: {missing[0]}")
    return [p for p in paths if os.path.exists(p)]


def run_mas(args, BoxSize, Masses, Npart):
    import MAS_library as MASL
    paths = _validate_chunks(_chunk_paths(args.root, args.snapnum, args.num_chunks), args.require_complete)
    count_grid = np.zeros((args.grid, args.grid, args.grid), dtype=np.float32)
    seen = 0
    for c, path in enumerate(paths):
        try:
            with h5py.File(path, "r") as f:
                pos = (f["PartType1/Coordinates"][:] / 1e3).astype(np.float32)
        except (OSError, KeyError) as e:
            print(f"[chunk {c}] read failed ({e!r}), skipping")
            continue
        n = len(pos)
        seen += n
        MASL.MA(pos, count_grid, BoxSize, args.mas)
        print(f"[chunk {c}] N={n} cumulative={seen} grid_sum={count_grid.sum():.6e}")
        del pos
    return count_grid * Masses[1], seen


def run_knn(args, BoxSize, Masses, Npart):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from voxlib.core import voxelize_stack, compute_radii, voxel_volume

    paths = _validate_chunks(_chunk_paths(args.root, args.snapnum, args.num_chunks), True)

    print(f"Pre-allocating positions for {Npart} particles ({Npart * 12 / 1e9:.1f} GB)...")
    pos_all = np.empty((Npart, 3), dtype=np.float32)
    seen = 0
    for c, path in enumerate(paths):
        with h5py.File(path, "r") as f:
            chunk = f["PartType1/Coordinates"][:] / 1e3
            n = chunk.shape[0]
            pos_all[seen:seen + n] = chunk
            seen += n
            print(f"[chunk {c}] N={n} cumulative={seen}")
            del chunk
    if seen != Npart:
        print(f"WARNING: read {seen} != expected {Npart}")
        pos_all = pos_all[:seen]

    print("Computing kNN radii (CL.KDTree_distance)...")
    Rc = compute_radii(pos_all, args.kNN_k, BoxSize, args.kNN_threads, verbose=True, eps=1e-8)
    print(f"Radii: min={Rc.min():.4e} max={Rc.max():.4e} mean={Rc.mean():.4e} Mpc/h")

    Mc = np.full(seen, Masses[1], dtype=np.float32)
    Vv = voxel_volume(BoxSize, args.grid)
    print("Voxelizing...")
    fields = voxelize_stack({"Mcdm": Mc}, pos_all, Rc, BoxSize, Vv, args.grid, strict=False)
    return fields["Mcdm"], seen


def main():
    ap = argparse.ArgumentParser(description="Voxelize TNG300-Dark to a regular grid.")
    ap.add_argument("--root", default="/mnt/home/mliu1/ceph/TNG300-DARK")
    ap.add_argument("--snapnum", type=int, default=99)
    ap.add_argument("--grid", type=int, default=768)
    ap.add_argument("--num_chunks", type=int, default=75)
    ap.add_argument("--algo", default="kNN", choices=["kNN", "NGP", "CIC", "TSC", "PCS"])
    ap.add_argument("--mas", default="NGP",
                    help="MAS scheme when --algo MAS-style. Ignored for kNN.")
    ap.add_argument("--kNN_k", type=int, default=32)
    ap.add_argument("--kNN_threads", type=int, default=128)
    ap.add_argument("--out", default=None)
    ap.add_argument("--require_complete", action="store_true")
    args = ap.parse_args()

    if args.algo != "kNN":
        args.mas = args.algo

    first = f"{args.root}/snap_{args.snapnum:03d}.0.hdf5"
    if not os.path.exists(first):
        sys.exit(f"missing first chunk: {first}")
    BoxSize, redshift, Masses, Npart = _read_header(first)
    print(f"BoxSize: {BoxSize:.3f} Mpc/h | z = {redshift:.4f} | N_DM = {Npart}")
    print(f"DM mass per particle = {Masses[1]:.4e} Msun/h")
    print(f"Voxel size = {BoxSize / args.grid:.4f} Mpc/h | grid = {args.grid}^3 | algo = {args.algo}")

    if args.algo == "kNN":
        mass_grid, seen = run_knn(args, BoxSize, Masses, Npart)
    else:
        mass_grid, seen = run_mas(args, BoxSize, Masses, Npart)

    out = args.out or f"{args.root}/Nbody_{args.grid}_TNG300-1-Dark_z={redshift:.1f}.npy"
    np.save(out, mass_grid)
    print(f"Saved {out}")
    print(f"Total mass on grid = {mass_grid.sum():.6e} Msun/h | expected = {seen * Masses[1]:.6e} Msun/h")


if __name__ == "__main__":
    main()
