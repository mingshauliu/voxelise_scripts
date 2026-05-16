#!/usr/bin/env python
"""Voxelize TNG300-1 gas mass at 768^3 (matches L50/128 voxel size).

TNG300-1: BoxSize=205 cMpc/h, 2500^3 gas, 600 chunks. Per-particle gas mass.

Two algorithms:

  --algo kNN  (default): voxlib.core.voxelize_stack with k=32 radii via CL.KDTree_distance.
              Pre-allocates all positions+masses, builds global KDTree.
              Memory: pos ~187 GB + mass ~62 GB + radii ~62 GB + tree internal.
              Needs >=2 TB node (use --partition=mem).

  --algo NGP/CIC/TSC/PCS: MAS_library chunk-by-chunk deposit. O(N) memory bound to one chunk.

Output: {root}/Mgas_{grid}_TNG300-1_z={z:.1f}.npy  (Msun/h per voxel)
"""
import os, sys, argparse
import numpy as np
import h5py


def _read_header(first):
    with h5py.File(first, "r") as f:
        BoxSize = float(f["Header"].attrs["BoxSize"]) / 1e3
        redshift = float(f["Header"].attrs["Redshift"])
        h = float(f["Header"].attrs["HubbleParam"])
        Ntot = f["Header"].attrs["NumPart_Total"]
        Ntot_hw = f["Header"].attrs["NumPart_Total_HighWord"] if "NumPart_Total_HighWord" in f["Header"].attrs else None
    Ngas = int(Ntot[0])
    if Ntot_hw is not None:
        Ngas += int(Ntot_hw[0]) << 32
    return BoxSize, redshift, h, Ngas


def _chunk_paths(root, snapnum, num_chunks):
    return [f"{root}/snap_{snapnum:03d}.{c}.hdf5" for c in range(num_chunks)]


def _validate_chunks(paths, require, min_size):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing and require:
        sys.exit(f"missing {len(missing)} chunk(s); aborting. first: {missing[0]}")
    present = [p for p in paths if os.path.exists(p)]
    if require:
        small = [p for p in present if os.path.getsize(p) < min_size]
        if small:
            sizes = ", ".join(f"{os.path.basename(p)}={os.path.getsize(p)}" for p in small[:5])
            sys.exit(f"{len(small)} chunk(s) below min_size {min_size}: {sizes}")
    return present


def run_mas(args, BoxSize):
    import MAS_library as MASL
    paths = _validate_chunks(_chunk_paths(args.root, args.snapnum, args.num_chunks),
                              args.require_complete, args.min_size)
    mass_grid = np.zeros((args.grid, args.grid, args.grid), dtype=np.float32)
    seen = 0
    for c, path in enumerate(paths):
        try:
            with h5py.File(path, "r") as f:
                if "PartType0" not in f or f["PartType0/Coordinates"].shape[0] == 0:
                    continue
                pos = ((f["PartType0/Coordinates"][:] / 1e3) * args.pos_scale).astype(np.float32)
                Mg = (f["PartType0/Masses"][:] * 1e10).astype(np.float32)
        except (OSError, KeyError) as e:
            print(f"[chunk {c}] read failed ({e!r}), skipping")
            continue
        n = len(pos)
        seen += n
        MASL.MA(pos, mass_grid, BoxSize, args.mas, W=Mg)
        if c % 50 == 0 or c == len(paths) - 1:
            print(f"[chunk {c}] N={n} cumulative={seen} grid_sum={mass_grid.sum():.6e}")
        del pos, Mg
    return mass_grid, seen


def _compute_radii_batched(pos, k, BoxSize, threads, batch=10_000_000, eps=1e-8):
    """Build cKDTree once on pos, query in batches, return float32 k-th-NN distance."""
    import time
    from scipy.spatial import cKDTree
    t0 = time.time()
    print(f"Building cKDTree on {len(pos)} pts (periodic BoxSize={BoxSize:.4f})...")
    tree = cKDTree(pos, boxsize=BoxSize * (1.0 + eps))
    print(f"Tree built in {time.time()-t0:.1f}s")
    R = np.empty(len(pos), dtype=np.float32)
    t1 = time.time()
    for start in range(0, len(pos), batch):
        stop = min(start + batch, len(pos))
        dist, _ = tree.query(pos[start:stop], k, workers=threads)
        R[start:stop] = dist[:, k - 1].astype(np.float32)
        del dist
        print(f"[query] {stop}/{len(pos)} ({100*stop/len(pos):.1f}%) elapsed={time.time()-t1:.1f}s")
    return R


def run_knn(args, BoxSize, Ngas):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from voxlib.core import voxelize_stack, voxel_volume

    paths = _validate_chunks(_chunk_paths(args.root, args.snapnum, args.num_chunks), True, args.min_size)

    print(f"Pre-allocating positions ({Ngas} particles, {Ngas * 12 / 1e9:.1f} GB) and masses ({Ngas * 4 / 1e9:.1f} GB)...")
    pos_all = np.empty((Ngas, 3), dtype=np.float32)
    mass_all = np.empty((Ngas,), dtype=np.float32)
    seen = 0
    for c, path in enumerate(paths):
        with h5py.File(path, "r") as f:
            if "PartType0" not in f or f["PartType0/Coordinates"].shape[0] == 0:
                continue
            n = f["PartType0/Coordinates"].shape[0]
            pos_all[seen:seen + n] = (f["PartType0/Coordinates"][:] / 1e3) * args.pos_scale
            mass_all[seen:seen + n] = f["PartType0/Masses"][:] * 1e10
            seen += n
        if c % 50 == 0 or c == len(paths) - 1:
            print(f"[chunk {c}] cumulative={seen}")
    if seen != Ngas:
        print(f"WARNING: read {seen} != expected {Ngas}; truncating")
        pos_all = pos_all[:seen]
        mass_all = mass_all[:seen]
    print(f"pos range: [{pos_all.min():.4f}, {pos_all.max():.4f}] Mpc/h | pos_scale={args.pos_scale}")

    print("Computing kNN radii (batched cKDTree.query)...")
    Rg = _compute_radii_batched(pos_all, args.kNN_k, BoxSize, args.kNN_threads,
                                 batch=args.knn_batch, eps=1e-8)
    print(f"Radii: min={Rg.min():.4e} max={Rg.max():.4e} mean={Rg.mean():.4e} Mpc/h")

    Vv = voxel_volume(BoxSize, args.grid)
    print("Voxelizing...")
    fields = voxelize_stack({"Mgas": mass_all}, pos_all, Rg, BoxSize, Vv, args.grid, strict=False)
    return fields["Mgas"], seen


def main():
    ap = argparse.ArgumentParser(description="Voxelize TNG300-1 gas mass.")
    ap.add_argument("--root", default="/mnt/home/mliu1/ceph/TNG300-FIELD")
    ap.add_argument("--snapnum", type=int, default=99)
    ap.add_argument("--grid", type=int, default=768)
    ap.add_argument("--num_chunks", type=int, default=600)
    ap.add_argument("--algo", default="kNN", choices=["kNN", "NGP", "CIC", "TSC", "PCS"])
    ap.add_argument("--mas", default="NGP", help="MAS scheme when --algo MAS-style. Ignored for kNN.")
    ap.add_argument("--kNN_k", type=int, default=32)
    ap.add_argument("--kNN_threads", type=int, default=128)
    ap.add_argument("--min_size", type=int, default=6_000_000_000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--require_complete", action="store_true")
    ap.add_argument("--box_size", type=float, default=None,
                    help="Override BoxSize (Mpc/h). Default: read from header.")
    ap.add_argument("--pos_scale", type=float, default=1.0,
                    help="Multiply positions by this factor (e.g. 300/205 to fill 300 Mpc/h grid).")
    ap.add_argument("--knn_batch", type=int, default=10_000_000)
    args = ap.parse_args()

    if args.algo != "kNN":
        args.mas = args.algo

    first = f"{args.root}/snap_{args.snapnum:03d}.0.hdf5"
    if not os.path.exists(first):
        sys.exit(f"missing first chunk: {first}")
    BoxSize_hdr, redshift, h, Ngas = _read_header(first)
    if args.box_size is not None:
        print(f"BoxSize override: header={BoxSize_hdr:.3f} -> using {args.box_size:.3f} Mpc/h")
        BoxSize = args.box_size
    else:
        BoxSize = BoxSize_hdr
    print(f"BoxSize: {BoxSize:.3f} Mpc/h | z = {redshift:.4f} | h = {h:.4f} | N_gas = {Ngas}")
    print(f"Voxel size = {BoxSize / args.grid:.4f} Mpc/h | grid = {args.grid}^3 | algo = {args.algo}")

    if args.algo == "kNN":
        mass_grid, seen = run_knn(args, BoxSize, Ngas)
    else:
        mass_grid, seen = run_mas(args, BoxSize)

    out = args.out or f"{args.root}/Mgas_{args.grid}_TNG300-1_z={redshift:.1f}.npy"
    np.save(out, mass_grid)
    print(f"Saved {out}")
    print(f"Total mass on grid = {mass_grid.sum():.6e} Msun/h")


if __name__ == "__main__":
    main()
