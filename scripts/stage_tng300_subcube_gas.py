#!/usr/bin/env python
"""Stage TNG300-1 (hydro) gas particles into N_sub^3 subcube binary files.

Each output: float32 (N, 4) raw binary, columns [x, y, z, mass] in (Mpc/h, Msun/h).
"""
import os, sys, argparse, time
import numpy as np
import h5py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/home/mliu1/ceph/TNG300-FIELD")
    ap.add_argument("--snapnum", type=int, default=99)
    ap.add_argument("--num_chunks", type=int, default=600)
    ap.add_argument("--out_dir", default="/mnt/home/mliu1/ceph/TNG300-FIELD/subcube_stage_gas")
    ap.add_argument("--N_sub", type=int, default=6)
    ap.add_argument("--sub_size", type=float, default=50.0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for i in range(args.N_sub ** 3):
        open(f"{args.out_dir}/sub_{i:03d}.bin", "wb").close()

    t0 = time.time()
    total = 0
    for c in range(args.num_chunks):
        chunk = f"{args.root}/snap_{args.snapnum:03d}.{c}.hdf5"
        with h5py.File(chunk, "r") as f:
            if "PartType0" not in f or f["PartType0/Coordinates"].shape[0] == 0:
                continue
            pos = (f["PartType0/Coordinates"][:] / 1e3).astype(np.float32)
            mass = (f["PartType0/Masses"][:] * 1e10).astype(np.float32)
        N = pos.shape[0]
        block = np.empty((N, 4), dtype=np.float32)
        block[:, :3] = pos
        block[:, 3] = mass
        ix = np.clip((pos[:, 0] / args.sub_size).astype(np.int32), 0, args.N_sub - 1)
        iy = np.clip((pos[:, 1] / args.sub_size).astype(np.int32), 0, args.N_sub - 1)
        iz = np.clip((pos[:, 2] / args.sub_size).astype(np.int32), 0, args.N_sub - 1)
        idx = ix * (args.N_sub * args.N_sub) + iy * args.N_sub + iz
        order = np.argsort(idx, kind="stable")
        idx_s = idx[order]
        block_s = block[order]
        change = np.concatenate(([0], np.where(np.diff(idx_s) != 0)[0] + 1, [N]))
        for a, b in zip(change[:-1], change[1:]):
            i = int(idx_s[a])
            with open(f"{args.out_dir}/sub_{i:03d}.bin", "ab") as fout:
                block_s[a:b].tofile(fout)
        total += N
        if c % 50 == 0 or c == args.num_chunks - 1:
            print(f"[chunk {c}] N={N} cumulative={total} elapsed={time.time()-t0:.1f}s")

    sizes = np.array([os.path.getsize(f"{args.out_dir}/sub_{i:03d}.bin") // 16 for i in range(args.N_sub ** 3)])
    print(f"partitioned {sizes.sum()} gas particles | min/max per subcube: {sizes.min()}/{sizes.max()}")
    print(f"total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
