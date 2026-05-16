#!/usr/bin/env python
"""Stage TNG300-Dark snapshot positions into N_sub^3 subcube binary files.

Each output: float32 [N,3] positions in Mpc/h, raw binary (no header).
Subcube index i = ix*N_sub*N_sub + iy*N_sub + iz, where
(ix,iy,iz) = clip(pos // sub_size, 0, N_sub - 1).

Streaming write per chunk keeps memory bounded (~one chunk's positions in RAM).
"""
import os, sys, argparse, time
import numpy as np
import h5py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/home/mliu1/ceph/TNG300-DARK")
    ap.add_argument("--snapnum", type=int, default=99)
    ap.add_argument("--num_chunks", type=int, default=75)
    ap.add_argument("--out_dir", default="/mnt/home/mliu1/ceph/TNG300-DARK/subcube_stage")
    ap.add_argument("--N_sub", type=int, default=6)
    ap.add_argument("--sub_size", type=float, default=50.0, help="subcube side, Mpc/h")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for i in range(args.N_sub ** 3):
        open(f"{args.out_dir}/sub_{i:03d}.bin", "wb").close()

    t0 = time.time()
    total = 0
    for c in range(args.num_chunks):
        chunk = f"{args.root}/snap_{args.snapnum:03d}.{c}.hdf5"
        with h5py.File(chunk, "r") as f:
            pos = (f["PartType1/Coordinates"][:] / 1e3).astype(np.float32)
        ix = np.clip((pos[:, 0] / args.sub_size).astype(np.int32), 0, args.N_sub - 1)
        iy = np.clip((pos[:, 1] / args.sub_size).astype(np.int32), 0, args.N_sub - 1)
        iz = np.clip((pos[:, 2] / args.sub_size).astype(np.int32), 0, args.N_sub - 1)
        idx = ix * (args.N_sub * args.N_sub) + iy * args.N_sub + iz
        order = np.argsort(idx, kind="stable")
        idx_s = idx[order]
        pos_s = pos[order]
        change = np.concatenate(([0], np.where(np.diff(idx_s) != 0)[0] + 1, [len(idx_s)]))
        for a, b in zip(change[:-1], change[1:]):
            i = int(idx_s[a])
            with open(f"{args.out_dir}/sub_{i:03d}.bin", "ab") as fout:
                pos_s[a:b].tofile(fout)
        total += pos.shape[0]
        print(f"[chunk {c}] N={pos.shape[0]} cumulative={total} elapsed={time.time()-t0:.1f}s")

    sizes = np.array([os.path.getsize(f"{args.out_dir}/sub_{i:03d}.bin") // 12 for i in range(args.N_sub ** 3)])
    print(f"partitioned {sizes.sum()} particles | min/max per subcube: {sizes.min()}/{sizes.max()}")
    print(f"total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
