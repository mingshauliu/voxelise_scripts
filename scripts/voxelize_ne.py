#!/usr/bin/env python
"""Electron density voxelization. Replaces EAGLE_ne.py / Magneticum_ne.py / IllustrisTNG50_ne.py."""
import argparse, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from voxlib import generate_ne_grids, SIM_SPECS


def main():
    ap = argparse.ArgumentParser(description="Voxelize electron density (ne) field.")
    ap.add_argument("--sim", required=True, choices=list(SIM_SPECS))
    ap.add_argument("--suite", required=True, choices=["LH", "CV", "1P", "EX", "SB35"])
    ap.add_argument("--snapnum", type=int, required=True)
    ap.add_argument("--grid", type=int, default=128, choices=[128, 256, 512])
    ap.add_argument("--root", default="/mnt/ceph/users/camels/Sims")
    ap.add_argument("--root_out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--kNN_k", type=int, default=32)
    ap.add_argument("--kNN_threads", type=int, default=128)
    ap.add_argument("--no_skip_existing", action="store_true")
    args = ap.parse_args()

    generate_ne_grids(
        root=args.root, root_out=args.root_out,
        sim=args.sim, suite=args.suite, snapnum=args.snapnum, grid=args.grid,
        kNN_k=args.kNN_k, kNN_threads=args.kNN_threads,
        start=args.start, end=args.end,
        skip_existing=not args.no_skip_existing,
    )


if __name__ == "__main__":
    main()
