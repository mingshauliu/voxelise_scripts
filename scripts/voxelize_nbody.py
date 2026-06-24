#!/usr/bin/env python
"""N-body density (and velocity) voxelization. Replaces NbodyVcdm25.py and the Nbody block in create_3D_cubes_eagle.py."""
import argparse, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from voxlib import generate_nbody_grids, SIM_SPECS


def main():
    ap = argparse.ArgumentParser(description="Voxelize N-body DM mass (and velocity) onto grid.")
    ap.add_argument("--sim", required=True, choices=list(SIM_SPECS),
                    help="Use the *_DM sim entry (e.g. IllustrisTNG_DM) for N-body-only runs.")
    ap.add_argument("--suite", required=True, choices=["LH", "CV", "1P", "EX", "SB35"])
    ap.add_argument("--snapnum", type=int, required=True)
    ap.add_argument("--grid", type=int, default=128, choices=[128, 256, 512])
    ap.add_argument("--root", default="/mnt/ceph/users/camels/Sims")
    ap.add_argument("--root_out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--kNN_k", type=int, default=32)
    ap.add_argument("--kNN_threads", type=int, default=128)
    ap.add_argument("--no_velocity", action="store_true",
                    help="Skip mass-weighted velocity grid (only mass grid).")
    ap.add_argument("--no_skip_existing", action="store_true")
    ap.add_argument("--algo", default="kNN", choices=["kNN", "NGP"],
                    help="Deposit method. NGP = pure histogram (mass-weighted), no kernel smoothing.")
    args = ap.parse_args()

    generate_nbody_grids(
        root=args.root, root_out=args.root_out,
        sim=args.sim, suite=args.suite, snapnum=args.snapnum, grid=args.grid,
        kNN_k=args.kNN_k, kNN_threads=args.kNN_threads,
        start=args.start, end=args.end,
        do_velocity=not args.no_velocity,
        skip_existing=not args.no_skip_existing,
        algo=args.algo,
    )


if __name__ == "__main__":
    main()
