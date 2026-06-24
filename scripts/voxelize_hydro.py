#!/usr/bin/env python
"""Hydro voxelization for any supported sim. Replaces create_3D_cubes_*.py and IllustrisTNG50_{128,256}.py."""
import argparse, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from voxlib import generate_hydro_grids, SIM_SPECS


def main():
    ap = argparse.ArgumentParser(description="Voxelize hydro fields (Mgas/Mcdm/Mstar/Mtot/Vgas/Vcdm/Z/MgFe/B[/T]).")
    ap.add_argument("--sim", required=True, choices=list(SIM_SPECS),
                    help="Simulation name (also directory name on disk)")
    ap.add_argument("--suite", required=True, choices=["LH", "CV", "1P", "EX", "SB35"])
    ap.add_argument("--snapnum", type=int, required=True,
                    help="Snapshot number (e.g. 90 for z=0 in CAMELS).")
    ap.add_argument("--grid", type=int, default=128, choices=[128, 256, 512])
    ap.add_argument("--root", default="/mnt/ceph/users/camels/Sims")
    ap.add_argument("--root_out", required=True, help="Output root (per-sim subdir auto-created).")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--kNN_k", type=int, default=32)
    ap.add_argument("--kNN_threads", type=int, default=128)
    ap.add_argument("--MAS", default="NGP")
    ap.add_argument("--with_temperature", action="store_true",
                    help="Include T grid (only EAGLE has Temperatures dataset).")
    ap.add_argument("--mgas_only", action="store_true",
                    help="Deposit + save ONLY Mgas (skip cdm/stars/BH/metals/Mtot).")
    ap.add_argument("--no_skip_existing", action="store_true")
    ap.add_argument("--onep_prefix", default="",
                    help="Optional prefix for 1P ids (e.g. 'p' to get '1P_p1_0').")
    ap.add_argument("--algo", default="kNN", choices=["kNN", "NGP"],
                    help="Deposit method. NGP = pure mass-weighted histogram, no SPH smoothing.")
    args = ap.parse_args()

    generate_hydro_grids(
        root=args.root, root_out=args.root_out,
        sim=args.sim, suite=args.suite, snapnum=args.snapnum, grid=args.grid,
        kNN_k=args.kNN_k, kNN_threads=args.kNN_threads, MAS=args.MAS,
        start=args.start, end=args.end,
        want_temperature=args.with_temperature,
        skip_existing=not args.no_skip_existing,
        onep_prefix=args.onep_prefix,
        mgas_only=args.mgas_only,
        algo=args.algo,
    )


if __name__ == "__main__":
    main()
