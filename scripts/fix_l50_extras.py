#!/usr/bin/env python
"""Re-voxelize IllustrisTNG_extras Mgas for SB35_{start..end-1}.

Original /mnt/home/mliu1/voxelise/IllustrisTNG50_128.py had a bug in
voxelize_stack: when only one field was passed, Voxelize returned a 3D
array (G,G,G); `grid_fields[..., 0]` then yielded a (G,G) slice instead
of an indexed field, producing wrongly-shaped output. voxelise_clean
core.py guards with `if grid_fields.ndim == 3: grid_fields[...,None]`.

Mgas only (Mcdm intentionally skipped — user scope reduction).
"""
import argparse, os, sys, traceback
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from voxlib.core import voxelize_stack, compute_radii, voxel_volume
from voxlib.specs import get_spec
from voxlib.readers import load_hydro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--snapnum", type=int, default=90)
    ap.add_argument("--grid", type=int, default=128)
    ap.add_argument("--root", default="/mnt/ceph/users/camels/Sims")
    ap.add_argument("--root_out", default="/mnt/home/mliu1/ceph/CAMELS-L50n512_128")
    ap.add_argument("--kNN_k", type=int, default=32)
    ap.add_argument("--kNN_threads", type=int, default=128)
    args = ap.parse_args()

    sim = "IllustrisTNG_extras"
    spec = get_spec(sim)
    out_dir = f"{args.root_out}/{sim}"
    os.makedirs(out_dir, exist_ok=True)

    for i in range(args.start, args.end):
        ii = f"SB35_{i}"
        print(f"\n{'#'*60}\n{sim} {args.snapnum} {ii} grid={args.grid}\n{'#'*60}")

        try:
            d = load_hydro(
                args.root, spec, "SB35", ii, args.snapnum,
                want_metals=False, want_B=False, want_stars=False, want_bh=False,
            )
        except FileNotFoundError as e:
            print(f"[SKIP] snapshot missing: {e}")
            continue
        except Exception as e:
            print(f"[ERROR] load {ii}: {e!r}")
            traceback.print_exc()
            continue

        BoxSize = d["BoxSize"]; redshift = d["redshift"]
        f_mgas = f"{out_dir}/Mgas_{args.grid}_{ii}_z={redshift:.1f}.npy"

        try:
            Vv = voxel_volume(BoxSize, args.grid)
            Rg = compute_radii(d["pos_g"], args.kNN_k, BoxSize, args.kNN_threads, True)
            fg = voxelize_stack({"Mgas": d["Mg"]}, d["pos_g"], Rg, BoxSize, Vv, args.grid)
            assert fg["Mgas"].shape == (args.grid,)*3, f"bad Mgas shape {fg['Mgas'].shape}"
            np.save(f_mgas, fg["Mgas"])
            print(f"saved {f_mgas}  shape={fg['Mgas'].shape}")
            del fg, Rg, d
        except Exception as e:
            print(f"[ERROR] voxelize {ii}: {e!r}")
            traceback.print_exc()
            continue


if __name__ == "__main__":
    main()
