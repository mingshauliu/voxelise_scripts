"""Voxelization primitives: stacked deposit, kNN radii, voxel volume."""
import numpy as np
import camels_library as CL
import MAS_library as MASL
from voxelize import Voxelize


def ngp_stack(fields, pos, BoxSize, grid, rtol=5e-4, strict=True):
    """Pure NGP histogram deposit, no kernel smoothing.

    Same API as voxelize_stack but skips kNN radii / spherical-kernel deposit.
    Each particle dumped into a single cell (MASL.MA with scheme 'NGP', mass-
    weighted). Conserves sum exactly by construction.
    """
    out = {}
    for k, val in fields.items():
        g = np.zeros((grid, grid, grid), dtype=np.float32)
        MASL.MA(pos.astype(np.float32, copy=False), g, BoxSize, "NGP",
                W=val.astype(np.float32, copy=False))
        out[k] = g
        ds = np.sum(val, dtype=np.float64)
        gs = np.sum(g, dtype=np.float64)
        print(f"Sum      {k} = {ds:.6e}")
        print(f"Sum grid {k} = {gs:.6e}  [NGP]")
        if not np.isclose(ds, gs, rtol=rtol):
            diff = abs(ds - gs) / max(abs(ds), 1e-30)
            msg = f"[{k}] NGP relative difference: {diff:.3e}"
            if strict:
                raise RuntimeError(msg)
            print(f"WARNING: {msg}")
    return out


def voxelize_stack(fields, pos, R, BoxSize, Vvoxel, grid, rtol=5e-4, strict=True):
    """Deposit dict of extensive fields onto (grid,grid,grid) cube.

    fields  : {name: (N,) array of extensive quantity per particle}
    pos     : (N,3) positions in Mpc/h, in [0, BoxSize)
    R       : (N,) smoothing radii in Mpc/h
    BoxSize : float, Mpc/h
    Vvoxel  : float, (Mpc/h)^3
    grid    : int, voxels per side
    rtol    : conservation tolerance
    strict  : raise on conservation failure (else warn)
    Returns the same dict, with each value replaced by its (grid,grid,grid) field.
    """
    fields_npy = np.stack(list(fields.values()), axis=-1) / (4.0 * np.pi * R**3 / 3.0)[:, None]
    indices = {k: i for i, k in enumerate(fields.keys())}
    grid_fields = np.zeros((grid, grid, grid, len(fields)), dtype=np.float32)
    with Voxelize(use_gpu=False) as v:
        grid_fields = v(BoxSize, pos, R, fields_npy, grid_fields) * Vvoxel
    if grid_fields.ndim == 3:
        grid_fields = grid_fields[..., None]

    for k, val in fields.items():
        ds = np.sum(val, dtype=np.float64)
        gs = np.sum(grid_fields[..., indices[k]], dtype=np.float64)
        print(f"Sum      {k} = {ds:.6e}")
        print(f"Sum grid {k} = {gs:.6e}")
        if not np.isclose(ds, gs, rtol=rtol):
            diff = abs(ds - gs) / max(abs(ds), 1e-30)
            msg = f"[{k}] relative difference: {diff:.3e}"
            if strict:
                raise RuntimeError(msg)
            print(f"WARNING: {msg}")

    for k in fields:
        fields[k] = grid_fields[..., indices[k]]
    return fields


def compute_radii(pos, kNN_k, BoxSize, kNN_threads, verbose=True, eps=1e-6):
    return CL.KDTree_distance(
        pos, pos, kNN_k, BoxSize * (1.0 + eps), kNN_threads, verbose
    ).astype(np.float32)


def voxel_volume(BoxSize, grid):
    return BoxSize**3 / grid**3


def safe_divide(num, denom, floor=1e-10):
    """Mass-weighted ratio with zero-mass voxels floored."""
    d = denom.copy()
    if d.min() == 0:
        d[d == 0.0] = floor
    return num / d
