# voxelise_clean

Modular voxelization pipeline for CAMELS hydro/N-body snapshots. Replaces ad-hoc scripts in `/mnt/home/mliu1/voxelise/`.

## Layout

```
voxlib/
  core.py      voxelize_stack, compute_radii, voxel_volume, safe_divide
  specs.py     SimSpec dataclass + SIM_SPECS registry (one entry per sim)
  suites.py    enumerate_realizations, snapshot_path
  readers.py   load_hydro (single + 16-chunk), load_nbody, compute_electron_density
  pipeline.py  generate_hydro_grids, generate_ne_grids, generate_nbody_grids
scripts/
  voxelize_hydro.py
  voxelize_ne.py
  voxelize_nbody.py
slurm/
  voxelize.sh        # dispatches hydro | ne | nbody
```

## Supported sims (SIM_SPECS keys)

| sim                      | box     | snap layout       | ne strategy |
|--------------------------|---------|-------------------|-------------|
| `IllustrisTNG`           | L25n256 | single file       | CL          |
| `IllustrisTNG_DM`        | L25n256 | single file (DM)  | n/a         |
| `Magneticum`             | L25n256 | single file       | CL          |
| `Swift-EAGLE`            | L25n256 | single file       | EAGLE dset  |
| `IllustrisTNG_extras`    | L50n512 | 16 chunks (`snap_`)| CL per chunk|
| `IllustrisTNG_L50`       | L50n512 | 16 chunks (`snapshot_`)| CL per chunk|
| `IllustrisTNG_DM_L50`    | L50n512 | single file (DM)  | n/a         |

Add new sim: append `SimSpec(...)` to `voxlib/specs.py:SIM_SPECS`. No reader/pipeline changes needed unless new physics.

**L50n512 gas chunk naming**: `IllustrisTNG_extras` uses `snap_090.{c}.hdf5`;
`IllustrisTNG_L50` (CV/LH gas under the `IllustrisTNG` disk dir) uses
`snapshot_090.{c}.hdf5`. Both `snapdir_090/`, 16 chunks. Hydro output dir = the
`--sim` KEY (so `IllustrisTNG_L50` gas → `IllustrisTNG_L50/`), but Nbody output dir =
`spec.name` (`generate_nbody_grids` uses `spec.name`, NOT the key), so
`IllustrisTNG_DM_L50` Nbody → `IllustrisTNG_DM/` (name="IllustrisTNG_DM").

## Supported suites

`LH` (0..1000), `CV` (0..27), `1P` (6 params × 11 suffixes `n5..n1,0..5`), `EX` (0..4), `SB35` (0..1024). Pass `--start/--end` to slice LH/CV/SB35. EAGLE `1P_p<i>_<s>` layout: pass `--onep_prefix p`.

## Snapshot path convention

`{root}/{sim}/{box_label}/{suite}/{ii}/{snap_template}` for single file.
Chunked: `{root}/{sim}/L50n512/{suite}/{ii}/snapdir_{snapnum:03d}/snap_{snapnum:03d}.{c}.hdf5` for c in 0..15.

Default `--root /mnt/ceph/users/camels/Sims`.

## Output

`{root_out}/{sim}/{field}_{grid}_{ii}_z={z:.1f}.npy`

Hydro fields: `Mgas Mcdm Mstar Mtot Vgas Vcdm Z MgFe` plus `B` (TNG only) plus optional `T` (`--with_temperature`, EAGLE only).
ne field: `ne`. Nbody fields: `Nbody`, `NbodyVel`.

## Snapshot numbers (z reference)

- L25n256 TNG/EAGLE/Magneticum: `90→z=0, 80→0.27, 70→0.61, 60→1.05, 50→1.60`
- alt set: `33→0, 24→0.5, 18→1.0, 14→1.5, 10→2.0`
- EAGLE alt: `90→0, 72→0.5, 60→1.0, 52→1.5, 44→2.0`

## CLI usage

### hydro

```
python scripts/voxelize_hydro.py \
    --sim IllustrisTNG --suite LH --snapnum 90 --grid 128 \
    --root_out /mnt/home/mliu1/ceph/CAMELS-L25n256 \
    --start 0 --end 1000
```

L50n512 SB35:

```
python scripts/voxelize_hydro.py \
    --sim IllustrisTNG_extras --suite SB35 --snapnum 90 --grid 128 \
    --root_out /mnt/home/mliu1/ceph/CAMELS-L50n512_128 \
    --start 0 --end 1024
```

EAGLE 1P with `p` prefix + temperature:

```
python scripts/voxelize_hydro.py \
    --sim Swift-EAGLE --suite 1P --snapnum 90 --grid 128 \
    --root_out /mnt/home/mliu1/ceph/CAMELS-L25n256 \
    --onep_prefix p --with_temperature
```

### ne

```
python scripts/voxelize_ne.py \
    --sim Magneticum --suite LH --snapnum 90 --grid 128 \
    --root_out /mnt/home/mliu1/CAMELS-L25n256 \
    --start 0 --end 53
```

### nbody

```
python scripts/voxelize_nbody.py \
    --sim IllustrisTNG_DM --suite LH --snapnum 90 --grid 128 \
    --root_out /mnt/home/mliu1/ceph/CAMELS-L25n256 \
    --start 0 --end 1000
```

## SLURM

```
sbatch --job-name=TNG50_128 slurm/voxelize.sh hydro \
    --sim IllustrisTNG_extras --suite SB35 --snapnum 90 --grid 128 \
    --root_out /mnt/home/mliu1/ceph/CAMELS-L50n512_128
```

Wrapper dispatches via `$1` ∈ `{hydro,ne,nbody}`. Defaults: 128 CPU, 200G mem, 2 days. Bump `--cpus-per-task` to 256 for ne / large grids.

## Unit conventions (post-load)

After `load_hydro`/`load_nbody` everything normalized:

| quantity | unit |
|----------|------|
| pos      | Mpc/h |
| BoxSize  | Mpc/h |
| mass     | Msun/h |
| density  | (Msun/h)/(Mpc/h)^3 |
| velocity | peculiar km/s (already /(1+z)) |
| B        | Gauss |
| ne (CL)  | h^2/cm^3 |
| ne (EAGLE)| cm^-3 |
| Vol_g    | (Mpc/h)^3 = Mg/rho_g |

`voxelize_stack` requires extensive quantities (sum-over-particle = sum-over-grid). Mass-weighted fields stored as `M*X`, divided by `M` post-deposit via `safe_divide` (zero voxels floored to 1e-10).

## Per-sim quirks (handled by SimSpec)

- TNG/Magneticum coords kpc/h → `/1e3`. EAGLE comoving Mpc → `*h`.
- TNG/Mag h via `Header/HubbleParam`. EAGLE via `Parameters/Cosmology:h`.
- TNG/Mag mass `*1e10`. EAGLE mass `*h*1e10`.
- TNG/Mag density `*1e19`. EAGLE density `*1e10/h^2`, dataset `Densities` (s).
- Metals: TNG `GFM_Metals[6,8]`, Mag `Metallicity[6,10]`, EAGLE `SmoothedElementMassFractions[6,8]`.
- B field only TNG (`PartType0/MagneticField * 2.6e-6 * h / (1+z)^2`).
- Stars: TNG splits stars/winds via `GFM_StellarFormationTime>0`. EAGLE/Mag treat all PartType4 as stars.
- BH: TNG `Masses`, EAGLE `SubgridMasses`.
- DM: TNG/Mag uniform `MassTable[1]`. EAGLE has `PartType1/Masses`.

## Conservation check

`voxelize_stack` asserts `sum(field) ≈ sum(grid_field)` to `rtol=5e-4`. Hydro pipeline raises on fail; ne pipeline warns (`strict=False`) since CL ne can have NaN/Inf in dense regions.

`Mtot` cross-check: `Mg + Mc + Msw + Mbh` direct vs `Mgas + Mcdm + Mstar_grid + Mbh_grid` post-deposit. Mismatch → `RuntimeError`.

## Skip-existing behavior

Default skip if `Mtot` (hydro) / `ne` (ne) / `Nbody` (nbody) already on disk. Override with `--no_skip_existing`.

## Adding new sim

1. Inspect snapshot HDF5 → identify h, BoxSize unit, density factor, metals layout, B presence.
2. Add `SimSpec(...)` to `voxlib/specs.py:SIM_SPECS`.
3. If layout chunked: set `chunked=True, num_chunks=N, snap_subdir='snapdir_{snapnum:03d}'`, snap_template uses `{chunk}`.
4. Test on one realization before batch: `--start 0 --end 1`.

## Adding new field

Edit `voxlib/pipeline.py:generate_hydro_grids`. Append to `fields_g` (extensive) before `voxelize_stack`. For mass-weighted output, divide by `Mgas` via `safe_divide` and add to `ftypes`/`fout`.

## Validation against legacy

Before mass batch, run one realization and `np.allclose` against output from `/mnt/home/mliu1/voxelise/<old_script>.py`. Differences likely from:
- Different floor values (Magneticum metals: `+1e-10` vs original `+8e-10` for Z) — check `metals_floor` in SimSpec.
- 1P suffix list differs from original (now uniform 11 suffixes; original Mag/EAGLE used 11, EAGLE_p variant used 5). Pass custom enumerate args if needed.

## Dependencies

- `camels_library` (CL.KDTree_distance, CL.electron_density)
- `MAS_library` (MASL.MA for stars/BH NGP)
- `voxelize` (Voxelize spherical-kernel deposit)
- `h5py`, `numpy`

Activate env: `source /mnt/home/mliu1/env/bin/activate` (Python 3.11).

## IllustrisTNG L50n512 CV suite (2026-06-18) — for upscaling L300 validation

27 fixed-cosmology realizations (CV_0..26), 128³, z=0 (snap 090) → the L50
cosmic-variance reference band for the upscaling L300 crop validation
([[../latent_pipeline]] sibling `../upscaling/analyze_l50_crops.py`).

- Inputs: `/mnt/home/camels/ceph/Sims/{IllustrisTNG_DM,IllustrisTNG}/L50n512/CV/CV_i`
  (gas = 16-chunk `snapdir_090/snapshot_090.{c}.hdf5`; DM = single `snap_090.hdf5`).
  Header-verified: HubbleParam 0.6711, BoxSize 50000 kpc/h→50 Mpc/h, z=0, DM 512³.
- Specs added: `IllustrisTNG_L50` (gas), `IllustrisTNG_DM_L50` (nbody, pre-existing).
- Outputs (consistent w/ upscaling `CAMELS-L50n512_128`, same `{field}_{grid}_{ii}_z` naming).
  ONLY Nbody + Mgas (nbody `--no_velocity`, gas `--mgas_only`):
  - `…/CAMELS-L50n512_128/IllustrisTNG_DM/Nbody_128_CV_i_z=0.0.npy`  (dir = spec.name)
  - `…/CAMELS-L50n512_128/IllustrisTNG_L50/Mgas_128_CV_i_z=0.0.npy`  (dir = --sim key)
- Submit (USER, FI policy): `sbatch slurm/voxelize_cv_l50.sh` (array 0-26, 128 CPU/200G/1d each).
  skip-existing ON. Path wiring + headers validated; heavy deposit not run locally.
- **Downstream** (not done): stack the 27 CV Mgas → apply the SAME log transform as the
  synth/training Grids_Mgas, then overlay as the CV band in `analyze_l50_crops.py`
  (npz already reserves the slot). Mgas raw = physical Msun/h; synth is log space.

## Active state (2026-05-16)

### IllustrisTNG_extras Mgas re-voxelize fix

Bug in legacy `/mnt/home/mliu1/voxelise/IllustrisTNG50_128.py:voxelize_stack`: single-field deposit returned 3D array from `Voxelize`; `grid_fields[...,0]` then sliced last axis → `(128,128)` instead of `(128,128,128)`. voxlib/core.py:25-26 guards against it.

**Cleanup done:** deleted 1751 bad files in `/mnt/home/mliu1/ceph/CAMELS-L50n512_128/IllustrisTNG_extras/`:
- 876 Mcdm `SB35_148..1023`
- 875 Mgas `SB35_149..1023`

Remaining good: Mcdm `SB35_0..147` (148), Mgas `SB35_0..148` (149). IllustrisTNG_DM dir untouched, all 1024 Nbody files good.

**Running job:** `6413771` array `0-15` (Mgas only, 875 IDs, PER=55).

| task | SB35 range |
|------|------------|
| 0  | 149..203 |
| 1  | 204..258 |
| 2  | 259..313 |
| 3  | 314..368 |
| 4  | 369..423 |
| 5  | 424..478 |
| 6  | 479..533 |
| 7  | 534..588 |
| 8  | 589..643 |
| 9  | 644..698 |
| 10 | 699..753 |
| 11 | 754..808 |
| 12 | 809..863 |
| 13 | 864..918 |
| 14 | 919..973 |
| 15 | 974..1023 (50) |

Driver: [scripts/fix_l50_extras.py](scripts/fix_l50_extras.py). Slurm: [slurm/fix_l50_extras.sh](slurm/fix_l50_extras.sh).

**TODO after job:** Mcdm `SB35_148..1023` still missing (deferred per user). Re-run with Mcdm-only driver when requested.

## Legacy file mapping

| old | new |
|-----|-----|
| `create_3D_cubes_tng.py`, `create_3D_cubes_eagle.py`, `create_3D_cubes_mag.py`, `create_3D_cubes_tng_50.py` | `voxelize_hydro.py --sim {IllustrisTNG,Swift-EAGLE,Magneticum}` |
| `IllustrisTNG50_{128,256,1P}.py` | `voxelize_hydro.py --sim IllustrisTNG_extras --grid {128,256}` |
| `EAGLE_ne.py`, `Magneticum_ne.py`, `IllustrisTNG50_ne.py` | `voxelize_ne.py --sim ...` |
| `NbodyVcdm25.py` + Nbody block in `create_3D_cubes_eagle.py` | `voxelize_nbody.py --sim *_DM` |
| `create_single_sample_tng.py` | `voxelize_hydro.py --sim IllustrisTNG --suite LH --start N --end N+1` |
| 10 `.sh` files | `slurm/voxelize.sh {hydro,ne,nbody} ...` |
