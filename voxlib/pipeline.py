"""High-level drivers that loop realizations and produce gridded fields."""
import os
import numpy as np
import MAS_library as MASL

from .core import voxelize_stack, ngp_stack, compute_radii, voxel_volume, safe_divide
from .specs import get_spec
from .suites import enumerate_realizations, snapshot_path
from .readers import load_hydro, load_nbody, compute_electron_density


def _out_path(root_out, sim, field, grid, ii, redshift):
    return f"{root_out}/{sim}/{field}_{grid}_{ii}_z={redshift:.1f}.npy"


def _ensure_outdir(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _print_banner(sim, snapnum, ii, grid, suffix=""):
    bar = "#" * 50
    print(f"\n{bar}\n{sim} {snapnum} {ii} grid={grid} {suffix}\n{bar}\n")


# ---------------------------------------------------------------------------
def generate_hydro_grids(root, root_out, sim, suite, snapnum, grid,
                          kNN_k=32, kNN_threads=128, MAS="NGP",
                          start=0, end=None, verbose=True,
                          want_temperature=False, skip_existing=True,
                          onep_prefix="", mgas_only=False, algo="kNN"):
    """Hydro: deposit Mgas, Mcdm, Mstar, Mtot + mass-weighted Vgas, Vcdm, Z, B, MgFe, T.

    mgas_only=True -> deposit + save ONLY Mgas (gas radii + gas deposit). Skips the
    cdm kNN, stars/BH/metals load, and the Mtot conservation cross-check. Use for
    runs that only need the gas-mass field (e.g. the upscaling L50-CV band)."""
    spec = get_spec(sim)
    ids = enumerate_realizations(suite, start=start, end=end, onep_prefix=onep_prefix)

    for ii in ids:
        _print_banner(sim, snapnum, ii, grid, "[Mgas-only]" if mgas_only else "")

        try:
            d = load_hydro(root, spec, suite, ii, snapnum,
                           want_metals=not mgas_only, want_B=not mgas_only,
                           want_stars=not mgas_only, want_bh=not mgas_only,
                           want_temperature=want_temperature)
        except FileNotFoundError as e:
            print(f"Snapshot not found: {e}; skip")
            continue

        BoxSize = d["BoxSize"]; redshift = d["redshift"]; Ntot = d["Ntot"]

        if mgas_only:
            fout_mgas = _out_path(root_out, sim, "Mgas", grid, ii, redshift)
            _ensure_outdir(fout_mgas)
            if skip_existing and os.path.exists(fout_mgas):
                print(f"Already done: {fout_mgas}")
                continue
            if algo == "NGP":
                fg = ngp_stack({"Mgas": d["Mg"]}, d["pos_g"], BoxSize, grid)
            else:
                Rg = compute_radii(d["pos_g"], kNN_k, BoxSize, kNN_threads, verbose)
                Vv = voxel_volume(BoxSize, grid)
                fg = voxelize_stack({"Mgas": d["Mg"]}, d["pos_g"], Rg, BoxSize, Vv, grid)
            np.save(fout_mgas, fg["Mgas"])
            print(f"saved {fout_mgas}  sum={np.sum(fg['Mgas']):.6e}  [{algo}]")
            continue

        ftypes = ["Mgas", "Mcdm", "Mstar", "Mtot", "Vgas", "Vcdm", "Z", "MgFe"]
        if spec.has_B and d["B"] is not None: ftypes.append("B")
        if want_temperature and d["T"] is not None: ftypes.append("T")
        fout = {s: _out_path(root_out, sim, s, grid, ii, redshift) for s in ftypes}
        for p in fout.values():
            _ensure_outdir(p)

        if skip_existing and os.path.exists(fout["Mtot"]):
            print(f"Already done: {fout['Mtot']}")
            continue

        if algo == "NGP":
            print("algo=NGP, skipping kNN radii")
        else:
            Rg = compute_radii(d["pos_g"], kNN_k, BoxSize, kNN_threads, verbose)
            Rc = compute_radii(d["pos_c"], kNN_k, BoxSize, kNN_threads, verbose)
            Vv = voxel_volume(BoxSize, grid)
            print("radii done")

        # ---- gas ----
        fields_g = {
            "Mgas":     d["Mg"],
            "MgasVgas": d["Mg"] * d["vel_g"],
            "MgasZ":    d["Mg"] * d["Z"] if d["Z"] is not None else None,
            "Mg_metal": d["Mmg"],
            "Fe":       d["Mfe"],
        }
        if spec.has_B and d["B"] is not None:
            fields_g["MgasB"] = d["Mg"] * d["B"]
        if want_temperature and d["T"] is not None:
            fields_g["MgasT"] = d["Mg"] * d["T"]
        fields_g = {k: v for k, v in fields_g.items() if v is not None}

        if algo == "NGP":
            fields_g = ngp_stack(fields_g, d["pos_g"], BoxSize, grid)
        else:
            fields_g = voxelize_stack(fields_g, d["pos_g"], Rg, BoxSize, Vv, grid)

        np.save(fout["Mgas"], fields_g["Mgas"])
        np.save(fout["Vgas"], safe_divide(fields_g["MgasVgas"], fields_g["Mgas"]))
        if "MgasZ" in fields_g:
            np.save(fout["Z"], safe_divide(fields_g["MgasZ"], fields_g["Mgas"]))
        if "MgasB" in fields_g:
            np.save(fout["B"], safe_divide(fields_g["MgasB"], fields_g["Mgas"]))
        if "MgasT" in fields_g:
            np.save(fout["T"], safe_divide(fields_g["MgasT"], fields_g["Mgas"]))
        np.save(fout["MgFe"], safe_divide(fields_g["Mg_metal"], fields_g["Fe"]))

        # ---- dark matter ----
        fields_c = {"Mcdm": d["Mc"], "McdmVcdm": d["Mc"] * d["vel_c"]}
        if algo == "NGP":
            fields_c = ngp_stack(fields_c, d["pos_c"], BoxSize, grid)
        else:
            fields_c = voxelize_stack(fields_c, d["pos_c"], Rc, BoxSize, Vv, grid)
        np.save(fout["Mcdm"], fields_c["Mcdm"])
        np.save(fout["Vcdm"], safe_divide(fields_c["McdmVcdm"], fields_c["Mcdm"]))

        # ---- stars + BH (NGP) ----
        grid_sw = np.zeros((grid, grid, grid), dtype=np.float32)
        if d["pos_sw"] is not None:
            MASL.MA(d["pos_sw"], grid_sw, BoxSize, MAS, W=d["Msw"])
        np.save(fout["Mstar"], grid_sw)

        grid_bh = np.zeros((grid, grid, grid), dtype=np.float32)
        if d["pos_bh"] is not None and Ntot[5] > 0:
            MASL.MA(d["pos_bh"], grid_bh, BoxSize, MAS, W=d["Mbh"])

        # ---- Mtot conservation ----
        direct = np.sum(d["Mg"], dtype=np.float64) + np.sum(d["Mc"], dtype=np.float64)
        if d["Msw"] is not None:
            direct += np.sum(d["Msw"], dtype=np.float64)
        if d["Mbh"] is not None and Ntot[5] > 0:
            direct += np.sum(d["Mbh"], dtype=np.float64)
        grid_total = (np.sum(fields_g["Mgas"], dtype=np.float64)
                      + np.sum(fields_c["Mcdm"], dtype=np.float64)
                      + np.sum(grid_sw, dtype=np.float64)
                      + np.sum(grid_bh, dtype=np.float64))
        print(f"Sum Mtot      = {direct:.6e}")
        print(f"Sum grid Mtot = {grid_total:.6e}")
        if not np.isclose(direct, grid_total, rtol=5e-4):
            raise RuntimeError("Mtot mismatch")
        np.save(fout["Mtot"], fields_g["Mgas"] + fields_c["Mcdm"] + grid_sw + grid_bh)


# ---------------------------------------------------------------------------
def generate_ne_grids(root, root_out, sim, suite, snapnum, grid,
                       kNN_k=32, kNN_threads=128,
                       start=0, end=None, verbose=True, skip_existing=True):
    """Electron density only. Strategy depends on sim spec (CL or EAGLE)."""
    spec = get_spec(sim)
    ids = enumerate_realizations(suite, start=start, end=end)

    for ii in ids:
        _print_banner(sim, snapnum, ii, grid, "[ne]")

        first = snapshot_path(root, spec, suite, ii, snapnum, chunk=0 if spec.chunked else 0)
        if not os.path.exists(first):
            print(f"missing snapshot: {first}; skip")
            continue

        d = load_hydro(root, spec, suite, ii, snapnum,
                       want_metals=False, want_B=False,
                       want_stars=False, want_bh=False)
        BoxSize, redshift = d["BoxSize"], d["redshift"]
        fout = _out_path(root_out, sim, "ne", grid, ii, redshift)
        _ensure_outdir(fout)
        if skip_existing and os.path.exists(fout):
            print(f"exists: {fout}; skip")
            continue

        ne_density = compute_electron_density(
            spec, d["snapshot_path"], d["h"], redshift,
            num_chunks=spec.num_chunks if spec.chunked else 1,
        )
        if ne_density.shape[0] != d["pos_g"].shape[0]:
            raise RuntimeError(f"ne size {ne_density.shape[0]} != Ngas {d['pos_g'].shape[0]}")

        ne = ne_density * d["Vol_g"]
        bad = ~np.isfinite(ne)
        if bad.any():
            print(f"non-finite ne replaced: {bad.sum()}")
            ne[bad] = 0.0

        Rg = compute_radii(d["pos_g"], kNN_k, BoxSize, kNN_threads, verbose, eps=1e-8)
        Vv = voxel_volume(BoxSize, grid)

        fields = voxelize_stack({"ne": ne}, d["pos_g"], Rg, BoxSize, Vv, grid, strict=False)
        np.save(fout, fields["ne"])
        print(f"saved {fout}  range=[{fields['ne'].min():.3e},{fields['ne'].max():.3e}]")


# ---------------------------------------------------------------------------
def generate_nbody_grids(root, root_out, sim, suite, snapnum, grid,
                          kNN_k=32, kNN_threads=128,
                          start=0, end=None, verbose=True,
                          do_velocity=True, skip_existing=True, algo="kNN"):
    """N-body DM density (and optional velocity) grids."""
    spec = get_spec(sim)
    ids = enumerate_realizations(suite, start=start, end=end)

    for ii in ids:
        _print_banner(sim, snapnum, ii, grid, "[nbody]")
        try:
            d = load_nbody(root, spec, suite, ii, snapnum)
        except FileNotFoundError as e:
            print(f"Snapshot not found: {e}; skip")
            continue
        BoxSize, redshift = d["BoxSize"], d["redshift"]

        fout_mass = _out_path(root_out, spec.name, "Nbody", grid, ii, redshift)
        fout_vel = _out_path(root_out, spec.name, "NbodyVel", grid, ii, redshift)
        _ensure_outdir(fout_mass)
        if skip_existing and os.path.exists(fout_mass) and (not do_velocity or os.path.exists(fout_vel)):
            print(f"exists: {fout_mass}; skip")
            continue

        try:
            fields = {"Mcdm": d["Mc"]}
            if do_velocity:
                fields["McdmVcdm"] = d["Mc"] * d["vel_c"]
            if algo == "NGP":
                fields = ngp_stack(fields, d["pos_c"], BoxSize, grid, strict=False)
            else:
                Rc = compute_radii(d["pos_c"], kNN_k, BoxSize, kNN_threads, verbose, eps=1e-8)
                Vv = voxel_volume(BoxSize, grid)
                fields = voxelize_stack(fields, d["pos_c"], Rc, BoxSize, Vv, grid, strict=False)
            np.save(fout_mass, fields["Mcdm"])
            if do_velocity:
                np.save(fout_vel, safe_divide(fields["McdmVcdm"], fields["Mcdm"]))
                print(f"saved {fout_mass} and {fout_vel}")
            else:
                print(f"saved {fout_mass}")
        except Exception as e:
            print(f"[ERROR] {ii} failed: {e!r}; skipping")
            import traceback; traceback.print_exc()
            continue
