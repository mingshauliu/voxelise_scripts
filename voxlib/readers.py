"""Spec-driven snapshot readers. One function reads any sim, single-file or chunked."""
import os
import numpy as np
import h5py
import camels_library as CL

from .specs import SimSpec
from .suites import snapshot_path


def _read_header(f, spec: SimSpec):
    grp, attr = spec.h_path
    h = float(f[grp].attrs[attr]) if grp == "Parameters" else f[grp].attrs[attr]
    h = float(h)
    box_raw = f["Header"].attrs["BoxSize"]
    if spec.box_idx is not None:
        box_raw = box_raw[spec.box_idx]
    if spec.box_in_kpc_h:
        BoxSize = float(box_raw) / 1e3            # TNG / Magneticum
    else:
        BoxSize = float(box_raw) * h              # EAGLE comoving Mpc -> Mpc/h
    z = f["Header"].attrs["Redshift"]
    redshift = float(z[spec.redshift_idx]) if spec.redshift_idx is not None else float(z)
    Masses = f["Header"].attrs["MassTable"][:] * 1e10
    try:
        Ntot = f["Header"].attrs["NumPart_Total"]
    except KeyError:
        Ntot = f["Header"].attrs["NumPart_ThisFile"]
    return h, BoxSize, redshift, Masses, Ntot


def _scale_pos(arr, spec, h):
    arr = np.asarray(arr, dtype=np.float32)
    return arr / 1e3 if spec.coords_in_kpc_h else arr * h


def _scale_mass(arr, spec, h):
    return arr * (h * 1e10) if spec.masses_h_factor else arr * 1e10


def _scale_density(arr, spec, h):
    if spec.density_h_inverse_sq:
        return arr * spec.density_factor / h**2     # EAGLE
    return arr * spec.density_factor                # TNG/Mag: 1e19


def _read_metals(f, spec, Mg_arr):
    """Returns (Z, Mmg, Mfe), all per-particle arrays. Mmg/Mfe are masses (Msun/h)."""
    if spec.metallicity_is_array:                   # Magneticum: Metallicity[:,0]
        Z = f[spec.metallicity_dset][:, 0] + spec.metals_floor
    else:
        Z = f[spec.metallicity_dset][:]
        if spec.metals_floor > 0:
            Z = Z + spec.metals_floor
    metals = f[spec.metals_dset]
    if spec.metals_are_mass:                        # ('Mass of Metals' style)
        Mmg = metals[:, spec.mg_idx] * 1e10
        Mfe = metals[:, spec.fe_idx] * 1e10
    else:
        Mmg = (metals[:, spec.mg_idx] + spec.metals_floor) * Mg_arr
        Mfe = (metals[:, spec.fe_idx] + spec.metals_floor) * Mg_arr
    return Z, Mmg, Mfe


def _read_magnetic(f, spec, h, redshift):
    if not spec.has_B or "PartType0/MagneticField" not in f:
        return None
    Bvec = f["PartType0/MagneticField"][:] * 2.6e-6 * h / (1.0 + redshift) ** 2
    return np.sqrt(Bvec[:, 0]**2 + Bvec[:, 1]**2 + Bvec[:, 2]**2)


def _read_stars(f, spec, h):
    if "PartType4" not in f or f["PartType4/Coordinates"].shape[0] == 0:
        return None, None, None, None
    pos_sw = _scale_pos(f["PartType4/Coordinates"][:], spec, h) if not spec.stars_in_kpc_h \
        else f["PartType4/Coordinates"][:].astype(np.float32) / 1e3
    Msw = _scale_mass(f["PartType4/Masses"][:], spec, h)
    if spec.stars_have_age:
        age = f["PartType4/GFM_StellarFormationTime"][:]
        sel = age > 0
        return pos_sw, Msw, pos_sw[sel], Msw[sel]
    return pos_sw, Msw, pos_sw, Msw


def _read_bh(f, spec, h):
    if "PartType5" not in f or f["PartType5/Coordinates"].shape[0] == 0:
        return None, None
    pos_bh = _scale_pos(f["PartType5/Coordinates"][:], spec, h)
    if spec.bh_mass_dset in f["PartType5"]:
        Mbh = _scale_mass(f["PartType5/" + spec.bh_mass_dset][:], spec, h)
    else:
        Mbh = _scale_mass(f["PartType5/Masses"][:], spec, h)
    return pos_bh, Mbh


def _read_dm(f, spec, h, Masses):
    pos_c = _scale_pos(f["PartType1/Coordinates"][:], spec, h)
    if spec.dm_uniform_mass or "PartType1/Masses" not in f:
        Mc = np.ones(pos_c.shape[0], dtype=np.float32) * Masses[1]
    else:
        Mc = _scale_mass(f["PartType1/Masses"][:], spec, h)
    vel_c = f["PartType1/Velocities"][:].astype(np.float32)
    return pos_c, Mc, vel_c


def _read_gas(f, spec, h):
    pos_g = _scale_pos(f["PartType0/Coordinates"][:], spec, h)
    Mg = _scale_mass(f["PartType0/Masses"][:], spec, h)
    rho_g = _scale_density(f[f"PartType0/{spec.density_dset}"][:], spec, h)
    vel_g = f["PartType0/Velocities"][:].astype(np.float32)
    return pos_g, Mg, rho_g, vel_g


def load_hydro(root: str, spec: SimSpec, suite: str, ii: str, snapnum: int,
               want_metals=True, want_B=True, want_stars=True, want_bh=True,
               want_temperature=False) -> dict:
    """Load hydro particle data, transparent over single-file or 16-chunk snapshots.

    Returns a dict with peculiar velocities (already /(1+z)), magnitudes computed,
    and Vol_g = Mg/rho_g pre-computed. Coordinate / mass / density units normalized.
    """
    if not spec.chunked:
        path = snapshot_path(root, spec, suite, ii, snapnum)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with h5py.File(path, "r") as f:
            h, BoxSize, redshift, Masses, Ntot = _read_header(f, spec)
            pos_g, Mg, rho_g, vel_g = _read_gas(f, spec, h)
            pos_c, Mc, vel_c = _read_dm(f, spec, h, Masses)
            Z = Mmg = Mfe = None
            if want_metals:
                Z, Mmg, Mfe = _read_metals(f, spec, Mg)
            B = _read_magnetic(f, spec, h, redshift) if want_B else None
            pos_sw = Msw = pos_s = Ms = None
            if want_stars:
                pos_sw, Msw, pos_s, Ms = _read_stars(f, spec, h)
            pos_bh = Mbh = None
            if want_bh:
                pos_bh, Mbh = _read_bh(f, spec, h)
            T = f["PartType0/Temperatures"][:] if (want_temperature and "PartType0/Temperatures" in f) else None
        # snapshot path retained for downstream CL.* calls
        snap_for_CL = path
    else:
        # 16-chunk read; concatenate across chunks
        first = snapshot_path(root, spec, suite, ii, snapnum, chunk=0)
        if not os.path.exists(first):
            raise FileNotFoundError(first)
        with h5py.File(first, "r") as f:
            h, BoxSize, redshift, Masses, Ntot = _read_header(f, spec)

        agg = {k: [] for k in ["pos_g", "Mg", "rho_g", "vel_g",
                                "Z", "Mmg", "Mfe", "B",
                                "pos_c", "Mc", "vel_c",
                                "pos_sw", "Msw", "Age",
                                "pos_bh", "Mbh"]}
        for c in range(spec.num_chunks):
            path = snapshot_path(root, spec, suite, ii, snapnum, chunk=c)
            if not os.path.exists(path):
                print(f"[chunk {c}] missing, skipping")
                continue
            with h5py.File(path, "r") as f:
                if "PartType0" in f and f["PartType0/Coordinates"].shape[0] > 0:
                    pg, mg, rg, vg = _read_gas(f, spec, h)
                    agg["pos_g"].append(pg); agg["Mg"].append(mg); agg["rho_g"].append(rg); agg["vel_g"].append(vg)
                    if want_metals:
                        zz, mmg, mfe = _read_metals(f, spec, mg)
                        agg["Z"].append(zz); agg["Mmg"].append(mmg); agg["Mfe"].append(mfe)
                    if want_B:
                        bb = _read_magnetic(f, spec, h, redshift)
                        if bb is not None:
                            agg["B"].append(bb)
                if "PartType1" in f and f["PartType1/Coordinates"].shape[0] > 0:
                    pc, mc, vc = _read_dm(f, spec, h, Masses)
                    agg["pos_c"].append(pc); agg["Mc"].append(mc); agg["vel_c"].append(vc)
                if want_stars and "PartType4" in f and f["PartType4/Coordinates"].shape[0] > 0:
                    psw, msw, _, _ = _read_stars(f, spec, h)  # split stars/winds after concat
                    agg["pos_sw"].append(psw); agg["Msw"].append(msw)
                    if spec.stars_have_age:
                        agg["Age"].append(f["PartType4/GFM_StellarFormationTime"][:])
                if want_bh and "PartType5" in f and f["PartType5/Coordinates"].shape[0] > 0:
                    pbh, mbh = _read_bh(f, spec, h)
                    agg["pos_bh"].append(pbh); agg["Mbh"].append(mbh)

        def _cat(lst, dtype=None):
            if not lst:
                return None
            arr = np.concatenate(lst, axis=0)
            return arr.astype(dtype) if dtype else arr

        pos_g = _cat(agg["pos_g"], np.float32); Mg = _cat(agg["Mg"]); rho_g = _cat(agg["rho_g"])
        vel_g = _cat(agg["vel_g"], np.float32)
        Z   = _cat(agg["Z"]) if want_metals else None
        Mmg = _cat(agg["Mmg"]) if want_metals else None
        Mfe = _cat(agg["Mfe"]) if want_metals else None
        B   = _cat(agg["B"]) if (want_B and agg["B"]) else None

        pos_c = _cat(agg["pos_c"], np.float32); Mc = _cat(agg["Mc"]); vel_c = _cat(agg["vel_c"], np.float32)

        pos_sw = _cat(agg["pos_sw"], np.float32); Msw = _cat(agg["Msw"])
        pos_s = Ms = None
        if pos_sw is not None:
            if spec.stars_have_age:
                age = _cat(agg["Age"])
                sel = age > 0
                pos_s, Ms = pos_sw[sel], Msw[sel]
            else:
                pos_s, Ms = pos_sw.copy(), Msw.copy()

        pos_bh = _cat(agg["pos_bh"], np.float32) if agg["pos_bh"] else None
        Mbh = _cat(agg["Mbh"]) if agg["Mbh"] else None
        T = None
        snap_for_CL = first

    # peculiar velocity & magnitude
    vel_g = vel_g / (1.0 + redshift)
    vel_g_mag = np.sqrt(vel_g[:, 0]**2 + vel_g[:, 1]**2 + vel_g[:, 2]**2)
    vel_c = vel_c / (1.0 + redshift)
    vel_c_mag = np.sqrt(vel_c[:, 0]**2 + vel_c[:, 1]**2 + vel_c[:, 2]**2)
    Vol_g = Mg / rho_g

    return dict(
        h=h, BoxSize=BoxSize, redshift=redshift, Masses=Masses, Ntot=Ntot,
        pos_g=pos_g, Mg=Mg, rho_g=rho_g, Vol_g=Vol_g, vel_g=vel_g_mag,
        pos_c=pos_c, Mc=Mc, vel_c=vel_c_mag,
        Z=Z, Mmg=Mmg, Mfe=Mfe, B=B, T=T,
        pos_sw=pos_sw, Msw=Msw, pos_s=pos_s, Ms=Ms,
        pos_bh=pos_bh, Mbh=Mbh,
        snapshot_path=snap_for_CL,
    )


def load_nbody(root: str, spec: SimSpec, suite: str, ii: str, snapnum: int) -> dict:
    """N-body-only snapshot: DM positions/velocities/uniform mass."""
    path = snapshot_path(root, spec, suite, ii, snapnum)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as f:
        h, BoxSize, redshift, Masses, _ = _read_header(f, spec)
        pos_c = _scale_pos(f["PartType1/Coordinates"][:], spec, h)
        Mc = np.ones(pos_c.shape[0], dtype=np.float32) * Masses[1]
        vel_c = f["PartType1/Velocities"][:].astype(np.float32) / (1.0 + redshift)
        vel_mag = np.sqrt(vel_c[:, 0]**2 + vel_c[:, 1]**2 + vel_c[:, 2]**2)
    return dict(h=h, BoxSize=BoxSize, redshift=redshift, Masses=Masses,
                pos_c=pos_c, Mc=Mc, vel_c=vel_mag)


def compute_electron_density(spec: SimSpec, snapshot_path_or_first_chunk: str,
                              h, redshift, num_chunks: int = 1) -> np.ndarray:
    """Return per-particle n_e in [h^2/cm^3] (CL convention) or cm^-3 (EAGLE).

    For EAGLE we read ElectronNumberDensities and apply the file's CGS conversion.
    For CL strategy, we call CL.electron_density on the snapshot (per chunk for L50).
    """
    if spec.ne_strategy == "EAGLE":
        with h5py.File(snapshot_path_or_first_chunk, "r") as f:
            dset = f["PartType0/ElectronNumberDensities"]
            conv = dset.attrs["Conversion factor to physical CGS (including cosmological corrections)"][0]
            ne = dset[:] * conv          # cm^-3
        return ne

    if spec.chunked:
        # Iterate sibling chunks alongside snapshot_path_or_first_chunk
        base = snapshot_path_or_first_chunk[:-len(".0.hdf5")]
        parts = []
        for c in range(num_chunks):
            p = f"{base}.{c}.hdf5"
            if not os.path.exists(p):
                continue
            parts.append(CL.electron_density(p))
        return np.concatenate(parts) if parts else np.array([])
    return CL.electron_density(snapshot_path_or_first_chunk)
