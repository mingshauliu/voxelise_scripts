"""Per-simulation metadata: paths, header parsing, unit conversions, field locations.

A SimSpec captures everything that varies between simulations so the readers
and pipeline can be sim-agnostic. To add a new sim, add a SimSpec entry.

Conventions used by the rest of the package after reading:
    pos      : Mpc/h
    BoxSize  : Mpc/h
    masses   : Msun/h
    density  : (Msun/h)/(Mpc/h)^3
    velocity : peculiar km/s (already divided by (1+z))
    B        : Gauss
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class SimSpec:
    name: str                     # canonical sim name (also dir name on disk)
    box_label: str                # 'L25n256' or 'L50n512'
    box_mpc: float                # nominal box size, Mpc/h
    snap_template: str            # snapshot filename template, formats {snapnum}
    chunked: bool = False         # True: snapshots split across N files
    num_chunks: int = 1
    snap_subdir: str = ""         # e.g. 'snapdir_{snapnum:03d}' for chunked layouts
    # header keys
    h_path: Tuple[str, str] = ("Header", "HubbleParam")  # (group, attr); special: ("Parameters","Cosmology:h")
    box_in_kpc_h: bool = True     # True -> divide by 1e3 to get Mpc/h
    box_idx: Optional[int] = None # if BoxSize attr is array, take this index
    redshift_idx: Optional[int] = None
    # gas fields
    coords_in_kpc_h: bool = True       # True -> /1e3, False -> *h (EAGLE convention)
    masses_h_factor: bool = False      # True -> *h (EAGLE), False -> as-is
    density_factor: float = 1e19       # multiplier to reach (Msun/h)/(Mpc/h)^3
    density_h_inverse_sq: bool = False # True for EAGLE: *1e10/h^2
    density_dset: str = "Density"      # Density (TNG/Mag) vs Densities (EAGLE)
    masses_dset: str = "Masses"
    # metals (per-particle indices into the metals array, plus dataset names)
    metals_dset: str = "GFM_Metals"
    metallicity_dset: str = "GFM_Metallicity"   # scalar Z
    metallicity_is_array: bool = False           # Magneticum: 'Metallicity'[:,0]
    mg_idx: int = 6
    fe_idx: int = 8
    metals_floor: float = 0.0  # add small floor to fractions before *Mg
    metals_are_mass: bool = False  # Magneticum 'Mass of Metals' is already mass
    # magnetic field
    has_B: bool = False
    # stars
    stars_have_age: bool = False  # TNG: GFM_StellarFormationTime, Age>0 = stars
    stars_in_kpc_h: bool = True   # almost always /1e3 except EAGLE *h
    # black holes
    bh_mass_dset: str = "Masses"  # EAGLE uses 'SubgridMasses'
    # dark matter mass
    dm_uniform_mass: bool = True  # if False, read PartType1/Masses directly (EAGLE)
    # electron density
    ne_strategy: str = "CL"       # 'CL' = camels_library.electron_density(snapshot path)
                                  # 'EAGLE' = read PartType0/ElectronNumberDensities * conv_factor


# ---------------- registry ----------------

SIM_SPECS = {
    # CAMELS L25n256, single-file snapshots
    "IllustrisTNG": SimSpec(
        name="IllustrisTNG", box_label="L25n256", box_mpc=25.0,
        snap_template="snapshot_{snapnum:03d}.hdf5",
        coords_in_kpc_h=True, density_factor=1e19,
        metals_dset="GFM_Metals", metallicity_dset="GFM_Metallicity",
        mg_idx=6, fe_idx=8,
        has_B=True, stars_have_age=True,
        bh_mass_dset="Masses", dm_uniform_mass=True,
        ne_strategy="CL",
    ),
    # CAMELS L25n256 Astrid / SIMBA hydro: same single-file snapshot_090.hdf5 layout
    # and unit conventions as IllustrisTNG (verified: PartType0 has ElectronAbundance,
    # Density, StarFormationRate, Coordinates, Masses; box 25 Mpc/h, z=0 @ snap 90).
    # ne uses the camels_library formula (ne_strategy="CL"), which is self-contained
    # (reads Density/ElectronAbundance/SFR directly) -> metals/B/stars fields are
    # irrelevant for the ne path and take harmless defaults.
    "Astrid": SimSpec(
        name="Astrid", box_label="L25n256", box_mpc=25.0,
        snap_template="snapshot_{snapnum:03d}.hdf5",
        coords_in_kpc_h=True, density_factor=1e19,
        has_B=False, stars_have_age=False,
        dm_uniform_mass=True,
        ne_strategy="CL",
    ),
    "SIMBA": SimSpec(
        name="SIMBA", box_label="L25n256", box_mpc=25.0,
        snap_template="snapshot_{snapnum:03d}.hdf5",
        coords_in_kpc_h=True, density_factor=1e19,
        has_B=False, stars_have_age=False,
        dm_uniform_mass=True,
        ne_strategy="CL",
    ),
    "IllustrisTNG_DM": SimSpec(
        name="IllustrisTNG_DM", box_label="L25n256", box_mpc=25.0,
        snap_template="snapshot_{snapnum:03d}.hdf5",
        dm_uniform_mass=True,
    ),
    # CAMELS L50n512 N-body (single-file snapshot, IllustrisTNG_DM disk dir).
    "IllustrisTNG_DM_L50": SimSpec(
        name="IllustrisTNG_DM", box_label="L50n512", box_mpc=50.0,
        snap_template="snap_{snapnum:03d}.hdf5",
        dm_uniform_mass=True,
    ),
    "Magneticum": SimSpec(
        name="Magneticum", box_label="L25n256", box_mpc=25.0,
        snap_template="snap_{snapnum:03d}.hdf5",
        coords_in_kpc_h=True, density_factor=1e19,
        metallicity_is_array=True, metallicity_dset="Metallicity",
        metals_dset="Metallicity", mg_idx=6, fe_idx=10, metals_floor=1e-10,
        has_B=False, stars_have_age=False,
        dm_uniform_mass=True,
        ne_strategy="CL",
    ),
    "Swift-EAGLE": SimSpec(
        name="Swift-EAGLE", box_label="L25n256", box_mpc=25.0,
        snap_template="snapshot_{snapnum:03d}.hdf5",
        h_path=("Parameters", "Cosmology:h"),
        box_in_kpc_h=False, box_idx=0, redshift_idx=0,
        coords_in_kpc_h=False, masses_h_factor=True,
        density_factor=1e10, density_h_inverse_sq=True, density_dset="Densities",
        metallicity_dset="SmoothedMetalMassFractions",
        metals_dset="SmoothedElementMassFractions",
        mg_idx=6, fe_idx=8, metals_floor=1e-10,
        has_B=False, stars_have_age=False, stars_in_kpc_h=False,
        bh_mass_dset="SubgridMasses",
        dm_uniform_mass=False,
        ne_strategy="EAGLE",
    ),
    # CAMELS L50n512 gas (IllustrisTNG disk dir), 16-chunk snapshots.
    # CV/LH chunk files are `snapshot_{snapnum:03d}.{chunk}.hdf5` (NOT `snap_...`
    # like IllustrisTNG_extras). Used for the CV-suite L50 voxelization.
    "IllustrisTNG_L50": SimSpec(
        name="IllustrisTNG", box_label="L50n512", box_mpc=50.0,
        snap_template="snapshot_{snapnum:03d}.{chunk}.hdf5",
        chunked=True, num_chunks=16,
        snap_subdir="snapdir_{snapnum:03d}",
        coords_in_kpc_h=True, density_factor=1e19,
        metals_dset="GFM_Metals", metallicity_dset="GFM_Metallicity",
        mg_idx=6, fe_idx=8,
        has_B=True, stars_have_age=True,
        bh_mass_dset="Masses", dm_uniform_mass=True,
        ne_strategy="CL",
    ),
    # CAMELS L50n512, 16-chunk snapshots
    "IllustrisTNG_extras": SimSpec(
        name="IllustrisTNG_extras", box_label="L50n512", box_mpc=50.0,
        snap_template="snap_{snapnum:03d}.{chunk}.hdf5",
        chunked=True, num_chunks=16,
        snap_subdir="snapdir_{snapnum:03d}",
        coords_in_kpc_h=True, density_factor=1e19,
        metals_dset="GFM_Metals", metallicity_dset="GFM_Metallicity",
        mg_idx=6, fe_idx=8,
        has_B=True, stars_have_age=True,
        bh_mass_dset="Masses", dm_uniform_mass=True,
        ne_strategy="CL",
    ),
}


def get_spec(sim: str) -> SimSpec:
    if sim not in SIM_SPECS:
        raise KeyError(f"Unknown sim '{sim}'. Known: {list(SIM_SPECS)}")
    return SIM_SPECS[sim]
