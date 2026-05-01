"""Realization enumeration per CAMELS suite."""
from typing import List


# 1P suffixes used in different scripts:
#   create_3D_cubes_mag.py / EAGLE_ne.py / create_3D_cubes_tng.py: ['n5','n4','n3','n2','n1','1','2','3','4','5'] plus '1P_1_0'
#   create_3D_cubes_eagle.py: 'p%d' prefix with ['n1','n2','0','1','2']
ONEP_SUFFIXES_DEFAULT = ['n5', 'n4', 'n3', 'n2', 'n1', '0', '1', '2', '3', '4', '5']


def enumerate_realizations(
    suite: str,
    n_lh: int = 1000,
    n_cv: int = 27,
    n_ex: int = 4,
    onep_param_range=range(1, 7),
    onep_suffixes=ONEP_SUFFIXES_DEFAULT,
    onep_prefix: str = "",          # e.g. 'p' for 1P_p1_0 layout
    sb35_range=range(0, 1024),
    start: int = 0,
    end: int = None,
) -> List[str]:
    """Return ordered list of realization IDs.

    For LH/CV/SB35 we slice by [start:end]. For 1P/EX, ranges are fixed.
    """
    if suite == "LH":
        ids = [f"LH_{i}" for i in range(n_lh)]
    elif suite == "CV":
        ids = [f"CV_{i}" for i in range(n_cv)]
    elif suite == "EX":
        ids = [f"EX_{i}" for i in range(n_ex)]
    elif suite == "1P":
        ids = []
        for i in onep_param_range:
            for s in onep_suffixes:
                ids.append(f"1P_{onep_prefix}{i}_{s}")
    elif suite == "SB35":
        ids = [f"SB35_{i}" for i in sb35_range]
    else:
        raise ValueError(f"Unknown suite '{suite}'")

    if end is not None:
        ids = ids[start:end]
    elif start:
        ids = ids[start:]
    return ids


def snapshot_path(root: str, spec, suite: str, ii: str, snapnum: int, chunk: int = 0) -> str:
    """Build path to a snapshot file (or chunk)."""
    base = f"{root}/{spec.name}/{spec.box_label}/{suite}/{ii}"
    if spec.chunked:
        sub = spec.snap_subdir.format(snapnum=snapnum)
        fname = spec.snap_template.format(snapnum=snapnum, chunk=chunk)
        return f"{base}/{sub}/{fname}"
    return f"{base}/{spec.snap_template.format(snapnum=snapnum)}"
