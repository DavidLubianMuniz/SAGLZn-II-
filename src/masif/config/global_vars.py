import os, sys

epsilon = 1.0e-6

def _require_env(name: str) -> str:
    val = os.environ.get(name, "")
    if not val:
        print(
            f"ERROR: {name} not set.\n"
            f"  Activate the modern_masif conda env (conda activate modern_masif)\n"
            f"  or set {name} manually before running this script.",
            file=sys.stderr,
        )
        sys.exit(1)
    return val

msms_bin       = _require_env("MSMS_BIN")
pdb2pqr_bin    = _require_env("PDB2PQR_BIN")
apbs_bin       = _require_env("APBS_BIN")
multivalue_bin = _require_env("MULTIVALUE_BIN")


class NoSolutionError(Exception):
    pass
