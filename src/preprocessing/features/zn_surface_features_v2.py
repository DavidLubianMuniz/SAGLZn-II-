"""Compatibility wrapper for the Zn surface feature v2 CLI."""

from core.features.zn_surface_features_v2 import *  # noqa: F401,F403
from core.features.zn_surface_features_v2 import main


if __name__ == "__main__":
    raise SystemExit(main())
