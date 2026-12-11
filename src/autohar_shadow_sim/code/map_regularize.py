"""Alias: the shadow simulation runs the shared core autohar_planning_core.map_regularize (same code as the vehicle)."""
import sys
import sim_paths  # noqa: F401  (puts the shared core on sys.path when it is not installed)
from autohar_planning_core import map_regularize as _core

sys.modules[__name__] = _core
