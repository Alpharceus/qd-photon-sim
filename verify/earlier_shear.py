"""Levels of the InAs dots as they were before 31 December 2026, for checks against numbers calculated with them.

Until then the shear factor of the island strain (materials.eshelby_shear_factor) was given the height of the dot where it
takes the semi-axis, half the height. The simple level model (dot_levels.inas_levels) is concerned; the reference numbers
of the clock, of the release of the light and of the one-hole drive were calculated with it by separate programs. A check
of those parts needs the same levels on both sides. The levels themselves are checked with the corrected factor in
verify_inas_barriers.py and verify_disk_levels.py.
"""
from contextlib import contextmanager

from fsim_core import dot_levels, materials

_now = dot_levels._shear_factor


def _clear():
    dot_levels.inas_levels.cache_clear()
    dot_levels.inas_design.cache_clear()


def _before(g):
    return materials.eshelby_shear_factor(g.height_nm / g.radius_nm) if g.strain_model == "island" else _now(g)


def put_back():
    dot_levels._shear_factor = _before
    _clear()


def as_now():
    dot_levels._shear_factor = _now
    _clear()


@contextmanager
def earlier_shear():
    put_back()
    try:
        yield
    finally:
        as_now()
