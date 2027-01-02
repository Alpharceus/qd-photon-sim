"""The hop line with the piezoelectric constant of InAs for every host, as it was before onehole_source.HOST_E14.

A check against numbers recorded with that constant (an older card, a reference row, "nothing else changed") runs inside
earlier_e14(); that it passes there shows that the constant of the host alone moved the numbers. e14 is an argument of
hole_line, so its caches hold both.
"""
from contextlib import contextmanager

from fsim_core import onehole_source as oh


@contextmanager
def earlier_e14():
    kept = dict(oh.HOST_E14)
    oh.HOST_E14.clear()
    try:
        yield
    finally:
        oh.HOST_E14.update(kept)
