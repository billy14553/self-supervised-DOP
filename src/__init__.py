"""sDOP project source package.

Modules
-------
_vendor      : locate the bundled pycaltransfer package (portable across machines).
pls          : thin PLS wrapper used by every method.
eval         : shared regression metrics.
dop_core     : DOP primitives shared by the supervised DOP baseline and sDOP.
sdop         : the proposed self-supervision Dynamic Orthogonal Projection method.
baselines    : PLS / DOP / uDOP / di-PLS comparison methods.

All paths are resolved relative to this file, so the package works from any checkout
location.
"""
