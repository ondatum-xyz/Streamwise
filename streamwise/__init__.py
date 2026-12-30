"""``streamwise.flow``, ``streamwise.stress`` and ``streamwise.impeller``: a part in, an answer out (streamwise/easy.py, pump.py). The solvers behind them are the modules beside it."""


def __getattr__(name):
    if name in ("flow", "stress", "Fluid"):
        from . import easy
        return getattr(easy, name)
    if name == "impeller":
        from .pump import impeller
        return impeller
    raise AttributeError(name)
