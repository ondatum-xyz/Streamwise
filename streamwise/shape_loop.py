"""Let the flow choose a dimension of a FluidForm model.

    from streamwise.shape_loop import scan
    rows = scan(build, dict(angle=[12, 15, 18]), "runs/angle", (x0, x1), Pc=..., Tc=..., W=..., gamma=..., Pa=...)

``build(angle=12)`` returns the model (anything ``shape.bore`` reads); ``(x0, x1)`` is the wall's span in model units, or a function of the
same values when the length changes. Each candidate's wall is read from the model itself, run until its thrust settles and scored. The scan
reports; it changes no design. A candidate already run with the same wall and gas is read back, not run again.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from . import nozzle, shape


def scan(build, values, folder, span, n=240, r_max=None, mm=1e-3, **gas):
    """One row for each combination of ``values``, best thrust per mass flow first. Rows that did not settle come last and say so."""
    rows = []
    for combo in itertools.product(*values.values()):
        v = dict(zip(values, combo))
        a, b = span(**v) if callable(span) else span
        x, r, spread = shape.bore(build(**v), a, b, n, r_max, mm=mm)
        key = hashlib.sha256(json.dumps([np.round(x, 8).tolist(), np.round(r, 8).tolist(), gas], sort_keys=True).encode()).hexdigest()[:12]
        out = Path(folder) / key
        if not (out / "settle.json").exists():
            nozzle.write(out, x, r, **gas)
            nozzle.settle(out)
        m = nozzle.report(out)
        rows.append(dict(v, isp=m["isp"], isp_vac=m["isp_vac"], Cf_efficiency_vac=m["Cf_efficiency_vac"], Cd=m["Cd"], separation_x=m["separation_x"],
                         settled=m["settled"], round_within=float(spread.max()), run=str(out)))
        (Path(folder) / "scan.json").write_text(json.dumps(rows, indent=1))
    return sorted(rows, key=lambda q: (not q["settled"], -q["isp"]))
