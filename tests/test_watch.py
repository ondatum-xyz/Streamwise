"""The page that shows a solve settle (streamwise/watch.py)."""
import json
import urllib.request

from streamwise.watch import Watch, read


def test_read(tmp_path):
    f = tmp_path / "rounds.txt"
    assert read(tmp_path)["state"] == "waiting for the solver"
    f.write_text("run 1e-4 0.8\n20 1e-1 2e-1 0e0 1.0\nbroke 40\nrun 1e-4 0.6\n20 1e-2 2e-2 0e0 1.5\nstopped\nrun 1e-4 0.8\n20 1e-3 2e-3 0e0 0.5\n40 1e-")
    r = read(tmp_path)
    assert [q[0] for q in r["rows"]] == [20, 60, 80] and [q[4] for q in r["rows"]] == [1.0, 2.5, 3.0]      # runs follow on; the line half written waits
    assert r["marks"] == [(40, "broke down, again at ease 0.6")] and r["state"] == "running" and r["tol"] == 1e-4
    f.write_text("run 1e-4 0.8\n20 1e-1 2e-1 0e0 1.0\nstopped\ntime 1500\n")                             # then followed in time
    assert read(tmp_path)["state"] == "in time, at 1.5 s"


def test_page(tmp_path):
    (tmp_path / "rounds.txt").write_text("run 1e-4 0.8\n20 1e-1 2e-1 3e-1 1.0\nsettled\n")
    w = Watch(tmp_path, show=False)
    get = lambda p: urllib.request.urlopen(w.url + p, timeout=5).read()
    assert b"<svg" in get("")
    r = json.loads(get("rounds"))
    assert r["rows"] == [[20, 0.1, 0.2, 0.3, 1.0]] and r["state"] == "settled" and not r["done"]
    w.told.set()
    w.close()
