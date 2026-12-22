"""realax.ui.server on a synthetic project (no training: run folders are written by hand)."""
import json
import subprocess
import sys

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from realax.experiment.project import find_project
from realax.ui.server import make_app

SWEPT = {"train_steps": 10, "policy": {"which": "array", "shape": [2]}, "task": {"which": "sphere"},
         "trainer": {"which": "es", "strategy": "SNES", "popsize": 8}, "sweep_on": {"trainer": {"popsize": [8, 16]}}}


def write_run(d, state, steps, seed, combo=None, error=None):
    d.mkdir(parents=True)
    config = {**SWEPT, "seed": seed}
    if combo:
        config["sweep"] = {"name": combo, "params": {"trainer.popsize": int(combo.split("=")[1])}}
    (d / "config.yaml").write_text(yaml.safe_dump(config))
    rows = [{"step": s, "time": 0.1 * s, "best_fitness": float(s + seed), "vec": [1, 2]} for s in range(1, steps + 1)]
    (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"step": 99, "best')   # cut line
    (d / "status.yaml").write_text(yaml.safe_dump({"state": state, "step": steps, "train_steps": 10,
                                                   **({"error": error} if error else {})}))
    (d / "ckpts").mkdir()
    (d / "ckpts" / f"step-{steps}.eqx").write_bytes(b"")
    (d / "git.yaml").write_text(yaml.safe_dump([{"commit": "abc123", "branch": "main", "dirty": False}]))


@pytest.fixture()
def project(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[tool.realax]\n[tool.realax.ui]\nheadline = ["best_fitness"]\n')
    configs = tmp_path / "configs"
    (configs / "es").mkdir(parents=True)
    (configs / "es" / "swept.yml").write_text(yaml.safe_dump(SWEPT))
    (configs / "es" / "planned.yml").write_text(yaml.safe_dump({k: v for k, v in SWEPT.items() if k != "sweep_on"}))
    (configs / "blocks").mkdir()
    (configs / "blocks" / "snes.yml").write_text("which: es\nstrategy: SNES\n")   # a block: not listed
    exp = tmp_path / "data" / "es" / "swept"
    write_run(exp / "popsize=8" / "seed_0", "done", 10, 0, "popsize=8")
    write_run(exp / "popsize=8" / "seed_1", "running", 4, 1, "popsize=8")
    write_run(exp / "popsize=16" / "seed_0", "failed", 2, 0, "popsize=16", error="RuntimeError: boom")
    (exp / "sweep.yaml").write_text(yaml.safe_dump([
        {"index": 0, "name": "popsize=8", "params": {"trainer.popsize": 8}},
        {"index": 1, "name": "popsize=16", "params": {"trainer.popsize": 16}}]))
    write_run(tmp_path / "data" / "old" / "seed_0", "done", 10, 0)   # no config left, no sweep
    return tmp_path


@pytest.fixture()
def client(project):
    return TestClient(make_app(find_project(project)))


def test_listing(client):
    root = client.get("/api/browse").json()
    assert [(e["name"], e["kind"]) for e in root["entries"]] == [("es", "folder"), ("old", "experiment")]
    es = client.get("/api/browse", params={"path": "es"}).json()
    entries = {e["name"]: e for e in es["entries"]}
    assert set(entries) == {"planned", "swept"}                     # blocks are not experiments
    assert entries["planned"]["kind"] == "experiment" and entries["planned"]["n_runs"] == 0
    s = entries["swept"]
    assert (s["n_runs"], s["n_done"], s["n_running"], s["n_failed"]) == (3, 1, 1, 1)
    assert s["last"]["best_fitness"] == pytest.approx((10 + 5 + 2) / 3)


def test_experiment_grid(client):
    v = client.get("/api/browse", params={"path": "es/swept"}).json()
    assert v["kind"] == "experiment" and [e["kind"] for e in v["entries"]] == ["combo", "combo"]
    x = v["experiment"]
    assert x["config_path"] == "configs/es/swept.yml" and "sweep_on" in x["config"]
    assert x["n_combos"] == 2 and x["seeds"] == [0, 1]
    (r0, r1) = x["rows"]
    assert (r0["index"], r0["name"]) == (0, "popsize=8")
    assert {s: c["state"] for s, c in r0["cells"].items()} == {"0": "done", "1": "running"}
    assert r1["cells"]["0"]["error"] == "RuntimeError: boom" and "1" not in r1["cells"]
    combo = client.get("/api/browse", params={"path": "es/swept/popsize=8"}).json()
    assert combo["kind"] == "combo" and combo["experiment"]["name"] == "es/swept"
    planned = client.get("/api/browse", params={"path": "es/planned"}).json()
    assert planned["kind"] == "experiment" and planned["experiment"]["seeds"] == []


def test_run_details(client):
    v = client.get("/api/browse", params={"path": "es/swept/popsize=8/seed_1"}).json()
    assert v["kind"] == "run" and v["listing"] == "es/swept/popsize=8"
    r = v["run"]
    assert (r["state"], r["step"], r["train_steps"], r["seed"]) == ("running", 4, 10, 1)
    assert r["checkpoints"] == [4] and r["params"] == {"trainer.popsize": 8}
    assert r["last"]["best_fitness"] == 5. and "vec" not in r["last"]   # scalars only; cut line ignored
    assert r["git"][0]["commit"] == "abc123"
    assert v["note"]["experiment"] == "es/swept"


def test_curves(client):
    c = client.get("/api/curves", params={"path": "es/swept", "key": "best_fitness"}).json()
    assert c["keys"] == ["best_fitness", "time"]
    assert [(s["name"], s["n_runs"]) for s in c["series"]] == [("popsize=8", 2), ("popsize=16", 1)]
    assert c["grid"][-1] == 10
    s8 = c["series"][0]
    assert s8["n"][-1] == 1 and s8["mean"][0] == pytest.approx(1.5)   # seeds 0 and 1 at step 1
    runs = client.get("/api/curves", params={"path": "es/swept/popsize=8", "key": "best_fitness"}).json()
    assert [s["name"] for s in runs["series"]] == ["seed_0", "seed_1"]
    assert client.get("/api/curves", params={"path": "", "key": "x"}).status_code == 404


def test_notes(client, project):
    n = client.get("/api/note", params={"path": "es/swept/popsize=8/seed_0"}).json()
    assert n == {**n, "experiment": "es/swept", "exists": False, "path": "notes/experiments/es/swept.md"}
    put = lambda path, text, modified: client.put("/api/note", params={"path": path}, json={"text": text, "modified": modified})
    r = put("es/swept/popsize=8", "# swept\n\n**Status:** running", None)
    assert r.status_code == 200 and r.json()["status"] == "running"
    f = project / "notes" / "experiments" / "es" / "swept.md"
    assert f.read_text() == "# swept\n\n**Status:** running\n"
    assert put("es/swept", "overwrite", None).status_code == 409          # changed since opened
    assert put("es/swept", "v2", r.json()["modified"]).status_code == 200
    listed = client.get("/api/browse", params={"path": "es"}).json()["entries"]
    assert [e["has_note"] for e in listed] == [False, True]
    put("es/planned", "**Status:** planned", None)                       # before any run
    assert (project / "notes" / "experiments" / "es" / "planned.md").exists()
    m = client.get("/api/note", params={"path": "es/swept"}).json()["modified"]
    assert put("es/swept", "  ", m).status_code == 200 and not f.exists()   # empty: deleted
    assert put("es", "x", None).status_code == 404                          # not an experiment


def test_paths_are_checked(client):
    for path in ("../..", "es/../..", "es/nope", "es/swept/../../../etc"):
        assert client.get("/api/browse", params={"path": path}).status_code == 404
        assert client.put("/api/note", params={"path": path}, json={"text": "x"}).status_code == 404


def test_page_and_files(client):
    assert "app.js" in client.get("/").text
    assert client.get("/static/markdown.js").status_code == 200
    assert client.get("/files/es/swept/sweep.yaml").status_code == 200


def test_ui_server_does_not_import_jax():
    code = "import sys, realax.ui.server; print('jax' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False", out.stderr


def test_gallery(client, project):
    exp = project / "data" / "es" / "swept"
    (exp / "popsize=8" / "seed_0" / "final.png").write_bytes(b"png")
    (exp / "popsize=8" / "seed_1" / "final.png").write_bytes(b"png")
    (exp / "popsize=8" / "seed_1" / "media").mkdir()
    (exp / "popsize=8" / "seed_1" / "media" / "curve.svg").write_text("<svg/>")
    (exp / "popsize=16" / "seed_0" / "ckpts" / "ignored.png").write_bytes(b"png")   # not in ckpts/
    g = client.get("/api/gallery", params={"path": "es/swept"}).json()
    assert g["total"] == 3 and g["pages"] == 1 and g["metric"] == "best_fitness"   # headline
    assert g["metrics"] == ["best_fitness", "time"]
    assert g["images"] == [{"name": "final.png", "n": 2}, {"name": "media/curve.svg", "n": 1}]
    assert g["image"] == "final.png"                                              # the most common
    assert [c["label"] for c in g["cards"]] == [["popsize=8", "seed 0"], ["popsize=8", "seed 1"], ["popsize=16", "seed 0"]]
    c0, c1, c2 = g["cards"]
    assert (c0["state"], c0["value"], c0["image"]) == ("done", 10., "es/swept/popsize=8/seed_0/final.png")
    assert c2["image"] is None and c2["state"] == "failed"
    assert client.get("/files/" + c0["image"]).content == b"png"

    g = client.get("/api/gallery", params={"path": "es/swept", "sort": "asc", "image": "media/curve.svg"}).json()
    assert [c["value"] for c in g["cards"]] == [2., 5., 10.]
    assert [c["image"] is not None for c in g["cards"]] == [False, True, False]
    g = client.get("/api/gallery", params={"path": "es/swept", "q": "seed 0"}).json()
    assert g["total"] == 2
    combo = client.get("/api/gallery", params={"path": "es/swept/popsize=8", "metric": "time"}).json()
    assert [c["label"] for c in combo["cards"]] == [["seed 0"], ["seed 1"]] and combo["metric"] == "time"
    run = client.get("/api/browse", params={"path": "es/swept/popsize=8/seed_1"}).json()["run"]
    assert run["images"] == ["es/swept/popsize=8/seed_1/final.png", "es/swept/popsize=8/seed_1/media/curve.svg"]


def test_gallery_pages(client, project):
    for s in range(2, 47):
        write_run(project / "data" / "es" / "swept" / "popsize=8" / f"seed_{s}", "done", 3, s, "popsize=8")
    client.get("/api/browse", params={"refresh": True})
    get = lambda **kw: client.get("/api/gallery", params={"path": "es/swept", **kw}).json()
    first = get()
    assert (first["total"], first["pages"], len(first["cards"])) == (48, 3, 20)
    last = get(page=2)
    assert len(last["cards"]) == 8 and last["cards"][-1]["label"] == ["popsize=16", "seed 0"]
    assert get(page=99)["page"] == 2 and get(per_page=50)["pages"] == 1 and get(per_page=7)["per_page"] == 20
    assert [c["label"][1] for c in first["cards"][:3]] == ["seed 0", "seed 1", "seed 2"]   # natural order
    assert client.get("/api/gallery", params={"path": ""}).status_code == 404


# ---------------------------------------------------------------------------
# notes board
# ---------------------------------------------------------------------------

def test_board_nodes(client, project):
    b = client.get("/api/board").json()
    assert b["path"] == "notes/board" and b["nodes"] == [] and b["edges"] == []
    assert b["experiments"] == ["es/planned", "es/swept", "old"]          # can be put on the board
    client.put("/api/note", params={"path": "es/swept"}, json={"text": "# Swept\n\n**Status:** running", "modified": None})
    b = client.get("/api/board").json()
    (n,) = b["nodes"]
    assert (n["id"], n["kind"], n["title"], n["status"], n["x"]) == ("exp:es/swept", "exp", "es/swept", "running", None)
    assert n["summary"]["n_runs"] == 3 and "es/swept" not in b["experiments"]
    # an experiment without a note, placed by hand
    assert client.put("/api/board/layout", json={"nodes": {"exp:es/planned": {"x": 10, "y": 20}}}).status_code == 200
    b = client.get("/api/board").json()
    planned = next(n for n in b["nodes"] if n["id"] == "exp:es/planned")
    assert (planned["exists"], planned["x"], planned["y"], planned["w"]) == (False, 10., 20., 280)
    client.put("/api/board/layout", json={"nodes": {"exp:es/planned": {"remove": True}}})
    assert [n["id"] for n in client.get("/api/board").json()["nodes"]] == ["exp:es/swept"]


def test_board_extra_notes_and_links(client, project):
    client.put("/api/note", params={"path": "es/swept"}, json={"text": "# Swept", "modified": None})
    r = client.post("/api/board/note", json={"title": "Idea: noise & robustness!", "x": 100, "y": 50})
    assert r.status_code == 200
    n = r.json()
    assert n["id"].startswith("note:idea-noise-robustness-") and n["title"] == "Idea: noise & robustness!"
    assert (n["x"], n["y"], n["kind"]) == (100., 50., "note")
    f = project / n["path"]
    assert f.parent == project / "notes" / "board" and f.read_text() == "# Idea: noise & robustness!\n\n"
    key = n["key"]
    # edit, with the conflict check
    r = client.put("/api/board/note", params={"id": key}, json={"text": "# Renamed\n\n**Status:** idea\nbody", "modified": n["modified"]})
    assert r.status_code == 200 and (r.json()["title"], r.json()["status"]) == ("Renamed", "idea")
    assert client.put("/api/board/note", params={"id": key}, json={"text": "x", "modified": n["modified"]}).status_code == 409
    # links
    edges = [{"id": "e1", "from": n["id"], "to": "exp:es/swept", "label": "motivates"}]
    assert client.put("/api/board/layout", json={"nodes": {}, "edges": edges}).status_code == 200
    b = client.get("/api/board").json()
    assert b["edges"] == edges and {x["id"] for x in b["nodes"]} == {n["id"], "exp:es/swept"}
    layout = json.loads((project / "notes" / "board" / "board.json").read_text())
    assert layout["nodes"][n["id"]] == {"x": 100., "y": 50., "w": 280}
    for bad in ([{"id": "e2", "from": "a", "to": "a"}], [{"id": "bad id!", "from": "a", "to": "b"}], "x"):
        assert client.put("/api/board/layout", json={"nodes": {}, "edges": bad}).status_code == 404
    assert client.put("/api/board/layout", json={"nodes": {"../x": {"x": 1}}}).status_code == 404
    # deleting a note removes its links; links to notes deleted on disk are dropped
    assert client.delete("/api/board/note", params={"id": key}).status_code == 200
    assert not f.exists() and client.get("/api/board").json()["edges"] == []
    assert "e1" not in (project / "notes" / "board" / "board.json").read_text()
    other = client.post("/api/board/note", json={"title": "B"}).json()
    client.put("/api/board/layout", json={"nodes": {}, "edges": [{"id": "e3", "from": other["id"], "to": "exp:es/swept"}]})
    (project / other["path"]).unlink()
    assert client.get("/api/board").json()["edges"] == []


def test_board_note_ids_are_checked(client):
    for bad in ("../../etc/passwd", "UPPER", "a/b", ""):
        assert client.put("/api/board/note", params={"id": bad}, json={"text": "x"}).status_code == 404
        assert client.delete("/api/board/note", params={"id": bad}).status_code == 404
    assert client.get("/static/board.js").status_code == 200


# ---------------------------------------------------------------------------
# images in notes, plots, resizing
# ---------------------------------------------------------------------------

def test_project_images(client, project):
    run = project / "data" / "es" / "swept" / "popsize=8" / "seed_0"
    (run / "fig.png").write_bytes(b"\x89PNG")
    (project / "secret.txt").write_text("no")
    assert client.get("/project/data/es/swept/popsize=8/seed_0/fig.png").content == b"\x89PNG"
    for bad in ("secret.txt", "data/es/swept/popsize=8/seed_0/config.yaml", "../outside.png", "nope.png"):
        assert client.get(f"/project/{bad}").status_code == 404
    imgs = client.get("/api/images", params={"q": "popsize=8 fig"}).json()
    assert imgs["total"] == 1 and imgs["images"][0] == {
        "run": "es/swept/popsize=8/seed_0", "name": "fig.png",
        "path": "data/es/swept/popsize=8/seed_0/fig.png", "url": "/files/es/swept/popsize=8/seed_0/fig.png"}
    assert client.get("/api/experiments").json() == ["es/planned", "es/swept", "old"]


def test_upload(client, project):
    r = client.post("/api/board/asset", params={"name": "My Plot.PNG"}, content=b"\x89PNG data")
    assert r.status_code == 200
    path = r.json()["path"]
    assert path.startswith("notes/board/assets/my-plot-") and path.endswith(".png")
    assert (project / path).read_bytes() == b"\x89PNG data"
    assert client.get(r.json()["url"]).content == b"\x89PNG data"
    assert client.post("/api/board/asset", params={"name": "x.exe"}, content=b"x").status_code == 404
    assert client.post("/api/board/asset", params={"name": "x.png"}, content=b"").status_code == 404


def test_plot_svg(client):
    r = client.get("/api/plot.svg", params={"path": "es/swept", "key": "best_fitness"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml")
    svg = r.text
    assert svg.startswith("<svg") and svg.endswith("</svg>") and svg.count("<polyline") == 2
    assert "popsize=8 (n=2)" in svg and "es/swept" in svg
    import xml.dom.minidom
    xml.dom.minidom.parseString(svg)   # well-formed
    assert "not logged" in client.get("/api/plot.svg", params={"path": "es/swept", "key": "nope"}).text
    assert "nothing logged" in client.get("/api/plot.svg", params={"path": "es/planned", "key": "x"}).text
    assert client.get("/api/plot.svg", params={"path": "../x", "key": "x"}).status_code == 404
    run = client.get("/api/plot.svg", params={"path": "es/swept/popsize=8/seed_0", "key": "best_fitness",
                                              "title": "", "width": 300, "height": 150}).text
    assert 'width="300"' in run and "<polyline" in run


def test_image_notes_and_sizes(client):
    n = client.post("/api/board/note", json={"title": "fig", "text": "![seed 0 curve](../../data/x/fig.png)\n",
                                            "x": 1, "y": 2, "w": 360}).json()
    assert n["title"] == "seed 0 curve" and (n["w"], n["h"]) == (360., None)
    p = client.post("/api/board/note", json={"text": "![](/api/plot.svg?path=es/swept&key=best_fitness)"}).json()
    assert p["title"] == "plot.svg"
    client.put("/api/board/layout", json={"nodes": {n["id"]: {"x": 1, "y": 2, "w": 400, "h": 250}}})
    node = next(x for x in client.get("/api/board").json()["nodes"] if x["id"] == n["id"])
    assert (node["w"], node["h"]) == (400., 250.)
    client.put("/api/board/layout", json={"nodes": {n["id"]: {"x": 1, "y": 2, "w": 400, "h": None}}})
    node = next(x for x in client.get("/api/board").json()["nodes"] if x["id"] == n["id"])
    assert node["h"] is None


def test_card_colours(client):
    n = client.post("/api/board/note", json={"title": "c"}).json()
    assert n["c"] is None
    assert client.put("/api/board/layout", json={"nodes": {n["id"]: {"x": 0, "y": 0, "c": "green"}}}).status_code == 200
    node = next(x for x in client.get("/api/board").json()["nodes"] if x["id"] == n["id"])
    assert node["c"] == "green"
    assert client.put("/api/board/layout", json={"nodes": {n["id"]: {"x": 0, "y": 0, "c": "#fff"}}}).status_code == 404
    client.put("/api/board/layout", json={"nodes": {n["id"]: {"x": 0, "y": 0, "c": None}}})
    assert next(x for x in client.get("/api/board").json()["nodes"] if x["id"] == n["id"])["c"] is None


def test_plot_theme_and_log(client, project):
    get = lambda **kw: client.get("/api/plot.svg", params={"path": "es/swept", "key": "best_fitness", **kw}).text
    assert "#111110" in get() and "#ffffff" in get(theme="light") and "#111110" not in get(theme="light")
    log = get(log=1)
    assert "(log y)" in log and log.count("<polyline") == 2 and ">10<" in log   # a decade tick
    both = get(log=1, logx=1)
    assert "(log x, y)" in both and both.count("<polyline") == 2
    import xml.dom.minidom
    for svg in (log, both, get(logx=1)):
        xml.dom.minidom.parseString(svg)
        assert "nan" not in svg.lower()
    # a metric that is never positive: nothing to draw on a log scale
    d = project / "data" / "es" / "swept" / "popsize=8" / "seed_0"
    with (d / "metrics.jsonl").open("a") as f:
        f.write('\n{"step": 11, "neg": -1.0}\n')
    assert "no positive value" in client.get("/api/plot.svg", params={"path": "es/swept/popsize=8/seed_0", "key": "neg", "log": 1}).text


def test_status_without_status_file(project):
    from realax.ui.server import run_status
    run = project / "data" / "es" / "swept" / "popsize=8" / "seed_0"
    (run / "status.yaml").unlink()
    step = run_status(run)["step"]
    (run / "config.yaml").write_text(f"train_steps: {step + 1}\n")
    assert run_status(run)["state"] == "started"
    (run / "config.yaml").write_text(f"train_steps: {step}\n")
    assert run_status(run)["state"] == "done"


def test_note_links(client, project):
    from realax.ui.board import note_links
    assert note_links("[a](../experiments/x.md) ![i](y.md) [w](https://e/z.md) [b](/abs.md) [c](my%20n.md#sec) [d](f.txt)") \
        == ["../experiments/x.md", "my n.md"]
    idea = client.post("/api/board/note", json={"title": "idea", "text": "# idea\n\nsee [swept](../experiments/es/swept.md)\n"}).json()
    other = client.post("/api/board/note", json={"title": "other", "text": f"[idea]({idea['key']}.md)"}).json()
    nodes = {n["id"]: n for n in client.get("/api/board").json()["nodes"]}
    assert "exp:es/swept" in nodes and not nodes["exp:es/swept"]["exists"]   # referred to: on the board
    assert client.get("/api/board").json()["notes"] == "notes/experiments"
    assert client.get("/api/link", params={"path": "notes/experiments/es/swept.md"}).json() == {"node": "exp:es/swept", "experiment": "es/swept"}
    assert client.get("/api/link", params={"path": f"notes/board/{idea['key']}.md"}).json() == {"node": idea["id"], "experiment": None}
    for bad in ("notes/board/nope-0000.md", "notes/experiments/unknown.md", "../x.md", "data/x.md", "notes/board/board.json"):
        assert client.get("/api/link", params={"path": bad}).status_code == 404, bad
    assert other["id"] != idea["id"]


def test_board_groups(client):
    post = lambda **kw: client.post("/api/board/note", json=kw).json()
    g = post(title="group", grp="open")
    inner = post(title="inner", g=g["id"], grp="closed")
    a, b = post(title="a", g=g["id"]), post(title="b", g=inner["id"])
    assert (g["grp"], inner["g"], b["g"]) == ("open", g["id"], inner["id"])
    nodes = lambda: {n["id"]: n for n in client.get("/api/board").json()["nodes"]}
    # a cycle, and a "g" that is not a group, are ignored
    put = lambda nid, **kw: client.put("/api/board/layout", json={"nodes": {nid: {"x": 0, "y": 0, **kw}}})
    assert put(g["id"], grp="open", g=b["id"]).status_code == 200
    assert nodes()[g["id"]]["g"] is None
    assert put(g["id"], grp="open", g=inner["id"]).status_code == 200   # g -> inner -> g: a cycle
    n = nodes()
    assert [n[g["id"]]["g"], n[inner["id"]]["g"]].count(None) == 1
    put(g["id"], grp="open")
    # invalid values
    assert put(a["id"], grp="sideways").status_code == 404
    assert put("exp:es/swept", grp="open").status_code == 404
    assert put(a["id"], g=a["id"]).status_code == 404
    assert put(a["id"], g="exp:es/swept").status_code == 404
    put(a["id"], g=g["id"])
    # deleting a group: its members go up one level
    assert client.delete("/api/board/note", params={"id": inner["key"]}).status_code == 200
    n = nodes()
    assert n[b["id"]]["g"] == g["id"] and n[a["id"]]["g"] == g["id"]
    client.delete("/api/board/note", params={"id": g["key"]})
    assert nodes()[a["id"]]["g"] is None


def test_card_text_size(client):
    n = client.post("/api/board/note", json={"title": "big"}).json()
    assert n["f"] is None
    client.put("/api/board/layout", json={"nodes": {n["id"]: {"x": 0, "y": 0, "f": 1.5}}})
    get = lambda: next(x for x in client.get("/api/board").json()["nodes"] if x["id"] == n["id"])["f"]
    assert get() == 1.5
    client.put("/api/board/layout", json={"nodes": {n["id"]: {"x": 0, "y": 0, "f": 99}}})
    assert get() == 4.0
    assert client.put("/api/board/layout", json={"nodes": {n["id"]: {"x": 0, "y": 0, "f": "big"}}}).status_code == 404


def test_plot_tool(client, project):
    info = client.get("/api/plot/info", params=[("src", "es/swept"), ("src", "old")]).json()
    names = [s["name"] for s in info["series"]]
    assert names[0].startswith("es/swept · popsize=") and "best_fitness" in info["keys"]
    assert all(s["n_runs"] >= 1 for s in info["series"])
    one = client.get("/api/plot/info", params=[("src", "es/swept")]).json()
    assert [s["name"] for s in one["series"]] == [n.split(" · ")[1] for n in names if n.startswith("es/swept")]
    # a condition hidden: one curve less, the others keep their colours
    params = [("src", "es/swept"), ("key", "best_fitness"), ("theme", "light")]
    full = client.get("/api/plot.svg", params=params).text
    part = client.get("/api/plot.svg", params=params + [("hide", one["series"][0]["name"]), ("smooth", "0.8")]).text
    assert full.count("<polyline") - 1 == part.count("<polyline") and "#e76624" in part
    assert client.get("/api/plot.svg", params=[("src", "../x"), ("key", "k")]).status_code == 404
    # saved in the project, with its spec; listed; served
    r = client.post("/api/plot/save", params=params + [("name", "my plot")])
    assert r.status_code == 200 and r.json()["path"] == "plots/my-plot.svg"
    assert client.post("/api/plot/save", params=params + [("name", "my plot")]).status_code == 409
    assert client.post("/api/plot/save", params=params + [("name", "my plot"), ("overwrite", "1")]).status_code == 200
    saved = client.get("/api/plots").json()
    assert saved[0]["name"] == "my-plot" and saved[0]["spec"]["src"] == ["es/swept"] and saved[0]["spec"]["key"] == ["best_fitness"]
    svg = client.get(saved[0]["url"]).text
    import xml.dom.minidom
    xml.dom.minidom.parseString(svg)
    assert (project / "plots" / "my-plot.svg").is_file()


def test_plot_metrics_and_limits(client):
    base = [("src", "es/swept"), ("theme", "light")]
    two = client.get("/api/plot.svg", params=base + [("key", "best_fitness"), ("key", "time")]).text
    n_cond = len(client.get("/api/plot/info", params=[("src", "es/swept")]).json()["series"])
    assert two.count("<polyline") == 2 * n_cond and "stroke-dasharray" in two
    assert "best_fitness, time" in two
    # one condition: a colour per metric, solid lines
    one = client.get("/api/plot.svg", params=[("src", "es/swept/popsize=8"), ("key", "best_fitness"), ("key", "time")]).text
    assert one.count("<polyline") == 2 and "stroke-dasharray" not in one.split("<clipPath")[1].split("</g>")[0]
    # axis limits
    lim = client.get("/api/plot.svg", params=base + [("key", "best_fitness"), ("xmin", "3"), ("xmax", "6"), ("ymin", "0"), ("ymax", "100")]).text
    assert ">100<" in lim and "clip-path" in lim
    assert "step range" in client.get("/api/plot.svg", params=base + [("key", "best_fitness"), ("xmin", "1000")]).text
    assert "not logged" in client.get("/api/plot.svg", params=base + [("key", "best_fitness"), ("key", "nope")]).text
    import xml.dom.minidom
    for svg in (two, one, lim):
        xml.dom.minidom.parseString(svg)
    r = client.post("/api/plot/save", params=base + [("key", "best_fitness"), ("key", "time"), ("name", "two"), ("ymax", "5")])
    assert r.status_code == 200
    spec = next(p for p in client.get("/api/plots").json() if p["name"] == "two")["spec"]
    assert spec["key"] == ["best_fitness", "time"] and spec["ymax"] == 5


def test_plot_card_links(client):
    info = client.get("/api/plot/info", params=[("src", "es/swept/popsize=8"), ("src", "old")]).json()
    assert info["experiments"] == ["es/swept", "old"]
    exp = client.post("/api/board/note", json={"title": "anchor"}).json()   # a placed note to sit next to
    client.put("/api/board/layout", json={"nodes": {"exp:es/swept": {"x": 100, "y": 50, "w": 300}}})
    card = client.post("/api/board/note", json={"title": "plot", "text": "![p](/api/plot.svg?src=es/swept&key=k)",
                                                "links": ["exp:es/swept", "exp:old"]}).json()
    assert (card["x"], card["y"]) == (480, 50)   # right of the first linked experiment
    b = client.get("/api/board").json()
    ids = {n["id"] for n in b["nodes"]}
    assert {"exp:es/swept", "exp:old"} <= ids   # "old" has no note: now on the board
    pairs = {frozenset((e["from"], e["to"])) for e in b["edges"]}
    assert pairs == {frozenset((card["id"], "exp:es/swept")), frozenset((card["id"], "exp:old"))}
    # more links later: no duplicates
    client.post("/api/board/links", params={"id": card["key"]}, json={"links": ["exp:old", exp["id"]]})
    assert len(client.get("/api/board").json()["edges"]) == 3
    assert client.post("/api/board/note", json={"title": "x", "links": ["exp:nope"]}).status_code == 404
    assert not any(n["title"] == "x" for n in client.get("/api/board").json()["nodes"])


def test_evals_and_final_in_ui(client, project):
    d = project / "data" / "es" / "swept" / "popsize=8" / "seed_0"
    rows = [{"step": s, "time": 1.0, "eval": "test", "test/ret": 10. * s} for s in (5, 10)]
    (d / "evals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "final.yaml").write_text(yaml.safe_dump({"plot": {"state": "done", "step": 10, "metrics": {"dist": 0.5}},
                                                  "bad": {"state": "failed", "step": 10, "error": "boom"}}))
    c = client.get("/api/curves", params={"path": "es/swept/popsize=8", "key": "test/ret"}).json()
    assert "test/ret" in c["keys"] and c["keys"].count("time") == 1
    s0 = next(s for s in c["series"] if s["name"] == "seed_0")
    assert s0["mean"][-1] == pytest.approx(100.)
    r = client.get("/api/browse", params={"path": "es/swept/popsize=8/seed_0"}).json()["run"]
    assert r["last"]["test/ret"] == 100. and r["last"]["plot/dist"] == 0.5 and r["last"]["step"] == 10
    assert r["final"]["bad"]["error"] == "boom"
