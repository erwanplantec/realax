import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
import yaml

import realax.experiment as rxe
from realax.experiment.sweep import expand

COMPONENTS = '''
import jax.numpy as jnp
import jax.random as jr
import realax.experiment as rxe

@rxe.TASKS.register("sphere")
def sphere(model_factory, target=0.0, fail_at_eval=False):
    def task(params, key, data=None):
        x = model_factory(params)
        if fail_at_eval:
            raise RuntimeError("task failure")
        return jnp.sum(jnp.square(x - target)), {}
    return task

@rxe.TASKS.register("sphere_qd")
def sphere_qd(model_factory):
    def task(params, key, data=None):
        x = model_factory(params)
        return -jnp.sum(jnp.square(x)), jnp.clip(x[:2], -1., 1.), {}
    return task

@rxe.METRICS.register("norm")
def norm(config):
    trainer = config["trainer"]["which"]
    def fn(state, step_data):
        return {"mean_norm": jnp.linalg.norm(state.mean)} if trainer == "es" else {}
    return fn

import realax as rx

class Shrink(rx.Intervention):
    """ES mean *= factor; counts its calls."""
    factor: float
    def initialize(self, key, state):
        return jnp.zeros((), jnp.int32)
    def __call__(self, state, count, key):
        return state.replace(mean=state.mean * self.factor), count + 1

@rxe.INTERVENTIONS.register("shrink")
def shrink(components, factor=0.5):
    return Shrink(factor)

@rxe.EVALS.register("sol_norm")
def sol_norm(exp, scale=1.0):
    def fn(state, key):
        return {"norm": scale * jnp.linalg.norm(exp.trainer.get_solution(state)), "u": jr.uniform(key)}
    return fn

@rxe.EVALS.register("python_eval")
def python_eval(exp):
    def fn(state, key):   # not jittable: float() of a traced value
        return {"first": float(state.mean[0])}
    return fn

@rxe.FINALS.register("write_file")
def write_file(exp, fail=False):
    def fn(state, key, run_dir):
        if fail:
            raise RuntimeError("final failure")
        (run_dir / "out.txt").write_text("x")
        return {"norm": jnp.linalg.norm(exp.trainer.get_solution(state))}
    return fn

NOISES = rxe.Registry("noise")

@NOISES.register("gaussian")
def gaussian(scale=1.0):
    return scale
'''

ES_CONFIG = {
    "train_steps": 20,
    "policy": {"which": "array", "shape": [4], "init": "constant", "value": 2.0},
    "task": {"which": "sphere"},
    "trainer": {"which": "es", "strategy": "CMA_ES", "popsize": 8, "maximize": False},
    "checkpoints": {"every": 10, "keep_last": None},
    "logging": {"every": 1, "chunk_size": 5},
}


@pytest.fixture(scope="session")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    (root / "pyproject.toml").write_text(textwrap.dedent('''
        [project]
        name = "proj"
        version = "0"
        [tool.realax]
        imports = ["proj_components"]
        extra_keys = ["comment"]
        [tool.realax.slurm]
        options = {gpus = 2, time = "01:00:00", requeue = false}
        setup = ["module load cuda"]
    '''))
    (root / "proj_components.py").write_text(COMPONENTS)
    (root / "configs" / "es").mkdir(parents=True)
    rxe.find_project(root).import_components()
    return root


def write_config(project, name, config):
    path = project / "configs" / f"{name}.yml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def final_mean(states):
    (state,) = states.values()
    return np.asarray(state.mean)


# ---------------------------------------------------------------------------
# Config, sweeps, registries
# ---------------------------------------------------------------------------

def test_sweep_expand():
    config = {"a": 1, "t": {"x": 0, "y": 0},
              "sweep_on": {"t": {"x": [1, 2], "y": "range(0, 2, 3)"}},
              "sweep_exclude": [{"t": {"x": 1, "y": 0}}]}
    combos = expand(config)
    assert [n for n, _, _ in combos] == ["x=1_y=1", "x=1_y=2", "x=2_y=0", "x=2_y=1", "x=2_y=2"]
    _, cfg, params = combos[0]
    assert cfg == {"a": 1, "t": {"x": 1, "y": 1}} and params == {"t.x": 1, "t.y": 1}


def test_overrides_and_seeds():
    cfg = rxe.apply_overrides({"trainer": {"popsize": 8}}, ["trainer.popsize=16", "trainer.es_kws.x=2e-3"])
    assert cfg["trainer"] == {"popsize": 16, "es_kws": {"x": 0.002}}
    assert rxe.parse_seeds("0-2,5") == [0, 1, 2, 5]


def test_check_config(project):
    rxe.check_config(ES_CONFIG)
    rxe.check_config({**ES_CONFIG, "noise": {"which": "gaussian"}})     # project registry section
    rxe.check_config({**ES_CONFIG, "comment": "hi"}, {"comment"})       # project extra key
    with pytest.raises(ValueError, match="unknown keys"):
        rxe.check_config({**ES_CONFIG, "trainr": {}})
    with pytest.raises(ValueError, match="unknown keys"):
        rxe.check_config({**ES_CONFIG, "emitter": {"which": "mixing"}})  # nested registry, not top level
    with pytest.raises(ValueError, match="Unknown task 'nope'"):
        rxe.check_config({**ES_CONFIG, "task": {"which": "nope"}})
    with pytest.raises(ValueError, match="Unknown keys in config section `logging`"):
        rxe.check_config({**ES_CONFIG, "logging": {"evry": 2}})


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def test_run_matches_init_and_train(project):
    path = write_config(project, "es/match", ES_CONFIG)
    states = rxe.run_experiment(path, seeds=3, verbose=False)
    exp = rxe.build({**ES_CONFIG, "seed": 3})
    ref, _ = exp.trainer.init_and_train(jr.key(3))
    # same keys; one scan vs chunks are different XLA programs: equal up to float rounding
    np.testing.assert_allclose(final_mean(states), ref.mean, rtol=1e-3)


def test_run_folder_layout(project):
    path = write_config(project, "es/layout", {**ES_CONFIG, "metrics": {"which": "norm"},
                                               "checkpoints": {"every": 10, "keep_last": 1}})
    rxe.run_experiment(path, seeds="0-1", verbose=False)
    exp_dir = project / "data" / "es" / "layout"
    for seed in (0, 1):
        run_dir = exp_dir / f"seed_{seed}"
        assert {p.name for p in run_dir.iterdir()} >= {"config.yaml", "git.yaml", "metrics.jsonl", "ckpts", "status.yaml"}
        assert sorted(p.name for p in (run_dir / "ckpts").iterdir()) == ["step-20.eqx"]   # keep_last 1
        rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == list(range(1, 21))
        assert {"time", "fitness_mean", "best_fitness", "mean_norm"} <= set(rows[0])
        assert yaml.safe_load((run_dir / "config.yaml").read_text())["seed"] == seed
        assert yaml.safe_load((run_dir / "status.yaml").read_text())["state"] == "done"
        git = yaml.safe_load((run_dir / "git.yaml").read_text())
        assert "realax" in git[0] and "started_at" in git[0]


def test_chunking_does_not_change_results(project):
    a = rxe.run_experiment(write_config(project, "es/chunk_a", ES_CONFIG), verbose=False)
    b = rxe.run_experiment(write_config(project, "es/chunk_b", {**ES_CONFIG, "logging": {"chunk_size": 3}}),
                           verbose=False)
    np.testing.assert_allclose(final_mean(a), final_mean(b), rtol=1e-6)
    ma = [r["fitness_mean"] for r in rxe.read_metrics(project / "data/es/chunk_a/seed_0")]
    mb = [r["fitness_mean"] for r in rxe.read_metrics(project / "data/es/chunk_b/seed_0")]
    np.testing.assert_allclose(ma, mb, rtol=1e-6)


def test_resume_and_extend(project):
    full = rxe.run_experiment(write_config(project, "es/full", {**ES_CONFIG, "train_steps": 40}), verbose=False)
    path = write_config(project, "es/extend", ES_CONFIG)
    rxe.run_experiment(path, verbose=False)
    run_dir = project / "data/es/extend/seed_0"
    # interrupted run: last checkpoint lost, metrics written after the remaining one
    (run_dir / "ckpts" / "step-20.eqx").unlink()
    write_config(project, "es/extend", {**ES_CONFIG, "train_steps": 40})
    extended = rxe.run_experiment(path, verbose=False)
    np.testing.assert_allclose(final_mean(extended), final_mean(full), rtol=1e-6)
    steps = [r["step"] for r in rxe.read_metrics(run_dir)]
    assert steps == list(range(1, 41))
    assert len(yaml.safe_load((run_dir / "git.yaml").read_text())) == 2   # one record per start
    # finished: skipped
    again = rxe.run_experiment(path, verbose=False)
    np.testing.assert_allclose(final_mean(again), final_mean(full), rtol=1e-6)


def test_config_change_refused(project):
    path = write_config(project, "es/change", ES_CONFIG)
    rxe.run_experiment(path, verbose=False)
    write_config(project, "es/change", {**ES_CONFIG, "task": {"which": "sphere", "target": 1.0}})
    with pytest.raises(rxe.ConfigChanged, match="task"):
        rxe.run_experiment(path, verbose=False)


def test_failed_run_status(project):
    path = write_config(project, "es/fail", {**ES_CONFIG, "task": {"which": "sphere", "fail_at_eval": True}})
    with pytest.raises(RuntimeError, match="task failure"):
        rxe.run_experiment(path, verbose=False)
    status = yaml.safe_load((project / "data/es/fail/seed_0/status.yaml").read_text())
    assert status["state"] == "failed" and "task failure" in status["error"]


def test_sweep_and_task_ids(project):
    config = {**ES_CONFIG, "train_steps": 4, "checkpoints": {"every": 2},
              "sweep_on": {"trainer": {"popsize": [8, 16]}, "task": {"target": [0.0, 1.0]}}}
    path = write_config(project, "es/sweep", config)
    p = rxe.plan(path, seeds="0-1")
    assert len(p.combos) == 4 and len(p.todo) == 8
    states = rxe.run_experiment(path, task_id=5, verbose=False)   # combo 1, seed 1
    assert list(states) == [(1, 1)]
    run_dir = project / "data/es/sweep/popsize=8_target=1.0/seed_1"
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert cfg["sweep"] == {"name": "popsize=8_target=1.0", "params": {"trainer.popsize": 8, "task.target": 1.0}}
    assert len(yaml.safe_load((project / "data/es/sweep/sweep.yaml").read_text())) == 4


def test_load_run(project):
    path = write_config(project, "es/load", ES_CONFIG)
    states = rxe.run_experiment(path, verbose=False)
    runs = rxe.find_runs(project / "data/es/load")
    assert [r.name for r in runs] == ["seed_0"]
    run = rxe.load_run(runs[0])
    assert run.checkpoints == [10, 20]
    assert len(run.metrics) == 20 and "fitness_min" in run.metrics.columns
    np.testing.assert_allclose(run.load_checkpoint().mean, final_mean(states))
    assert run.load_checkpoint(10).generation_counter == 10
    assert run.solution().shape == (4,)
    assert run.status["state"] == "done"


def test_smoke_writes_no_data(project):
    path = write_config(project, "es/smoke", {**ES_CONFIG, "sweep_on": {"trainer": {"popsize": [8, 16]}}})
    rxe.smoke_test(path, verbose=False)
    assert not (project / "data/es/smoke").exists()


def test_qd_and_grad_from_config(project):
    qd = {"train_steps": 6, "policy": {"which": "array", "shape": [3]},
          "task": {"which": "sphere_qd"},
          "trainer": {"which": "qd", "grid_shape": [4, 4], "init_std": 0.5,
                      "emitter": {"which": "mixing", "batch_size": 16, "iso_sigma": 0.2}},
          "checkpoints": {"every": 3}}
    rxe.run_experiment(write_config(project, "qd/sphere", qd), verbose=False)
    rows = rxe.read_metrics(project / "data/qd/sphere/seed_0")
    assert len(rows) == 6 and 0 < rows[-1]["coverage"] <= 1

    grad = {"train_steps": 50, "policy": {"which": "array", "shape": [4], "init": "normal"},
            "task": {"which": "sphere"}, "trainer": {"which": "grad", "optimizer": "adam", "learning_rate": 0.1},
            "checkpoints": {"every": 25}}
    rxe.run_experiment(write_config(project, "grad/sphere", grad), seeds="0-1", verbose=False)
    for seed in (0, 1):
        rows = rxe.read_metrics(project / f"data/grad/sphere/seed_{seed}")
        assert rows[-1]["loss"] < rows[0]["loss"]
    first = [rxe.read_metrics(project / f"data/grad/sphere/seed_{s}")[0]["loss"] for s in (0, 1)]
    assert first[0] != first[1]   # parameters initialized with the run's key


def test_env_task_smoke(project):
    config = {"train_steps": 2, "policy": {"which": "mlp", "env": "CartPole-v1", "width": 8, "depth": 1},
              "task": {"which": "gymnax", "env": "CartPole-v1"},
              "trainer": {"which": "es", "strategy": "SNES", "popsize": 4}}
    rxe.smoke_test(write_config(project, "rl/cartpole", config), verbose=False)


# ---------------------------------------------------------------------------
# Command line, SLURM
# ---------------------------------------------------------------------------

def _cli(project, *args):
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    return subprocess.run([sys.executable, "-m", "realax.experiment.cli", *args], cwd=project,
                          capture_output=True, text=True, env=env)


def test_cli_run(project):
    path = write_config(project, "es/cli", {**ES_CONFIG, "sweep_on": {"trainer": {"popsize": [8, 16]}}})
    out = _cli(project, "run", str(path), "--list", "--seeds", "0-2")
    assert out.returncode == 0, out.stderr
    assert "2 combo(s), 6 run(s) selected" in out.stdout
    out = _cli(project, "run", str(path), "--combo", "1", "--set", "train_steps=10")
    assert out.returncode == 0, out.stderr
    assert (project / "data/es/cli/popsize=16/seed_0/ckpts/step-10.eqx").exists()
    out = _cli(project, "run", str(path), "--combo", "1", "--set", "task.target=3")
    assert out.returncode != 0 and "differs" in out.stderr


def test_submit_dry_run(project, capsys):
    from realax.experiment.slurm import compress, submit
    assert compress([0, 1, 2, 5, 7, 8]) == "0-2,5,7-8"
    path = write_config(project, "es/slurm", {**ES_CONFIG, "sweep_on": {"trainer": {"popsize": [8, 16]}}})
    cmds = submit(path, seeds="0-2", combos="1", overrides=["train_steps=5"], dry_run=True,
                  sbatch_opts=["--time=00:10:00"])
    assert cmds == [["sbatch", "--array=1,3,5", "--time=00:10:00", cmds[0][-1]]]
    out = capsys.readouterr().out
    assert "#SBATCH --gpus=2" in out and "#SBATCH --time=01:00:00" in out and "--requeue" not in out
    assert "#SBATCH --job-name=es-slurm" in out and "module load cuda" in out
    assert "RUN_ARGS=(configs/es/slurm.yml --set train_steps=5)" in out
    assert not (project / "logs").exists()
    cmds = submit(path, seeds="0-2", per_gpu=4, dry_run=True)
    assert "--array=0-1" in cmds[0] and any("REALAX_TASK_IDS=0:1:2:3:4:5" in c for c in cmds[0])


# ---------------------------------------------------------------------------
# Includes
# ---------------------------------------------------------------------------

def write_block(project, rel, content):
    path = project / "configs" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else yaml.safe_dump(content, sort_keys=False))
    return path


def test_includes_resolved(project):
    write_block(project, "blocks/trainers/cma.yml", {"which": "es", "strategy": "CMA_ES", "popsize": 8,
                                                     "maximize": False, "es_kws": "./cma_kws.yml"})
    write_block(project, "blocks/trainers/cma_kws.yml", {})   # nested, relative to the including file
    write_block(project, "blocks/policies/four.yml", {"which": "array", "shape": [4], "init": "constant", "value": 2.0})
    config = {**ES_CONFIG, "policy": "blocks/policies/four.yml", "trainer": "blocks/trainers/cma.yml"}
    path = write_config(project, "inc/basic", config)
    p = rxe.plan(path, overrides=["policy.value=1.5"])   # overrides reach into included blocks
    (_, resolved, _), = p.combos
    assert resolved["trainer"] == {"which": "es", "strategy": "CMA_ES", "popsize": 8, "maximize": False, "es_kws": {}}
    assert resolved["policy"]["value"] == 1.5
    rxe.run_experiment(path, verbose=False)
    saved = yaml.safe_load((project / "data/inc/basic/seed_0/config.yaml").read_text())
    assert saved["policy"]["which"] == "array" and saved["trainer"]["strategy"] == "CMA_ES"   # resolved in the run


def test_sweep_over_included_blocks(project):
    write_block(project, "blocks/trainers/cma.yml", {"which": "es", "strategy": "CMA_ES", "popsize": 8, "maximize": False})
    write_block(project, "blocks/trainers/snes.yml", {"which": "es", "strategy": "SNES", "popsize": 8, "maximize": False})
    config = {**ES_CONFIG, "train_steps": 4, "checkpoints": {"every": 2},
              "sweep_on": {"trainer": ["blocks/trainers/cma.yml", "blocks/trainers/snes.yml"]},
              "sweep_exclude": [{"trainer": "blocks/trainers/snes.yml"}]}
    p = rxe.plan(write_config(project, "inc/sweep", config))
    assert [n for n, _, _ in p.combos] == ["trainer=cma"]
    config.pop("sweep_exclude")
    path = write_config(project, "inc/sweep", config)
    p = rxe.plan(path)
    assert [(n, c["trainer"]["strategy"], prm) for n, c, prm in p.combos] == [
        ("trainer=cma", "CMA_ES", {"trainer": "blocks/trainers/cma.yml"}),
        ("trainer=snes", "SNES", {"trainer": "blocks/trainers/snes.yml"})]
    rxe.run_experiment(path, verbose=False)
    assert (project / "data/inc/sweep/trainer=snes/seed_0/ckpts/step-4.eqx").exists()
    # editing an included block changes the config of its runs
    write_block(project, "blocks/trainers/snes.yml", {"which": "es", "strategy": "SNES", "popsize": 16, "maximize": False})
    with pytest.raises(rxe.ConfigChanged, match="trainer"):
        rxe.run_experiment(path, combo=1, verbose=False)


def test_include_name_clash_uses_paths(project):
    write_block(project, "blocks/a/es.yml", {"which": "es", "strategy": "CMA_ES", "popsize": 8})
    write_block(project, "blocks/b/es.yml", {"which": "es", "strategy": "SNES", "popsize": 8})
    path = write_config(project, "inc/clash", {**ES_CONFIG, "sweep_on": {"trainer": ["blocks/a/es.yml", "blocks/b/es.yml"]}})
    assert [n for n, _, _ in rxe.plan(path).combos] == ["trainer=blocks-a-es", "trainer=blocks-b-es"]


def test_include_errors(project):
    path = write_config(project, "inc/missing", {**ES_CONFIG, "policy": "blocks/nope.yml"})
    with pytest.raises(ValueError, match="not found"):
        rxe.plan(path)
    write_block(project, "blocks/loop_a.yml", {"x": "./loop_b.yml"})
    write_block(project, "blocks/loop_b.yml", {"y": "./loop_a.yml"})
    path = write_config(project, "inc/loop", {**ES_CONFIG, "policy": "blocks/loop_a.yml"})
    with pytest.raises(ValueError, match="Circular include"):
        rxe.plan(path)


# ---------------------------------------------------------------------------
# utils ids
# ---------------------------------------------------------------------------

def test_utils_ids(project, monkeypatch):
    from realax.experiment.utils import ids
    config = {**ES_CONFIG, "train_steps": 2, "checkpoints": {"every": 2},
              "sweep_on": {"trainer": {"popsize": [8, 16]}, "task": {"target": [0.0, 1.0]}}}
    path = write_config(project, "es/ids", config)
    rxe.run_experiment(path, combo="1,3", seeds=1, verbose=False)   # several combos at once
    monkeypatch.chdir(project)
    text = ids(path, seeds="0-1")
    lines = text.splitlines()
    assert lines[0].split() == ["combo", "name", "seed", "0", "seed", "1"]
    assert lines[2].split() == ["0", "popsize=8_target=0.0", "0", "4"]
    assert lines[3].split() == ["1", "popsize=8_target=1.0", "1", "5", "✓"]   # done
    assert lines[5].split() == ["3", "popsize=16_target=1.0", "3", "7", "✓"]
    assert "task ids: 0-7" in text
    assert "realax run configs/es/ids.yml --combo 0-3 --seeds 0-1" in text

    text = ids(path, seeds="0-4", where=["popsize=16", "task.target=1.0"])
    assert "task ids: 3,7,11,15,19" in text
    assert "realax submit configs/es/ids.yml --combos 3 --seeds 0-4" in text
    assert ids(path, seeds=2, where=["popsize=16", "target=0.0"]).endswith("--task-id 10")   # 2 * 4 + 2
    with pytest.raises(ValueError, match="not a swept entry"):
        ids(path, where=["width=3"])


def test_utils_ids_includes_and_cli(project):
    write_block(project, "blocks/trainers/cma.yml", {"which": "es", "strategy": "CMA_ES", "popsize": 8})
    write_block(project, "blocks/trainers/snes.yml", {"which": "es", "strategy": "SNES", "popsize": 8})
    path = write_config(project, "es/ids_inc", {**ES_CONFIG, "sweep_on": {
        "trainer": ["blocks/trainers/cma.yml", "blocks/trainers/snes.yml"]}})
    out = _cli(project, "utils", "ids", str(path), "--seeds", "0-2", "--where", "trainer=snes")
    assert out.returncode == 0, out.stderr
    assert "task ids: 1,3,5" in out.stdout
    out = _cli(project, "utils", "ids", str(path), "--where", "trainer=nope")
    assert out.returncode == 0 and "0 run(s)" in out.stdout


def test_cli_does_not_import_jax_for_utils():
    code = "import sys, realax.experiment.cli, realax.experiment.utils; print('jax' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False", out.stderr


# ---------------------------------------------------------------------------
# interventions
# ---------------------------------------------------------------------------

def test_interventions_from_config(project):
    config = {**ES_CONFIG, "trainer": {**ES_CONFIG["trainer"], "strategy": "Open_ES"},
              "interventions": [{"which": "shrink", "factor": 0.0}]}
    path = write_config(project, "es/intervened", config)
    state = rxe.run_experiment(path, verbose=False)[(0, 0)]
    assert int(state.intervention_states[0]) == 20
    np.testing.assert_allclose(state.train_state.mean, 0.)   # the mean is reset after each step
    run = rxe.load_run(project / "data/es/intervened/seed_0")
    assert int(run.load_checkpoint(10).intervention_states[0]) == 10
    np.testing.assert_allclose(run.solution(), 0.)
    # resume: the intervention states come back from the checkpoint
    (run.dir / "ckpts" / "step-20.eqx").unlink()
    (run.dir / "status.yaml").unlink()
    state = rxe.run_experiment(path, verbose=False)[(0, 0)]
    assert int(state.intervention_states[0]) == 20


def test_interventions_config_errors(project):
    for bad in ({"which": "shrink"}, [{"factor": 1.0}], [{"which": "nope"}]):
        with pytest.raises(ValueError):
            rxe.plan(write_config(project, "es/bad_iv", {**ES_CONFIG, "interventions": bad}))


# ---------------------------------------------------------------------------
# Evaluations and end-of-training scripts
# ---------------------------------------------------------------------------

EVALS = [{"which": "sol_norm", "every": 5}, {"which": "python_eval", "name": "py", "every": 10, "jit": False}]


def test_evals_and_final(project):
    from realax.training import eval_key
    plain = rxe.run_experiment(write_config(project, "es/no_evals", ES_CONFIG), verbose=False)
    path = write_config(project, "es/evals", {**ES_CONFIG, "evals": EVALS, "final": [{"which": "write_file"}]})
    state = rxe.run_experiment(path, verbose=False)[(0, 0)]
    # same chunk length (5): evaluations do not change the training
    np.testing.assert_allclose(state.mean, final_mean(plain), rtol=1e-6)
    run = rxe.load_run(project / "data/es/evals/seed_0")
    rows = run.read_evals()
    assert [(r["step"], r["eval"]) for r in rows] == [(5, "sol_norm"), (10, "sol_norm"), (10, "py"), (15, "sol_norm"),
                                                      (20, "sol_norm"), (20, "py")]
    by = {(r["step"], r["eval"]): r for r in rows}
    s10 = run.load_checkpoint(10, numpy=False)
    np.testing.assert_allclose(by[10, "sol_norm"]["sol_norm/norm"], np.linalg.norm(s10.mean), rtol=1e-5)
    np.testing.assert_allclose(by[10, "py"]["py/first"], s10.mean[0], rtol=1e-6)
    _, train_key = jr.split(jr.key(0))
    np.testing.assert_allclose(by[5, "sol_norm"]["sol_norm/u"], jr.uniform(eval_key(train_key, "sol_norm", 5)))
    assert "time" in rows[0] and set(run.evals.columns) >= {"sol_norm/norm", "py/first"}
    final = run.final["write_file"]
    assert final["state"] == "done" and final["step"] == 20
    np.testing.assert_allclose(final["metrics"]["norm"], np.linalg.norm(state.mean), rtol=1e-5)
    assert (run.dir / "out.txt").exists()


def test_chunk_length_divides_evals():
    from realax.experiment.runner import chunk_length
    config = {**ES_CONFIG, "logging": {"chunk_size": 100}, "evals": [{"which": "sol_norm", "every": 4}]}
    assert chunk_length(config) == 2   # gcd(10, 4)
    assert chunk_length({**config, "evals": [{"which": "sol_norm"}]}) == 10   # every: checkpoints.every


def test_chunk_warning(project):
    from realax.experiment.runner import chunk_warning
    base = {**ES_CONFIG, "logging": {"chunk_size": 100}, "checkpoints": {"every": 1000}}
    ev = lambda every: {**base, "evals": [{"which": "sol_norm", "every": every}]}
    assert chunk_warning(base) is None and chunk_warning(ev(50)) is None and chunk_warning(ev(300)) is None
    assert chunk_warning({**base, "logging": {"chunk_size": 7}}) is None      # 5: close to chunk_size
    assert chunk_warning({**ES_CONFIG, "checkpoints": {"every": 2}}) is None  # small every: as asked
    msg = chunk_warning(ev(64))
    assert "chunk length is 8" in msg and "'sol_norm' every (64)" in msg
    assert chunk_warning({**base, "checkpoints": {"every": 997}}) is not None   # prime: chunks of 1
    path = write_config(project, "es/short_chunks", {**ES_CONFIG, "checkpoints": {"every": 10},
                                                     "evals": [{"which": "sol_norm", "every": 7}]})
    with pytest.warns(UserWarning, match="chunk length is 1"):
        rxe.run_experiment(path, verbose=False)


def test_final_failure_and_changes(project):
    config = {**ES_CONFIG, "final": [{"which": "write_file", "fail": True}]}
    path = write_config(project, "es/final_fail", config)
    rxe.run_experiment(path, verbose=False)
    run = rxe.load_run(project / "data/es/final_fail/seed_0")
    assert run.status["state"] == "done"                     # the training is not failed
    assert run.final["write_file"]["state"] == "failed" and "final failure" in run.final["write_file"]["error"]
    # evals / final may change for an existing run; a finished run runs the scripts that never ran
    path = write_config(project, "es/final_fail", {**config, "final": [{"which": "write_file", "fail": True},
                                                                         {"which": "write_file", "name": "ok"}]})
    rxe.run_experiment(path, verbose=False)
    assert run.final["ok"]["state"] == "done" and run.final["write_file"]["state"] == "failed"
    assert rxe.load_run(run.dir).config["final"][1]["name"] == "ok"   # config.yaml updated
    # extending reruns them at the new last step
    path = write_config(project, "es/final_fail", {**config, "train_steps": 30, "final": [{"which": "write_file"}]})
    rxe.run_experiment(path, verbose=False)
    assert run.final["write_file"]["state"] == "done" and run.final["write_file"]["step"] == 30


def test_evaluate_existing_runs(project):
    path = write_config(project, "es/post_eval", ES_CONFIG)
    rxe.run_experiment(path, seeds="0-1", verbose=False)
    path = write_config(project, "es/post_eval", {**ES_CONFIG, "evals": [{"which": "sol_norm", "every": 10}],
                                                  "final": [{"which": "write_file"}]})
    out = rxe.evaluate_experiment(path, seeds="0-1", verbose=False)
    run = rxe.load_run(project / "data/es/post_eval/seed_1")
    assert [r["step"] for r in run.read_evals()] == [10, 20]   # every checkpoint where it is due
    assert run.final["write_file"]["state"] == "done" and len(out[(0, 1)]["evals"]) == 2
    # rerun with other kwargs: rows of the same evaluation and step are replaced
    path = write_config(project, "es/post_eval", {**ES_CONFIG, "evals": [{"which": "sol_norm", "every": 10, "scale": 0.}]})
    rxe.evaluate_experiment(path, seeds=1, only=["sol_norm"], verbose=False)
    rows = run.read_evals()
    assert [r["step"] for r in rows] == [10, 20] and all(r["sol_norm/norm"] == 0 for r in rows)
    with pytest.raises(ValueError, match="unknown names"):
        rxe.evaluate_experiment(path, seeds=1, only=["nope"], verbose=False)
    with pytest.raises(rxe.ConfigChanged):
        rxe.evaluate_experiment(write_config(project, "es/post_eval", {**ES_CONFIG, "task": {"which": "sphere", "target": 1.}}),
                                seeds=1, verbose=False)


def test_eval_config_errors(project):
    for bad in ({"which": "sol_norm"}, [{"every": 3}], [{"which": "nope"}], [{"which": "sol_norm", "every": 0}],
                [{"which": "sol_norm"}, {"which": "sol_norm"}], [{"which": "sol_norm", "name": "a/b"}],
                [{"which": "sol_norm", "jit": "yes"}]):
        with pytest.raises(ValueError):
            rxe.plan(write_config(project, "es/bad_eval", {**ES_CONFIG, "evals": bad}))
    with pytest.raises(ValueError, match="twice"):   # names unique across evals and final
        rxe.plan(write_config(project, "es/bad_eval", {**ES_CONFIG, "evals": [{"which": "sol_norm", "name": "x"}],
                                                       "final": [{"which": "write_file", "name": "x"}]}))


def test_smoke_raises_on_final_failure(project):
    path = write_config(project, "es/smoke_final", {**ES_CONFIG, "evals": EVALS,
                                                    "final": [{"which": "write_file", "fail": True}]})
    with pytest.raises(RuntimeError, match="final failure"):
        rxe.smoke_test(path, verbose=False)
