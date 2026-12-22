"""Run (or resume) experiments: one config = one experiment = every sweep combo x every seed.

Training runs in jitted chunks (BaseTrainer.train_chunk); metrics, checkpoints and the status are
written in Python between chunks. Step i uses jr.fold_in(train_key, i), with
init_key, train_key = jr.split(jr.key(seed)): a run follows the same random stream as
trainer.init_and_train(jr.key(seed)) whatever the chunking (results equal up to floating point
rounding: different chunk lengths are different XLA programs), and resumes continue it.

Finished runs are skipped and interrupted ones resume from their last checkpoint, so the same
command also adds seeds / sweep values, or extends runs (higher `train_steps`). Any other change of
the config of an existing run is refused, except for `evals` / `final` (realax.experiment.evaluation):
evaluations run between chunks, end-of-training scripts once a run is done.
"""
import math, os, tempfile, time, warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from .config import (EVAL_KEYS, RESOLVED_KEYS, apply_overrides, check_config, dump_config,
                     evaluation_sections, load_config, parse_seeds, resolve_includes, section)
from .project import Project, find_project
from .sweep import EXCLUDE_KEY, SWEEP_KEY, expand, task_to_combo_seed

SMOKE_STEPS = 2


class ConfigChanged(RuntimeError):
    pass


def check_resume(run_dir: Path, config: dict[str, Any]):
    """An existing run only continues with the same config (`train_steps`, `evals` and `final` may
    be changed)."""
    saved = load_config(run_dir / "config.yaml")
    ignored = {"train_steps", "slurm", *EVAL_KEYS}
    changed = sorted(k for k in (set(saved) | set(config)) - ignored if saved.get(k) != config.get(k))
    if changed:
        raise ConfigChanged(f"Config of the existing run {run_dir} differs from the current one "
                            f"({', '.join(changed)}). Use a new config for a new experiment, or delete the run folder.")


def chunk_length(config: dict[str, Any]) -> int:
    """Largest common divisor of checkpoints.every and of the `every` of the evals that is
    <= logging.chunk_size: every checkpoint and evaluation falls on a chunk boundary and
    train_chunk is compiled for (almost always) one length."""
    every = math.gcd(section(config, "checkpoints")["every"], *(e["every"] for e in evaluation_sections(config)[0]))
    size = section(config, "logging")["chunk_size"]
    return max(d for d in range(1, min(every, size) + 1) if every % d == 0)


def chunk_warning(config: dict[str, Any]) -> str | None:
    """A message when the chunk length is less than half of both chunk_size and the smallest
    `every` (checkpoints, evals): `every` values that share few factors make chunks short (each
    chunk is a jitted call and a host round-trip)."""
    everys = {"checkpoints.every": section(config, "checkpoints")["every"]}
    everys.update({f"evals {e['name']!r} every": e["every"] for e in evaluation_sections(config)[0]})
    size, chunk = section(config, "logging")["chunk_size"], chunk_length(config)
    if 2 * chunk > min(size, *everys.values()):
        return None
    return (f"chunk length is {chunk} steps (logging.chunk_size: {size}): it must divide "
            f"{', '.join(f'{k} ({v})' for k, v in everys.items())}. Short chunks slow training down; "
            f"use `every` values that divide each other (e.g. 100, 500, 1000).")


def run_one(config: dict[str, Any], run_dir: Path, project: Project | None = None, smoke: bool = False,
            verbose: bool = True) -> Any:
    """Run (or resume) one seed of one combo; returns the final train state."""
    import jax
    import jax.random as jr
    import numpy as np
    from .components import build
    from .evaluation import due, eval_rows, pending_finals, run_finals, with_evaluations
    from .evaluation import summary as eval_summary
    from .manager import RunManager, saved_steps, unwrap_keys, write_text

    project = project or find_project(run_dir)
    say = print if verbose else (lambda *a, **k: None)
    if (run_dir / "config.yaml").exists():
        check_resume(run_dir, config)
    train_steps = config["train_steps"]
    done = saved_steps(run_dir / "ckpts")
    exp = build(config, project.extra_keys)
    init_key, train_key = jr.split(jr.key(config["seed"]))
    if done and done[-1] >= train_steps:
        say(f"[run] {run_dir}: already done ({done[-1]} steps)")
        from .manager import load_tree
        state = load_tree(run_dir / "ckpts" / f"step-{done[-1]}.eqx", exp.state_like)
        saved = load_config(run_dir / "config.yaml")
        if with_evaluations(saved, config) != saved:   # evals / final changed
            write_text(run_dir / "config.yaml", dump_config(with_evaluations(saved, config)))
            if exp.evals:
                say("[run] evals changed: `realax eval` runs them on the checkpoints of finished runs")
        todo = pending_finals(exp.finals, run_dir, done[-1])
        if todo:
            run_finals(todo, state, train_key, run_dir, done[-1], say=say)
        return state

    logging, ckpts = section(config, "logging"), section(config, "checkpoints")
    chunk = chunk_length(config)
    if (msg := chunk_warning(config)) is not None:
        warnings.warn(msg, stacklevel=2)

    say(f"[run] {run_dir} | devices: {jax.devices()} | {'resuming' if done else 'new run'}")
    with RunManager(run_dir, config, project.root, keep_last=ckpts["keep_last"], record_git=not smoke) as mgr:
        step = done[-1] if done else 0
        try:
            if done:
                state = mgr.load_checkpoint(step, exp.state_like)
                say(f"[run] resumed from step {step}")
            else:
                state = exp.trainer.init_state(init_key)
            mgr.truncate(step)   # metrics logged after the checkpoint are redone
            mgr.set_status("running", step)

            t0, last_print, start, last = time.time(), 0.0, step, {}
            while step < train_steps:
                n = min(chunk - step % chunk, train_steps - step)
                state, metrics = exp.trainer.train_chunk(state, train_key, step, n)
                metrics = jax.device_get(metrics)
                elapsed = time.time() - t0
                rows = []
                for i in range(n):
                    s = step + i + 1
                    if s % logging["every"] == 0 or s == train_steps:
                        rows.append({"step": s, "time": round(elapsed, 3), **{k: v[i] for k, v in metrics.items()}})
                mgr.log(rows)
                if rows:
                    last = {k: v for k, v in rows[-1].items() if k not in ("step", "time") and np.ndim(v) == 0}
                step += n
                todo = due(exp.evals, step, train_steps)
                if todo:
                    eval_out = eval_rows(todo, state, train_key, step, time=round(time.time() - t0, 3))
                    mgr.log_evals(eval_out)
                    say(f"[eval] step {step} | {eval_summary(eval_out)}", flush=True)
                if step % ckpts["every"] == 0 or step == train_steps:
                    mgr.save_checkpoint(step, state)
                    mgr.set_status("running", step)
                if time.time() - last_print > 10 or step == train_steps:
                    last_print = time.time()
                    summary = " | ".join(f"{k} {float(v):.4g}" for k, v in list(last.items())[:4])
                    rate = (step - start) / max(last_print - t0, 1e-9)
                    say(f"step {step:>7d}/{train_steps} | {summary} | {rate:.2f} steps/s", flush=True)

            if smoke:   # checkpoint round trip
                same = lambda a, b: jax.tree.all(jax.tree.map(
                    lambda x, y: np.array_equal(x, y, equal_nan=np.asarray(x).dtype.kind == "f"),
                    *(jax.device_get(unwrap_keys(t)) for t in (a, b))))
                if not same(mgr.load_checkpoint(step, exp.state_like), state):
                    raise RuntimeError("Smoke test: the reloaded checkpoint differs from the state.")
            mgr.set_status("done", step)
        except BaseException as e:
            mgr.fail(step, e)
            raise
    say("[run] done")
    if exp.finals:   # after `done`: a failing script does not fail the training
        run_finals(exp.finals, state, train_key, run_dir, step, raise_errors=smoke, say=say)
    return state


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

@dataclass
class Plan:
    """The runs of a config: combos (name, config, params) and the selected (combo, seed) pairs."""
    config_path: Path
    project: Project
    combos: list[tuple[str | None, dict[str, Any], dict[str, Any]]]
    todo: list[tuple[int, int]]
    # ---
    @property
    def exp_dir(self) -> Path:
        return self.project.data_dir(self.config_path)
    # ---
    def run_dir(self, combo: int, seed: int) -> Path:
        name = self.combos[combo][0]
        return (self.exp_dir / name if name else self.exp_dir) / f"seed_{seed}"
    # ---
    def run_config(self, combo: int, seed: int) -> dict[str, Any]:
        name, config, params = self.combos[combo]
        config = {**config, "seed": seed}
        if name is not None:
            config["sweep"] = {"name": name, "params": params}
        if "SLURM_JOB_ID" in os.environ:
            config["slurm"] = {k: os.environ.get(f"SLURM_{k.upper()}") for k in
                               ("job_id", "array_job_id", "array_task_id", "job_nodelist")}
        return config
    # ---
    def describe(self) -> str:
        n = len(self.combos)
        lines = [f"combo {i}: {name or '(no sweep)'}  {params}" for i, (name, _, params) in enumerate(self.combos)]
        seeds = sorted({s for _, s in self.todo})
        lines.append(f"{n} combo(s), {len(self.todo)} run(s) selected (seeds {seeds}); task id = seed * {n} + combo")
        return "\n".join(lines)


def plan(config_path: str | Path, seeds: Any = None, combo: Any = None, task_id: int | None = None,
         overrides: list[str] = (), imports: list[str] = (), use_slurm_env: bool = True,
         check: bool = True) -> Plan:
    """Load, override, expand and check a config, and select its runs:
    every combo (or those of `combo`: an index, "1,3", "0-2" or a list) x every seed of `seeds`
    (default 0), or the single run of `task_id` (combo = task_id % n_combos,
    seed = task_id // n_combos; default: $SLURM_ARRAY_TASK_ID when neither seeds nor combo is given).
    check=False skips importing the project's components and checking the configs (no JAX import)."""
    config_path = Path(config_path).resolve()
    project = find_project(config_path)
    if check:
        from . import components  # noqa: F401  (registers the built-in components)
        project.import_components(list(imports))
    configs_dir, here = project.configs.resolve(), config_path.parent
    # includes outside the sweep first (overrides can then reach into included blocks); the swept
    # ones (and those set by overrides) once the sweep is expanded
    base = resolve_includes(load_config(config_path), configs_dir, here, skip=(SWEEP_KEY, EXCLUDE_KEY))
    base = apply_overrides(base, list(overrides))
    if set(base) & RESOLVED_KEYS:
        raise ValueError(f"{sorted(set(base) & RESOLVED_KEYS)} are set by the runner; use seeds / `sweep_on`.")
    combos = [(name, resolve_includes(config, configs_dir, here), params) for name, config, params in expand(base)]
    if check:
        for _, config, _ in combos:
            check_config(config, project.extra_keys)
    n = len(combos)
    chosen = None if combo is None else parse_seeds(combo)
    if chosen is not None and any(not 0 <= c < n for c in chosen):
        raise ValueError(f"combo {combo} out of range [0, {n}).")
    explicit = seeds is not None or combo is not None
    if task_id is not None and explicit:
        raise ValueError("task_id cannot be combined with seeds / combo.")
    if task_id is None and not explicit and use_slurm_env and "SLURM_ARRAY_TASK_ID" in os.environ:
        task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if task_id is not None:
        todo = [task_to_combo_seed(task_id, n)]
    else:
        todo = [(c, s) for s in parse_seeds(0 if seeds is None else seeds)
                for c in (range(n) if chosen is None else chosen)]
    return Plan(config_path, project, combos, todo)


def write_sweep_index(p: Plan):
    """<experiment>/sweep.yaml: list of combos (atomic: parallel jobs all write it)."""
    p.exp_dir.mkdir(parents=True, exist_ok=True)
    tmp = p.exp_dir / f".sweep.yaml.{os.getpid()}"
    tmp.write_text(yaml.safe_dump([{"index": i, "name": n, "params": prm} for i, (n, _, prm) in enumerate(p.combos)],
                                  sort_keys=False))
    tmp.replace(p.exp_dir / "sweep.yaml")


def run_experiment(config_path: str | Path, seeds: Any = None, combo: Any = None,
                   task_id: int | None = None, overrides: list[str] = (), imports: list[str] = (),
                   verbose: bool = True) -> dict[tuple[int, int], Any]:
    """Run the selected runs of a config (see `plan`), one after the other.
    Returns {(combo, seed): final state}."""
    p = plan(config_path, seeds, combo, task_id, overrides, imports)
    if p.combos[0][0] is not None:
        write_sweep_index(p)
    return {(c, s): run_one(p.run_config(c, s), p.run_dir(c, s), p.project, verbose=verbose) for c, s in p.todo}


def smoke_test(config_path: str | Path, overrides: list[str] = (), imports: list[str] = (), verbose: bool = True):
    """SMOKE_STEPS steps of every combo + checkpoint reload, in a temporary folder (never in data/)."""
    p = plan(config_path, seeds=0, overrides=overrides, imports=imports)
    with tempfile.TemporaryDirectory(prefix="realax-smoke-") as tmp:
        for i, (name, config, _) in enumerate(p.combos):
            if verbose:
                print(f"[smoke] combo {i + 1}/{len(p.combos)}: {name or '(no sweep)'}")
            config = {**config, "seed": 0, "train_steps": SMOKE_STEPS,
                      "logging": {**(config.get("logging") or {}), "every": 1, "chunk_size": 1},
                      "checkpoints": {**(config.get("checkpoints") or {}), "every": 1}}
            run_one(config, Path(tmp) / f"combo_{i}", p.project, smoke=True, verbose=verbose)
    if verbose:
        print(f"[smoke] PASSED ({len(p.combos)} combo(s))")
