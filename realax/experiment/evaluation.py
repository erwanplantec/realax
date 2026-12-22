"""Periodic evaluations and end-of-training scripts of experiments.

Config (both lists optional; `name` defaults to `which`, and names are unique across both lists):

    evals:                      # EVALS: run by the runner between chunks of training
      - {which: test_return, every: 100, reps: 32}     # every: default checkpoints.every
      - {which: my_eval, name: big, every: 1000, jit: false}
    final:                      # FINALS: run once training is done
      - {which: rollout_plot}

Builders receive the built Experiment (`exp.components.task`, `exp.components.model_factory`,
`exp.trainer.get_solution`...) and the remaining keys of their item, and return a function:

    @rxe.EVALS.register("test_return")
    def test_return(exp, reps=16):
        def fn(state, key):                  # bare train state, key -> dict of metrics
            fit, _ = exp.components.task.evaluate(exp.trainer.get_solution(state), key, reps=reps)
            return {"return": fit}
        return fn

    @rxe.FINALS.register("rollout_plot")
    def rollout_plot(exp):
        def fn(state, key, run_dir):         # plain Python (never jitted)
            ...                              # files written in run_dir show in the UI gallery
            return {"final_return": ...}     # optional metrics, kept in final.yaml
        return fn

Evaluations are jitted unless `jit: false`, and run at the steps that are multiples of `every`
and at the last step; their metrics go to evals.jsonl as `<name>/<metric>` (one row per
evaluation and step). The chunk length of the runner divides every `every`, so evaluations fall
between chunks. Keys: realax.training.evaluation (eval_key / final_key of the run's train key),
independent of training: adding an evaluation does not change the training itself (but it can
change the chunk length, so results may differ up to float rounding).

End-of-training scripts run after the last checkpoint, once the run is `done`; a failure is kept
in final.yaml and printed, and does not fail the run (except in smoke tests). A script runs again
when training is extended, and `realax run` runs those of a finished run that never ran.

`evals` and `final` can be changed for existing runs (they are not part of the training config):
`realax eval <config>` runs them on the checkpoints of the selected runs (see evaluate_run).
"""
import time, traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

from .config import EVAL_KEYS, dump_config, load_config


def due(evals: list, step: int, train_steps: int) -> list:
    """The evaluations to run after `step` steps."""
    return [e for e in evals if step % e.every == 0 or step == train_steps]


def eval_rows(evals: list, state: Any, train_key: Any, step: int, **extra) -> list[dict[str, Any]]:
    """Run evaluations on a state (bare or not): one row {"step", **extra, "eval", "<name>/<metric>"} each."""
    from ..training.evaluation import run_evals
    return [{"step": step, **extra, "eval": e.name, **run_evals({e.name: e.fn}, state, train_key, step)}
            for e in evals]


def summary(rows: list[dict[str, Any]], n: int = 6) -> str:
    import numpy as np
    items = [(k, v) for r in rows for k, v in r.items() if "/" in k and np.ndim(v) == 0]
    return " | ".join(f"{k} {float(v):.4g}" for k, v in items[:n])


# ---------------------------------------------------------------------------
# End of training
# ---------------------------------------------------------------------------

def pending_finals(finals: list, run_dir: Path, step: int) -> list:
    """Scripts that have not run (successfully or not) at this step."""
    from .manager import read_final
    done = read_final(run_dir)
    return [f for f in finals if (done.get(f.name) or {}).get("step") != step]


def run_finals(finals: list, state: Any, train_key: Any, run_dir: Path, step: int, raise_errors: bool = False,
               say: Callable = print) -> dict[str, Any]:
    """Run end-of-training scripts on the final state, recording each one in final.yaml."""
    import jax
    from ..training.evaluation import final_key
    from ..training.interventions import unwrap
    from .manager import _json_value, read_final, write_text
    import yaml
    state = unwrap(state)
    results = {}
    for f in finals:
        t0 = time.time()
        record: dict[str, Any] = {"step": step}
        try:
            out = f.fn(state, final_key(train_key, f.name), run_dir)
            if out is not None and not isinstance(out, dict):
                raise TypeError(f"must return a dict of metrics or None, got {type(out).__name__}")
            record["state"] = "done"
            if out:
                record["metrics"] = {k: _json_value(v) for k, v in jax.device_get(out).items()}
            error = None
        except Exception as e:
            record["state"] = "failed"
            record["error"] = "".join(traceback.format_exception_only(e)).strip()
            error = e
        record["seconds"] = round(time.time() - t0, 3)
        record["updated_at"] = datetime.now().isoformat(timespec="seconds")
        write_text(run_dir / "final.yaml", yaml.safe_dump({**read_final(run_dir), f.name: record}, sort_keys=False))
        results[f.name] = record
        if error is not None:
            say(f"[final] {f.name} FAILED: {record['error']}")
            if raise_errors:
                raise error
        else:
            say(f"[final] {f.name} done ({record['seconds']:.1f} s)"
                + (f" | {summary([{f'{f.name}/{k}': v for k, v in record['metrics'].items()}])}"
                   if record.get("metrics") else ""))
    return results


# ---------------------------------------------------------------------------
# `realax eval`: evaluations of existing runs
# ---------------------------------------------------------------------------

def with_evaluations(saved: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """The saved config of a run, with the `evals` / `final` of `config`."""
    out = {k: v for k, v in saved.items() if k not in EVAL_KEYS}
    out.update({k: config[k] for k in EVAL_KEYS if config.get(k) is not None})
    return out


def evaluate_run(config: dict[str, Any], run_dir: Path, project=None, only: Iterable[str] | None = None,
                 finals: bool = True, force: bool = False, verbose: bool = True) -> dict[str, Any]:
    """Run the `evals` of `config` on every checkpoint of a run where they are due (rows of the
    same evaluation and step in evals.jsonl are replaced), and, when the run is done, its `final`
    scripts on the last checkpoint. `only`: names of the evaluations / scripts to run (default all).
    The run's config.yaml gets the `evals` / `final` of `config`; the rest must not have changed.
    Runs marked running are skipped unless force (a killed job leaves its status at running)."""
    import json
    import jax.random as jr
    from .components import build
    from .manager import json_row, load_tree, read_evals, read_status, saved_steps, write_text
    from .project import find_project
    from .runner import check_resume

    say = print if verbose else (lambda *a, **k: None)
    run_dir = Path(run_dir)
    if not (run_dir / "config.yaml").exists():
        say(f"[eval] {run_dir}: no run, skipped")
        return {}
    if (read_status(run_dir) or {}).get("state") == "running" and not force:
        say(f"[eval] {run_dir}: running, skipped (--force if its job is dead)")
        return {}
    check_resume(run_dir, config)
    project = project or find_project(run_dir)
    saved = load_config(run_dir / "config.yaml")
    new = with_evaluations(saved, config)
    exp = build(new, project.extra_keys)
    names = {e.name for e in exp.evals} | {f.name for f in exp.finals}
    only = None if only is None else set(only)
    if only is not None and only - names:
        raise ValueError(f"--only: unknown names {sorted(only - names)} (evals / final of the config: {sorted(names)}).")
    evals = [e for e in exp.evals if only is None or e.name in only]
    scripts = [f for f in exp.finals if finals and (only is None or f.name in only)]
    if new != saved:
        write_text(run_dir / "config.yaml", dump_config(new))

    steps = saved_steps(run_dir / "ckpts")
    _, train_key = jr.split(jr.key(saved["seed"]))
    train_steps = saved["train_steps"]
    out: dict[str, Any] = {"evals": [], "final": {}}
    if not steps:
        say(f"[eval] {run_dir}: no checkpoint")
        return out
    rows = []
    for step in steps:
        todo = due(evals, step, train_steps)
        if todo:
            state = load_tree(run_dir / "ckpts" / f"step-{step}.eqx", exp.state_like)
            new_rows = eval_rows(todo, state, train_key, step)
            say(f"[eval] {run_dir} step {step} | {summary(new_rows)}")
            rows += new_rows
    if rows:
        replaced = {(r["step"], r["eval"]) for r in rows}
        kept = [r for r in read_evals(run_dir) if (r.get("step"), r.get("eval")) not in replaced]
        merged = sorted([json.loads(json_row(r)) for r in rows] + kept, key=lambda r: r["step"])
        write_text(run_dir / "evals.jsonl", "".join(json.dumps(r) + "\n" for r in merged))
        out["evals"] = rows
    if scripts:
        if steps[-1] >= train_steps:
            state = load_tree(run_dir / "ckpts" / f"step-{steps[-1]}.eqx", exp.state_like)
            out["final"] = run_finals(scripts, state, train_key, run_dir, steps[-1], say=say)
        else:
            say(f"[eval] {run_dir}: not done ({steps[-1]}/{train_steps} steps), final scripts not run")
    return out


def evaluate_experiment(config_path: str | Path, seeds: Any = None, combo: Any = None, overrides: list[str] = (),
                        imports: list[str] = (), only: Iterable[str] | None = None, finals: bool = True,
                        force: bool = False, verbose: bool = True) -> dict[tuple[int, int], Any]:
    """evaluate_run on the selected runs of a config (see runner.plan); runs not started are skipped."""
    from .runner import plan
    p = plan(config_path, seeds, combo, None, overrides, imports, use_slurm_env=False)
    return {(c, s): evaluate_run(p.run_config(c, s), p.run_dir(c, s), p.project, only, finals, force, verbose)
            for c, s in p.todo}
