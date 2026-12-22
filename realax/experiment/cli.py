"""`realax` command line.

    realax run <config> [--seeds 0-4] [--combo 1,3] [--task-id T] [--set a.b=v ...] [--list] [--smoke]
    realax eval <config> [--seeds 0-4] [--combo 1,3] [--only NAME ...] [--no-final] [--force]
    realax submit <config> [--seeds 0-4] [--combos 1,3] [--set a.b=v ...] [--per-gpu K]
                           [--max-queued N] [--dry-run] [sbatch options as --option=value]
    realax utils ids <config> [--seeds 0-4] [--where key=value ...] [--set a.b=v ...]
    realax ui [--project DIR] [--host 127.0.0.1] [--port 8000] [--no-browser]

run:
  Runs every sweep combo x every seed of --seeds (default 0), one after the other. Finished runs
  are skipped and interrupted ones resume from their last checkpoint, so the same command also adds
  seeds / sweep values, or extends runs (higher `train_steps`).
  --seeds "0-4" | "0,3"  seeds to run (default 0)
  --combo I | "1,3"      only these sweep combos (see --list, or `realax utils ids`)
  --task-id T            a single run (default: $SLURM_ARRAY_TASK_ID if set, unless --seeds or
                         --combo is given): combo = T % n_combos, seed = T // n_combos
  --set a.b=v ...        override config entries; recorded in config.yaml. Mostly for debugging:
                         a change of protocol deserves its own config.
  --list                 print the sweep combos and exit
  --smoke                2 steps of every combo + checkpoint reload, in a temporary folder

eval:
  Runs the `evals` of the config on the checkpoints of existing runs (at the steps where they are
  due; earlier results of the same evaluation and step are replaced), and its `final` scripts on
  the last checkpoint of finished runs. Only `evals` / `final` may differ from the runs' configs.
  Checkpoints removed by `keep_last` cannot be evaluated.
  --only NAME ...        only these evaluations / scripts (names: `name`, default `which`)
  --no-final             no end-of-training scripts
  --force                also runs marked running (a killed job leaves that status)

utils ids:
  Table of the task ids (sweep combo x seed) of a config, with the status of each run (done,
  running, failed), and the commands launching the selected runs. Task id = seed * n_combos + combo.
  --seeds "0-4"          seeds (columns, default 0)
  --where key=value ...  only the combos where a swept entry has this value (key: dotted path or
                         its last part, e.g. popsize=16; included files match by path or name)

ui:
  Web page of the project (of --project, default: the current folder): experiments, runs, metric
  curves, notes (editable). Needs the ui extra (realax[ui]). On a cluster: run it on the login
  node and forward the port (ssh -L 8000:localhost:8000 <host>).

Output: <data>/<xx>/<cfg>/[<combo>/]seed_<N>/ (layout: realax.experiment.manager). The project
(folders, modules registering its components) is read from the [tool.realax] table of the nearest
pyproject.toml above the config; --import adds modules.
"""
import argparse, os, sys
from pathlib import Path


def _common(p: argparse.ArgumentParser):
    p.add_argument("config", type=Path)
    p.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--import", dest="imports", action="append", default=[], metavar="MODULE",
                   help="extra module registering components (repeatable)")


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(prog="realax", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run (or resume) the runs of a config")
    _common(run)
    run.add_argument("--seeds", default=None)
    run.add_argument("--combo", default=None, help='sweep combo indices, e.g. 1 or "1,3" or 0-2')
    run.add_argument("--task-id", type=int, default=None)
    run.add_argument("--list", action="store_true")
    run.add_argument("--smoke", action="store_true")

    ev = sub.add_parser("eval", help="run the evals / final scripts of a config on existing runs")
    _common(ev)
    ev.add_argument("--seeds", default=None)
    ev.add_argument("--combo", default=None, help='sweep combo indices, e.g. 1 or "1,3" or 0-2')
    ev.add_argument("--only", nargs="*", default=None, metavar="NAME")
    ev.add_argument("--no-final", action="store_true")
    ev.add_argument("--force", action="store_true")

    sb = sub.add_parser("submit", help="submit the runs of a config as a SLURM job array",
                        allow_abbrev=False)
    _common(sb)
    sb.add_argument("--seeds", default="0")
    sb.add_argument("--combos", default=None, help="sweep combo indices (default all), e.g. 1,3,5 or 0-5")
    sb.add_argument("--per-gpu", type=int, default=1)
    sb.add_argument("--max-queued", type=int, default=None)
    sb.add_argument("--poll", type=int, default=120)
    sb.add_argument("--dry-run", action="store_true", help="print the script and the sbatch command only")

    ut = sub.add_parser("utils", help="experiment utilities")
    ut_sub = ut.add_subparsers(dest="utility", required=True)
    ids = ut_sub.add_parser("ids", help="task ids (combo x seed) of a config, with run statuses")
    ids.add_argument("config", type=Path)
    ids.add_argument("--seeds", default="0")
    ids.add_argument("--where", nargs="*", default=[], metavar="KEY=VALUE")
    ids.add_argument("--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE")

    web = sub.add_parser("ui", help="web interface of the project (experiments, curves, notes)")
    web.add_argument("--project", type=Path, default=None, help="project folder (default: current folder)")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8000)
    web.add_argument("--no-browser", action="store_true", help="do not open a browser tab")

    args, unknown = parser.parse_known_args(argv)
    if args.command == "ui":
        if unknown:
            parser.error(f"unrecognized arguments: {' '.join(unknown)}")
        from .project import find_project
        from ..ui.server import serve
        serve(find_project(args.project), args.host, args.port, open_browser=not args.no_browser)
        return
    if args.command == "utils":
        if unknown:
            parser.error(f"unrecognized arguments: {' '.join(unknown)}")
        from .utils import ids as ids_text
        try:
            print(ids_text(args.config, args.seeds, args.where, args.overrides))
        except ValueError as e:
            sys.exit(f"realax: {e}")
        return
    if args.command in ("run", "eval") and unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")

    from .runner import ConfigChanged, plan, run_experiment, smoke_test
    try:
        if args.command == "eval":
            from .evaluation import evaluate_experiment
            try:
                evaluate_experiment(args.config, args.seeds, args.combo, args.overrides, args.imports,
                                    args.only, not args.no_final, args.force)
            except ValueError as e:
                sys.exit(f"realax: {e}")
        elif args.command == "submit":
            os.environ.setdefault("JAX_PLATFORMS", "cpu")   # login node: components are only imported
            from .slurm import submit
            submit(args.config, args.seeds, args.combos, args.overrides, args.imports, args.per_gpu,
                   args.max_queued, args.poll, args.dry_run, unknown)
        elif args.list:
            print(plan(args.config, args.seeds, args.combo, args.task_id, args.overrides, args.imports).describe())
        elif args.smoke:
            smoke_test(args.config, args.overrides, args.imports)
        else:
            run_experiment(args.config, args.seeds, args.combo, args.task_id, args.overrides, args.imports)
    except ConfigChanged as e:
        sys.exit(f"realax: {e}")


if __name__ == "__main__":
    main()
