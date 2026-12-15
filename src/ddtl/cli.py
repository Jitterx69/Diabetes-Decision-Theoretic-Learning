"""Command-line entry point. Run from the project root."""

import argparse
import json
from pathlib import Path

from .io import config, environment, run, write
from .report import latest
from .validation import validate

COMMANDS = [
    "feature-sensitivity",
    "duplicate-sensitivity",
    "demographics",
    "calibration",
    "diagnostics",
    "audit",
    "acquire",
    "validate-data",
    "harmonize",
    "historical",
    "train",
    "benchmark-models",
    "optimize",
    "internal",
    "freeze",
    "external",
    "ablation",
    "stress",
    "comorbidity",
    "explain",
    "reliance",
    "smoke",
    "analytical",
    "monte-carlo",
    "benchmark",
    "figures",
    "manuscript-tables",
    "survey-joint",
    "survey",
    "full-cdf",
]
SYNTHETIC = {"smoke", "benchmark", "stress"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--profile", choices=["smoke", "development", "publication"], default="development")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--extended", action="store_true", help="Historical CV and imbalance comparisons")
    parser.add_argument("--source", type=Path, help="Explicit upstream run directory")
    parser.add_argument("--dataset", choices=["all", "historical", "2015", "2019", "2023"], default="all")
    parser.add_argument("--local", type=Path, help="Existing immutable ZIP for one dataset")
    parser.add_argument(
        "--budget", type=int, default=90, help="Total solver benchmark wall-clock budget in seconds"
    )
    args = parser.parse_args(argv)
    cmd = args.command
    cfg = {p.stem: config(p.stem) for p in Path("configs").glob("*.yaml")}
    validate(cfg)
    if cmd == "diagnostics":
        import platform
        import shutil

        import psutil

        print(
            json.dumps(
                {
                    **environment(),
                    "machine": platform.machine(),
                    "cpu": psutil.cpu_count(),
                    "ram": psutil.virtual_memory().total,
                    "disk_free": shutil.disk_usage(".").free,
                    "gpu_tool": shutil.which("nvidia-smi"),
                },
                indent=2,
            )
        )
        return
    if cmd == "audit":
        print("Configuration and source dictionary validated.")
        print(Path("docs/MATHEMATICAL_AUDIT.md").read_text())
        return
    if cmd == "acquire":
        from data_engineering.sources import SOURCE, acquire

        if args.local and args.dataset == "all":
            parser.error("--local requires a single --dataset")
        for key in SOURCE if args.dataset == "all" else [args.dataset]:
            acquire(key, args.local)
        return
    options = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("command", "profile")
    }
    kind = "Synthetic numerical result" if cmd in SYNTHETIC else "Newly computed empirical result"
    if cmd in ("monte-carlo", "full-cdf"):
        kind = "Monte Carlo simulation result"
    if cmd == "analytical":
        kind = "Analytical mathematical result"
    with run(cmd, args.profile, kind, options) as (out, cfg):
        if cmd == "validate-data":
            from data_engineering.sources import SOURCE, acquire, historical

            for key in SOURCE:
                acquire(key)
            d, cross = historical(cfg["historical_replication"])
            cross.to_csv(out / "response_crosswalk.csv")
            write(out / "identity.json", {"rows": len(d), "columns": list(d)})
        elif cmd == "harmonize":
            from data_engineering.partitions import prepare

            prepare(out, cfg)
        elif cmd == "historical":
            from historical_replication.benchmark import execute

            execute(
                out, cfg, args.models or ["lr", "tree", "xgb", "lgb", "rf", "mlp", "stack"], args.extended
            )
        elif cmd in ("train", "benchmark-models"):
            from .development import learning

            names = (
                cfg["model_search"]["architectures"] if cmd == "benchmark-models" else ["xgb", "lr", "lgb"]
            )
            learning(out, cfg, args.models or names)
        elif cmd == "feature-sensitivity":
            from .sensitivity import feature_sets

            feature_sets(out, cfg)
        elif cmd == "duplicate-sensitivity":
            from .sensitivity import partitions

            partitions(out, cfg)
        elif cmd == "demographics":
            from .sensitivity import demographic_audit

            demographic_audit(out, cfg, args.source or latest("internal"))
        elif cmd == "calibration":
            from calibration.diagnostics import execute

            execute(out, cfg, args.source or latest("train"))
        elif cmd == "optimize":
            from .development import policy

            policy(out, cfg, args.source or latest("train"))
        elif cmd in ("freeze", "internal", "external"):
            from .development import evaluate
            from .lock import external, freeze

            if cmd == "external":
                external(out, cfg)
            else:
                p = (args.source or latest("optimize")) / "policy.json"
                if cmd == "freeze":
                    freeze(out, cfg, p)
                else:
                    meta = json.loads(p.read_text())
                    model = Path(meta["training_path"]) / (cfg["model_search"]["primary"] + ".joblib")
                    evaluate(out, cfg, model, p)
        elif cmd == "ablation":
            from .ablation import execute

            execute(out, cfg, args.source or latest("optimize"))
        elif cmd == "stress":
            from .stress import scenario_truth, stress

            scenario_truth(out, cfg["monte_carlo"])
            stress(out, cfg["monte_carlo"])
        elif cmd == "comorbidity":
            from comorbidity.marginal_regression import execute

            execute(out, cfg)
        elif cmd == "explain":
            from explainability.importance import execute

            execute(out, cfg, args.source or latest("historical"))
        elif cmd == "reliance":
            from .stress import reliance

            p = args.source or latest("optimize")
            reliance(out, cfg, Path(json.loads((p / "policy.json").read_text())["training_path"]), p)
        elif cmd == "smoke":
            from .smoke import smoke

            smoke(out, cfg)
        elif cmd == "analytical":
            from .analytical import analytical
            from .figures import figures

            analytical(out, cfg["monte_carlo"])
            figures(out, out)
        elif cmd == "monte-carlo":
            from .simulation import monte_carlo
            from .stress import scenario_truth

            scenario_truth(out, cfg["monte_carlo"])
            monte_carlo(out, cfg["monte_carlo"], args.profile)
        elif cmd == "full-cdf":
            from .continuous_mc import execute

            execute(out, cfg["monte_carlo"], args.profile)
        elif cmd == "benchmark":
            from .benchmark import benchmark

            benchmark(out, cfg["monte_carlo"], args.profile, args.budget)
        elif cmd == "figures":
            from .extended_figures import extended
            from .figures import figures

            figures(out, latest("analytical"))
            sources = {}
            for name in [
                "historical",
                "reliance",
                "train",
                "optimize",
                "ablation",
                "internal",
                "external",
                "explain",
                "comorbidity",
                "benchmark",
                "monte-carlo",
            ]:
                try:
                    sources[name] = latest(
                        name, "publication" if name in ("benchmark", "monte-carlo") else None
                    )
                except FileNotFoundError:
                    continue
            extended(out, sources)
        elif cmd == "survey-joint":
            from .survey import joint

            joint(out, cfg)
        elif cmd == "survey":
            from .survey import execute

            execute(out, cfg)
        else:
            from .report import report

            report(out)


if __name__ == "__main__":
    main()
