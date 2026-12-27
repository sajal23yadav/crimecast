"""Command line. `python -m crimecast --help`."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

from .config import BACKTEST, CRIME_TYPES, DEFAULT_TARGET, PATHS, BacktestConfig, Paths  # noqa: E402


def _paths(args) -> Paths:
    return Paths(root=Path(args.home)) if args.home else PATHS


def cmd_synth(args) -> int:
    from .ingest.synthetic import generate

    p = _paths(args)
    p.ensure()
    df = generate(n_months=args.months, seed=args.seed)
    df.to_parquet(p.crimes, index=False)
    print(f"{len(df):,} synthetic incidents over {args.months} months -> {p.crimes}")
    print(df.crime_type.value_counts().to_string())
    return 0


def _save_real(p, zips, forces: str, months=None) -> int:
    from .ingest import police_uk

    wanted = tuple(f.strip() for f in forces.split(",") if f.strip())
    df = police_uk.load_zips(zips, wanted, months)
    df.to_parquet(p.crimes, index=False)
    print(f"{len(df):,} located incidents, {df.month.min()} to {df.month.max()} -> {p.crimes}")
    print(df.crime_type.value_counts().to_string())
    if gaps := police_uk.missing_months(df):
        print(f"WARNING: no data published for {', '.join(gaps)}")
    return 0


def cmd_load(args) -> int:
    p = _paths(args)
    p.ensure()
    return _save_real(p, [Path(z) for z in args.zips], args.forces)


def cmd_fetch(args) -> int:
    from .ingest import police_uk

    p = _paths(args)
    p.ensure()
    months = pd.period_range(args.start, periods=args.months, freq="M").astype(str).tolist()
    try:
        zips = police_uk.download(p.raw, months)
    except police_uk.SourceUnavailable as exc:
        print(f"data.police.uk unreachable: {exc}")
        print("run `python -m crimecast synth` to work offline")
        return 2
    return _save_real(p, zips, args.forces, months)


def cmd_prepare(args) -> int:
    from .panel import summarise
    from .pipeline import prepare

    p = _paths(args)
    crimes = pd.read_parquet(p.crimes)
    feats, spec = prepare(crimes, p, target=args.target, holdout=args.holdout)
    print(summarise(pd.read_parquet(p.panel), args.target))
    print(f"features -> {p.features}  (grid cell {spec.cell_m:.0f} m)")
    return 0


def cmd_backtest(args) -> int:
    from .backtest import format_summary, run

    p = _paths(args)
    feats = pd.read_parquet(p.features)
    cfg = BacktestConfig(min_train_months=args.min_train, n_test_months=args.test_months)
    res = run(feats, cfg, models=tuple(args.models.split(",")), verbose=not args.quiet)
    p.reports.mkdir(parents=True, exist_ok=True)
    res.per_month.to_csv(p.reports / "backtest_months.csv", index=False)
    res.summary.to_csv(p.reports / "backtest_summary.csv", index=False)
    if res.importances is not None:
        res.importances.to_csv(p.reports / "feature_importance.csv", index=False)
    print()
    print(format_summary(res, cfg))
    print(f"\nwritten: {p.reports}/backtest_summary.csv")
    return 0


def cmd_allocate(args) -> int:
    from .allocate import compare, top_k
    from .pipeline import RiskMap

    p = _paths(args)
    rm = RiskMap(p)
    scored = rm.score_latest()
    budget = max(1, int(args.coverage * len(scored)))
    plan = top_k(scored, scored["score"].to_numpy(), budget)
    out = p.reports / "patrol_plan.geojson"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan.to_geojson(), indent=1))
    print(f"month {rm.latest_month()}  budget {budget} cells ({args.coverage:.0%} of map)")
    print(compare(scored, scored["score"].to_numpy(), scored, budget).to_string(index=False))
    print(f"\nplan -> {out}")
    return 0


def cmd_audit(args) -> int:
    from .audit import concentration, feedback_simulation

    p = _paths(args)
    panel = pd.read_parquet(p.panel)
    conc = concentration(panel)
    sim = feedback_simulation(panel, rounds=args.rounds, coverage=args.coverage)
    p.reports.mkdir(parents=True, exist_ok=True)
    (p.reports / "audit.json").write_text(
        json.dumps({"concentration": conc, "feedback": sim.to_dict(orient="records")}, indent=2)
    )
    print("recorded-crime concentration")
    for k, v in conc.items():
        print(f"  {k:<24} {v}")
    print("\nfeedback loop (underlying crime held constant; only recording changes)")
    print(sim.to_string(index=False))
    print(f"\nwritten: {p.reports / 'audit.json'}")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from .service.api import create_app

    uvicorn.run(create_app(_paths(args)), host=args.host, port=args.port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser("crimecast", description=__doc__)
    ap.add_argument("--home", default="", help="working directory (default: ./work)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="generate a realistic synthetic dataset (no network)")
    s.add_argument("--months", type=int, default=48)
    s.add_argument("--seed", type=int, default=20261224)
    s.set_defaults(fn=cmd_synth)

    ld = sub.add_parser("load", help="read zips from the data.police.uk custom download page")
    ld.add_argument("zips", nargs="+")
    ld.add_argument("--forces", default="", help="comma-separated, e.g. west-midlands")
    ld.set_defaults(fn=cmd_load)

    f = sub.add_parser("fetch", help="download archives from data.police.uk (over 1 GB each)")
    f.add_argument("--start", default="2023-01", help="YYYY-MM")
    f.add_argument("--months", type=int, default=24)
    f.add_argument("--forces", default="", help="comma-separated, e.g. west-midlands")
    f.set_defaults(fn=cmd_fetch)

    pr = sub.add_parser("prepare", help="grid, panel and features")
    pr.add_argument("--target", default=DEFAULT_TARGET, choices=list(CRIME_TYPES))
    pr.add_argument(
        "--holdout",
        type=int,
        default=BACKTEST.n_test_months,
        help="final months that may not influence which cells are on the map",
    )
    pr.set_defaults(fn=cmd_prepare)

    b = sub.add_parser("backtest", help="rolling-origin evaluation against every baseline")
    b.add_argument("--min-train", type=int, default=BACKTEST.min_train_months)
    b.add_argument("--test-months", type=int, default=BACKTEST.n_test_months)
    b.add_argument("--models", default="lightgbm,torch")
    b.add_argument("--quiet", action="store_true")
    b.set_defaults(fn=cmd_backtest)

    a = sub.add_parser("allocate", help="turn the risk map into a patrol plan")
    a.add_argument("--coverage", type=float, default=0.05)
    a.set_defaults(fn=cmd_allocate)

    au = sub.add_parser("audit", help="concentration and feedback-loop audit")
    au.add_argument("--rounds", type=int, default=6)
    au.add_argument("--coverage", type=float, default=0.05)
    au.set_defaults(fn=cmd_audit)

    sv = sub.add_parser("serve", help="run the HTTP API and map")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8001)
    sv.set_defaults(fn=cmd_serve)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
