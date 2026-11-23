"""Command line:  python -m tvexp {inspect,estimate,run,analyze,all} --config configs/experiment.yaml"""
from __future__ import annotations

import argparse
import logging

from .run import load_yaml


def main(argv=None):
    p = argparse.ArgumentParser(prog="tvexp")
    p.add_argument("command", choices=["inspect", "estimate", "run", "analyze", "all"])
    p.add_argument("--config", default="configs/experiment.yaml")
    p.add_argument("--models", nargs="*", help="run only these model names")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_yaml(a.config)
    if a.command == "inspect":
        from .data import inspect
        inspect(load_yaml(cfg["datasets_config"]))
    elif a.command == "estimate":
        from .run import estimate
        estimate(cfg)
    if a.command in ("run", "all"):
        from .run import run
        run(cfg, a.models)
    if a.command in ("analyze", "all"):
        from .analysis import analyze
        analyze(cfg.get("output_dir", "results"), B=a.bootstrap, seed=cfg.get("seed", 0), make_plots=not a.no_plots)


if __name__ == "__main__":
    main()
