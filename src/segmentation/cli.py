"""Command line: ``python -m segmentation generate`` and ``python -m segmentation run``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .datasets import load_table
from .report import render, run_analysis, summarize, write_outputs
from .spec import FeatureSpec
from .synthetic import generate, write_dataset


def _generate(args: argparse.Namespace) -> None:
    spec = FeatureSpec.from_csv(args.spec) if args.spec else FeatureSpec.default()
    config = PipelineConfig.from_json(args.config) if args.config else PipelineConfig.default()
    data = generate(args.seed, args.population_rows, args.customer_rows, spec, config)
    paths = write_dataset(data, args.out)
    print(
        f"Wrote {len(data.population):,} population rows and {len(data.customers):,} customer rows "
        f"({data.population.shape[1]} columns, seed {args.seed}) to {Path(args.out)}/"
    )
    for path in paths.values():
        print(f"  {path.name}")


def _load_truth(path: Path) -> dict[str, np.ndarray] | None:
    """Planted segment names per row, if the data came from the generator."""
    if not path.exists():
        return None
    truth = pd.read_csv(path)
    return {
        name: group.sort_values("row")["segment"].to_numpy()
        for name, group in truth.groupby("dataset")
    }


def _run(args: argparse.Namespace) -> None:
    data = Path(args.data)
    spec = FeatureSpec.from_csv(args.spec) if args.spec else FeatureSpec.default()
    config = PipelineConfig.from_json(args.config) if args.config else PipelineConfig.default()
    population = load_table(data / "population.csv", spec)
    customers = load_table(data / "customers.csv", spec)
    result = run_analysis(population, customers, spec, config, track=not args.no_memory)
    summary = summarize(result, _load_truth(data / "planted_segments.csv"))
    folder = write_outputs(result, summary, args.out)
    print(render(summary))
    print(f"\nSaved tables and summary.json to {folder}/")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segmentation",
        description="Find which population segments are over-represented among customers.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write a synthetic population and customer dataset")
    gen.add_argument("--out", default="data", help="output folder (default: data)")
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--population-rows", type=int, default=40_000)
    gen.add_argument("--customer-rows", type=int, default=10_000)
    gen.add_argument("--spec", help="feature spec CSV (default: bundled spec)")
    gen.add_argument("--config", help="pipeline JSON (default: bundled config)")
    gen.set_defaults(handler=_generate)

    run = sub.add_parser("run", help="fit on the population, apply to customers, compare")
    run.add_argument("--data", default="data", help="folder with population.csv and customers.csv")
    run.add_argument("--out", default="results", help="output folder (default: results)")
    run.add_argument("--spec", help="feature spec CSV (default: bundled spec)")
    run.add_argument("--config", help="pipeline JSON (default: bundled config)")
    run.add_argument("--no-memory", action="store_true", help="skip tracemalloc peak-memory tracking")
    run.set_defaults(handler=_run)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)
