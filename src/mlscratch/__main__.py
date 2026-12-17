"""Command line: list the animations or render them to mp4.

    python -m mlscratch list
    python -m mlscratch render <name|all> [--out media] [--fast]
"""

import argparse
import sys
from pathlib import Path

import matplotlib

from .registry import SIMULATIONS

ALL = "all"
EXIT_USAGE = 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlscratch", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show every animation")
    render = sub.add_parser("render", help="render animations to mp4")
    render.add_argument("names", nargs="+", help=f"animation names, or '{ALL}'")
    render.add_argument("--out", type=Path, default=Path("media"), help="output folder")
    render.add_argument("--fast", action="store_true", help="tiny sizes, for a quick check")
    return parser


def _resolve(names: list[str]) -> list[str]:
    if ALL in names:
        return list(SIMULATIONS)
    unknown = [n for n in names if n not in SIMULATIONS]
    if unknown:
        valid = ", ".join([*SIMULATIONS, ALL])
        raise SystemExit(f"unknown animation: {', '.join(unknown)}. Choose from: {valid}")
    return names


def _list() -> int:
    width = max(map(len, SIMULATIONS))
    for sim in SIMULATIONS.values():
        print(f"{sim.name:<{width}}  {sim.description}")
    return 0


def _render(names: list[str], out: Path, fast: bool) -> int:
    matplotlib.use("Agg")
    from .render import save
    from .style import apply_style

    apply_style()
    for name in names:
        path = save(SIMULATIONS[name].build(fast), out / f"{name}.mp4")
        print(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "list":
        return _list()
    try:
        names = _resolve(args.names)
    except SystemExit as err:
        print(err, file=sys.stderr)
        return EXIT_USAGE
    return _render(names, args.out, args.fast)


if __name__ == "__main__":
    sys.exit(main())
