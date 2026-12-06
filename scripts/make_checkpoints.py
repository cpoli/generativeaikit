"""Regenerate the bundled checkpoints in ``generativeaikit/_checkpoints/`` (PLAN.md, D7).

Each ``scripts/checkpoints/<domain>.py`` defines

.. code-block:: python

    def build(seed: int) -> dict[str, dict[str, numpy.ndarray]]:
        '''Train and return {slug: {array name: array}}.'''

and this script writes ``generativeaikit/_checkpoints/<domain>_<slug>.npz`` for every
slug, recording the seed and ``generativeaikit.__version__`` in each file, then checks
the 5 MB total. Usage::

    python scripts/make_checkpoints.py            # every domain
    python scripts/make_checkpoints.py scaling    # one domain
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import generativeaikit
from generativeaikit import _checkpoints

SCRIPTS = Path(__file__).resolve().parent / "checkpoints"


def discover(directory: Path = SCRIPTS) -> dict[str, Path]:
    """Map each domain to its ``scripts/checkpoints/<domain>.py``."""
    return {p.stem: p for p in sorted(directory.glob("*.py")) if not p.stem.startswith("_")}


def run(domain: str, path: Path, seed: int) -> list[Path]:
    """Run one domain's ``build(seed)`` and save every checkpoint it returns."""
    spec = importlib.util.spec_from_file_location(f"_checkpoint_{domain}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    built = module.build(seed)
    return [
        _checkpoints.save(
            f"{domain}_{slug}", arrays, seed=seed, version=generativeaikit.__version__
        )
        for slug, arrays in built.items()
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("domains", nargs="*", help="domains to rebuild (default: all)")
    parser.add_argument("--seed", type=int, default=generativeaikit.DEFAULT_SEED)
    args = parser.parse_args(argv)
    scripts = discover()
    unknown = sorted(set(args.domains) - set(scripts))
    if unknown:
        parser.error(f"no scripts/checkpoints/<domain>.py for: {', '.join(unknown)}")
    chosen = args.domains or list(scripts)
    if not chosen:
        print("no checkpoint scripts in scripts/checkpoints/; nothing to do")
        return 0
    for domain in chosen:
        for path in run(domain, scripts[domain], args.seed):
            print(f"{path.name}: {path.stat().st_size} bytes")
    total = sum(p.stat().st_size for p in _checkpoints.DIRECTORY.glob("*.npz"))
    print(f"total: {total} bytes")
    if total > _checkpoints.MAX_TOTAL_BYTES:
        print(f"over the {_checkpoints.MAX_TOTAL_BYTES}-byte total limit", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
