# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Link evaluation configurations and older tabular evidence to a numeric snapshot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orjson
from accuracy_archive import ROOT, discover
from cap_panels import read, save


def lookup(name):
    path = ROOT / name
    cfg = orjson.loads(path.read_bytes())
    if isinstance(cfg, list):
        return name, "list", ""
    target = cfg.get("output", "")
    if not isinstance(target, str) or not target:
        return name, "other", ""
    output = Path(target)
    if output.is_relative_to(ROOT):
        output = output.relative_to(ROOT)
    if output.is_absolute():
        return name, "relocated", ""
    return name, "config", str(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--paths", nargs="+", type=Path)
    args = parser.parse_args()
    files = (x for p in args.paths for x in p.read_text().splitlines()) if args.paths else discover()
    configs = sorted(f for f in files if f.endswith("/evaluation.json"))
    rows = {r["path"]: r for r in read(args.out / "manifest.csv")}
    output = []
    with ThreadPoolExecutor(8) as pool:
        for name, kind, dest in pool.map(lookup, configs):
            row = rows.get(dest, {})
            output.append(
                dict(path=name, kind=kind, target=dest, key=row.get("key", ""), status=row.get("status", "unlinked"))
            )
    save(args.out, "configurations", output)


if __name__ == "__main__":
    main()
