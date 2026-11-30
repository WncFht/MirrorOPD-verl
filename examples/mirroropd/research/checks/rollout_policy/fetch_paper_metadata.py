# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Fetch explicitly selected arXiv metadata; writes only the requested output."""

import argparse
import json
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


def fetch(ids):
    namespace = {"a": "http://www.w3.org/2005/Atom"}
    result = {}
    for offset in range(0, len(ids), 15):
        url = "https://export.arxiv.org/api/query?max_results=100&id_list=" + ",".join(ids[offset : offset + 15])
        with urllib.request.urlopen(url, timeout=90) as response:
            root = ET.fromstring(response.read())
        for entry in root.findall("a:entry", namespace):
            url = entry.findtext("a:id", namespaces=namespace)
            if not url or "/abs/" not in url:
                raise ValueError("arXiv returned an invalid entry")
            key = url.split("/abs/", 1)[1].split("v")[0]
            result[key] = {
                "title": " ".join(entry.findtext("a:title", namespaces=namespace).split()),
                "abstract": " ".join(entry.findtext("a:summary", namespaces=namespace).split()),
                "url": url.replace("http:", "https:"),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = fetch(args.ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
