# Copyright 2026 MirrorOPD-verl contributors
# SPDX-License-Identifier: Apache-2.0
"""Extract local paper HTML, retaining MathML alternative text; no downloads."""

import argparse
from pathlib import Path

from lxml import html


def extract(source):
    root = html.fromstring(Path(source).read_bytes())
    for node in root.xpath("//math"):
        node.text = " $" + node.get("alttext", "") + "$ "
        for child in list(node):
            node.remove(child)
    for node in root.xpath("//script|//style"):
        node.drop_tree()
    articles = root.xpath("//article")
    root = articles[0] if articles else root
    return "\n\n".join(
        " ".join(node.text_content().split())
        for node in root.xpath(
            ".//*[self::h1 or self::h2 or self::h3 or self::h4 or self::p or self::table or self::figcaption]"
        )
        if not node.xpath("ancestor::table|ancestor::figcaption")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for source in sorted(args.directory.glob("*.html")):
        source.with_suffix(".txt").write_text(extract(source))


if __name__ == "__main__":
    main()
