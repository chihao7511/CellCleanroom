"""Content checks for exported publication-figure SVG files."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from xml.etree import ElementTree


PANEL_SVG = re.compile(r"^Figure\d{2}([A-Z])_v14\.svg$")


def panel_letter_check(svg_paths: list[Path]) -> dict[str, Any]:
    """Require each v14 panel SVG to contain its own panel letter as text."""

    failures: list[str] = []
    checked = 0
    for path in svg_paths:
        match = PANEL_SVG.match(path.name)
        if match is None:
            continue
        checked += 1
        expected = match.group(1)
        try:
            root = ElementTree.parse(path).getroot()
        except (ElementTree.ParseError, OSError):
            failures.append(f"{path.name}:invalid_svg")
            continue
        text_nodes = {
            "".join(element.itertext()).strip()
            for element in root.iter()
            if element.tag.rsplit("}", 1)[-1] == "text"
        }
        if expected not in text_nodes:
            failures.append(f"{path.name}:missing_{expected}")
    return {"pass": not failures, "files_checked": checked, "failures": failures}
