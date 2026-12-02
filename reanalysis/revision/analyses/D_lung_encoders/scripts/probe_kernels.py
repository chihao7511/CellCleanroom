"""Pinned scientific kernels for probes and scoring, loaded as unmodified function ASTs.

Sources (read-only, SHA-256 pinned; the same files/functions the skin production used):
  external_annotation_v2/core.py       select_panel, count_features, score
  external_annotation_v2/summarize.py  matched, interval
  external_annotation_v2/replay.py     independent_scores, manual_predict
  skin_annotation_production_v2/pipeline.py  subtract, endpoint
  external_scale_v2/evaluation_freeze/PROBE_ENVIRONMENT.json  classifier/scaler parameters, versions
"""
import ast
import hashlib
import importlib.metadata
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REV = HERE.parent.parents[1]
PINS = {
    "external_annotation_v2/core.py": "0736927dcf12190209e0b5e94720ef369161bcf5660103099a389aaa3778c75c",
    "external_annotation_v2/summarize.py": "6d82598154b5ffe3fac1b14023e2a96f46237a6f75c3083fa0a3c2826a1010a1",
    "external_annotation_v2/replay.py": "44b80ceaf6504b5fed9ec9f658afdfebe829f30d68bcfd6fa3710121ad4bbc0a",
    "skin_annotation_production_v2/pipeline.py": "0c49064fb864af9cacfc5014d6ae842652fce8a1c238b2219778fd00d565d211",
    "external_scale_v2/evaluation_freeze/PROBE_ENVIRONMENT.json": "95c7e82d1e953861debd7dac77f8fd75eea857249e27f3790427a860c3f6dfdb",
}


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _load(relative, names, namespace):
    path = REV / relative
    need(sha(path) == PINS[relative], "Pinned kernel source changed: " + relative)
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    need({node.name for node in nodes} == set(names), "Missing pinned function in " + relative)
    need(all(not node.decorator_list for node in nodes), "Unexpected decorator")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


@lru_cache(None)
def core():
    return _load("external_annotation_v2/core.py", ("select_panel", "count_features", "score"), {"need": need, "Counter": Counter})


@lru_cache(None)
def summary():
    return _load("external_annotation_v2/summarize.py", ("matched", "interval"), {"need": need, "Counter": Counter})


@lru_cache(None)
def independent():
    return _load("external_annotation_v2/replay.py", ("independent_scores", "manual_predict"), {"need": need, "Counter": Counter})


@lru_cache(None)
def skin_statistics():
    import numpy as np
    import pandas as pd
    inherited = SimpleNamespace(core=core, summary=summary)
    namespace = dict(np=np, pd=pd, inherited=inherited, c=SimpleNamespace(need=need))
    return _load("skin_annotation_production_v2/pipeline.py", ("subtract", "endpoint"), namespace)


@lru_cache(None)
def environment():
    relative = "external_scale_v2/evaluation_freeze/PROBE_ENVIRONMENT.json"
    need(sha(REV / relative) == PINS[relative], "Probe environment record changed")
    return json.loads((REV / relative).read_text())


def validate_environment():
    expected = environment()["versions"]
    actual = {p: importlib.metadata.version(p) for p in expected}
    need(actual == expected, "Probe package versions differ from the skin/HIHA probe environment: " + json.dumps(actual))
    return actual
