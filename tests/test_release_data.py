"""Frozen-release checks for every directory under data/releases/.

Each release must validate (coherent + solvable), agree with its stats.json, and match SHA256SUMS.
"""

import hashlib
import json
from pathlib import Path

import pytest
from lodge_bench.envs.stays.validate import validate

RELEASES = Path(__file__).resolve().parent.parent / "data" / "releases"
DIRS = sorted(p for p in RELEASES.iterdir() if p.is_dir() and (p / "catalog.json").exists())


def _load(path):
    return json.loads(Path(path).read_text())


@pytest.mark.parametrize("d", DIRS, ids=lambda p: p.name)
def test_release_is_coherent_and_solvable(d):
    assert validate(d / "catalog.json", d / "tasks.json") == []


@pytest.mark.parametrize("d", DIRS, ids=lambda p: p.name)
def test_release_matches_stats(d):
    catalog, tasks, stats = (_load(d / n) for n in ("catalog.json", "tasks.json", "stats.json"))
    base = [t for t in tasks if t["hidden_goal"]["location_specificity"] == "none"]
    assert stats["listings"] == len(catalog)
    assert stats["tasks_total"] == len(tasks)
    assert stats["base_goals"] == len(base)


@pytest.mark.parametrize("d", DIRS, ids=lambda p: p.name)
def test_release_checksums(d):
    for line in (d / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(None, 1)
        assert hashlib.sha256((d / name.strip().lstrip("*")).read_bytes()).hexdigest() == digest, (
            name
        )
