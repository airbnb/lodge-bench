"""Aggregate LODGE-Bench results the way the published tables are computed.

Input is one or more independent runs, each the list ``run_catalog`` returns (one result per task,
``{task_id, metrics, ...}`` or ``{task_id, error}``), plus the task records for the scope lookup.

- Per run: each metric's mean over the run's scored episodes, overall (pooled over every task in the
  run) and per ``geo_search_scope_type``.
- Across runs: the mean and the sample standard deviation (n - 1) of those per-run means, with
  ``n_runs``, the number of runs that had a scored episode for it. With one run the standard deviation
  is None. A run whose episodes in a group all errored contributes nothing there, so check ``n_runs``.
- Errored episodes are excluded from the denominators by default, as in the published tables; pass
  ``errors="zero"`` to count them as failures instead. Their counts are always reported, so a result
  with excluded episodes is never mistaken for a complete one.

Metrics stay in ``[0, 1]`` unless ``paper_units=True``, which reports them in the tables' units:
percentages, ``chosen_listing_fit`` on 0-5 and ``geo_search_scope_adaptation`` on 0-2.
"""

from __future__ import annotations

import statistics

from .evaluators.metrics import METRICS

# Multiplier from a [0, 1] metric to the published table's unit; every other metric is a percentage.
PAPER_SCALE = {"chosen_listing_fit": 5, "geo_search_scope_adaptation": 2}

ERROR_MODES = ("exclude", "zero")


def _scope(task: dict) -> str:
    g = task.get("hidden_goal") or {}
    return g.get("search_scope_type") or g.get("location_flexibility") or "unknown"


def _metric_names(runs: list[list[dict]]) -> list[str]:
    """Every metric present in a scored result, the leaderboard metrics first."""
    seen = {m for run in runs for r in run if "error" not in r for m in r.get("metrics", {})}
    return [m for m in METRICS if m in seen] + sorted(seen - set(METRICS))


def _mean_sd(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "sd": None, "n_runs": 0}
    return {
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else None,
        "n_runs": len(values),
    }


def _one_run(run: list[dict], scope_of: dict, names: list[str], errors: str) -> dict:
    """{group: {metrics: {name: mean}, n: scored episodes, n_errors: errored episodes}}."""
    rows: dict = {"overall": []}
    for r in run:
        rows["overall"].append(r)
        rows.setdefault(scope_of[r["task_id"]], []).append(r)
    out = {}
    for group, results in rows.items():
        errs = [r for r in results if "error" in r]
        scored = [r for r in results if "error" not in r]
        means = {}
        for m in names:
            vals = [float(r["metrics"][m]) for r in scored if m in r.get("metrics", {})]
            if errors == "zero":
                vals += [0.0] * len(errs)
            if vals:
                means[m] = statistics.fmean(vals)
        out[group] = {"metrics": means, "n": len(scored), "n_errors": len(errs)}
    return out


def aggregate(
    runs: list[list[dict]] | list[dict],
    tasks: list[dict],
    *,
    errors: str = "exclude",
    paper_units: bool = False,
) -> dict:
    """Summarize ``runs`` (a list of ``run_catalog`` outputs, or one output) over ``tasks``.

    Returns ``{n_runs, errors, summary, per_run}``: ``summary[group][metric]`` is ``{mean, sd, n_runs}`` across
    runs, and ``per_run[i][group]`` holds run ``i``'s means plus its ``n`` / ``n_errors``. Groups are
    ``overall`` and each scope type present. Every run must cover the same task ids, so runs that
    sampled different tasks are not silently mixed.
    """
    if errors not in ERROR_MODES:
        raise ValueError(f"errors={errors!r}; use one of {ERROR_MODES}")
    if runs and isinstance(runs[0], dict):
        runs = [runs]
    if not runs:
        raise ValueError("no runs to aggregate")
    scope_of = {t["task_id"]: _scope(t) for t in tasks}
    task_sets = []
    for i, run in enumerate(runs):
        ids = [r["task_id"] for r in run]
        if len(ids) != len(set(ids)):
            raise ValueError(f"run {i} has duplicate task ids")
        unknown = set(ids) - scope_of.keys()
        if unknown:
            raise ValueError(f"run {i} has task ids not in tasks: {sorted(unknown)[:3]}")
        task_sets.append(frozenset(ids))
    if any(s != task_sets[0] for s in task_sets):
        raise ValueError("runs cover different task sets; aggregate runs of the same selection")

    names = _metric_names(runs)
    per_run = [_one_run(run, scope_of, names, errors) for run in runs]
    groups = ["overall"] + sorted(g for g in per_run[0] if g != "overall")
    summary = {
        g: {
            m: _mean_sd([pr[g]["metrics"][m] for pr in per_run if m in pr[g]["metrics"]])
            for m in names
        }
        for g in groups
    }
    if paper_units:
        for g in groups:
            for m, stat in summary[g].items():
                k = PAPER_SCALE.get(m, 100)
                for s in ("mean", "sd"):
                    if stat[s] is not None:
                        stat[s] *= k
    return {"n_runs": len(runs), "errors": errors, "summary": summary, "per_run": per_run}


def format_stat(stat: dict, digits: int = 1) -> str:
    """``mean ± sd`` as in the published tables (just the mean when there is one run)."""
    if stat["mean"] is None:
        return "n/a"
    if stat["sd"] is None:
        return f"{stat['mean']:.{digits}f}"
    return f"{stat['mean']:.{digits}f} ± {stat['sd']:.{digits}f}"
