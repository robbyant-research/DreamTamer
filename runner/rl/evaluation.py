"""Condition-matched seed aggregation with explicit worst-seed semantics."""
from collections import defaultdict

import numpy as np


def summarize_seed_panel(rows, *, seeds, worst_metric=None, higher_is_better=False, ddof=0):
    """Select one worst seed per condition; read every metric from that row.

    By default select minimum joint reward. To reproduce maximum-LPIPS or
    maximum-FDCE panels, name that metric explicitly. Use separate summaries
    when a paper table mixes different selection rules.
    """
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct evaluation seeds")
    groups = defaultdict(dict)
    for row in rows:
        key, seed = row["condition_id"], row["seed"]
        if seed in groups[key]:
            raise ValueError(f"Duplicate condition/seed: {key}/{seed}")
        groups[key][seed] = row
    if not groups:
        raise ValueError("Empty seed panel")
    keys = set(rows[0]["metrics"])
    means, variances, worst = [], [], []
    for key, panel in groups.items():
        if set(panel) != set(seeds):
            raise ValueError(f"Incomplete seed panel for {key}")
        ordered = [panel[s] for s in seeds]
        if any(set(row["metrics"]) != keys for row in ordered):
            raise ValueError("All panel rows must contain the same metrics")
        values = np.asarray([[row["metrics"][k] for k in sorted(keys)] for row in ordered])
        scores = np.asarray([row["reward"] if worst_metric is None else row["metrics"][worst_metric] for row in ordered])
        if not np.isfinite(values).all() or not np.isfinite(scores).all():
            raise ValueError("Use an explicitly matched, finite subset for each metric panel")
        selected = scores.argmin() if worst_metric is None or higher_is_better else scores.argmax()
        means.append(values.mean(axis=0))
        variances.append(values.var(axis=0, ddof=ddof))
        worst.append(values[selected])
    names = sorted(keys)
    return dict(conditions=len(groups), seeds=list(seeds),
        worst_selection="minimum_reward" if worst_metric is None else worst_metric,
        mean=dict(zip(names, np.mean(means, axis=0).tolist())),
        variance=dict(zip(names, np.mean(variances, axis=0).tolist())),
        worst=dict(zip(names, np.mean(worst, axis=0).tolist())))
