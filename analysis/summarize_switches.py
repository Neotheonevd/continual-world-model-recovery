"""Compare success and adaptation delay after the hidden switch in S15."""

import json
from pathlib import Path

import numpy as np

from summarize_pusht import outcome, pair, read


def recovery_time(results, mode, switch_at=15):
    watches = [np.asarray(r["still_active"], dtype=bool) for r in results]
    decisions = [np.asarray(r["routes"]) for r in results]
    stages = np.arange(5, 50, 5)
    switch_row = int(np.flatnonzero(stages == switch_at)[0])
    active = 0
    late = []
    arrivals = {int(t): 0 for t in stages[switch_row:]}
    for watch, decision in zip(watches, decisions):
        active += int(watch[switch_row].sum())
        for i in np.flatnonzero(watch[switch_row]):
            index = np.flatnonzero(watch[switch_row:, i] & (decision[switch_row:, i] == mode))
            if len(index):
                t = int(stages[switch_row + index[0]])
                late.append(t - switch_at)
                arrivals[t] += 1
    return {"active_before_switch": active, "correct_model_chosen_while_active": len(late),
            "median_delay_among_identified": float(np.median(late)) if late else None,
            "counts_at_first_correct_t": arrivals}


def direction(rows, target, result_label):
    trials = [r[result_label]["methods"] for r in rows]
    method = {k: [v[k] for v in trials] for k in trials[0]}
    observed = {k: [item["outcomes"] for item in cases] for k, cases in method.items()}
    return {"success": {k: outcome(values) for k, values in observed.items()},
            "recovery_time": {k: recovery_time(values, target) for k, values in method.items()},
            "paired": {f"{k}_vs_{b}": pair(observed[b],observed[k])
                       for k in ("decay","cusum") for b in ("fixed","cumulative")},
            "witnessed_scenarios": sum(len(r[result_label]["witness_steps"]) for r in rows)}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    summary = {}
    for task in ("pusht","reacher"):
        rows = list(read(root / "runs" / f"S15-{task}-switch"))
        if rows:
            summary[task] = {"seeds": len(rows), "total_seconds": sum(r["seconds"] for r in rows),
                             "peak_cuda_bytes": max(r["peak_cuda_bytes"] or 0 for r in rows),
                             **{label:direction(rows,i,label) for i,label in ((1,"old_to_new"),(0,"new_to_old"))}}
    (root / "analysis" / "visual_switches.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
