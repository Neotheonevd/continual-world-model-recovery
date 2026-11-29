"""Score matched decision interventions and their scene-held-out diagnostic value."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def stop_time(value, deadline):
    return min(value if value is not None else deadline + 1, deadline + 1)


def statistics(record, deadline):
    labels, scenes, predictors, trends = [], [], [], []
    repeated = []
    summary = {}
    for step in record["probe_steps"]:
        if step >= deadline:
            continue
        count = 0
        rows = {str(block): dict(early=0, late=0, ref_only=0, update_only=0, delta=0) for block in record["blocks"]}
        for scene in record["results"]:
            decision = scene["decisions"].get(str(step))
            if decision is None:
                continue
            count += 1
            old = stop_time(decision["reference_first"], deadline)
            changes = []
            for block in rows:
                changed = stop_time(decision["replacements"][block], deadline)
                change = changed - old
                rows[block]["early"] += change < 0
                rows[block]["late"] += change > 0
                rows[block]["ref_only"] += old <= deadline < changed
                rows[block]["update_only"] += changed <= deadline < old
                rows[block]["delta"] += change
                changes.append(change)
            predictors.append((step, np.log1p(max(decision["actor_kl"], 0)), decision["command_distance"], old - step))
            trends.append(changes)
            if record.get("equal_budget_reference"):
                repeated.append([stop_time(value, deadline) - old for value in decision["reference_repetitions"]])
            labels.append(stop_time(scene["native_candidate_first"], deadline) > deadline)
            scenes.append(scene["scene_seed"])
        summary[str(step)] = dict(states=count, blocks=rows)

    known, measured = np.asarray(predictors), np.asarray(trends)
    labels, scenes = np.asarray(labels, dtype=int), np.asarray(scenes)
    group_summary = dict(decisions=len(labels), scenes=len(np.unique(scenes)), failures=int(labels.sum()))
    models = {}
    if group_summary["scenes"] >= 5 and len(np.unique(labels)) == 2:
        split = tuple(GroupKFold(5).split(known, labels, scenes))
        inputs = {"baseline": known, "with_interventions": np.column_stack((known, measured))}
        if repeated:
            inputs["with_repeated_reference"] = np.column_stack((known, repeated))
        for name, features in inputs.items():
            estimates = np.empty(len(labels))
            for train, held in split:
                if len(np.unique(labels[train])) < 2:
                    break
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
                model.fit(features[train], labels[train])
                estimates[held] = model.predict_proba(features[held])[:, 1]
            else:
                models[name] = dict(auc=roc_auc_score(labels, estimates), brier=brier_score_loss(labels, estimates))
    return dict(summary=summary, diagnostics=group_summary, held_out_prediction=models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    raw = args.raw.read_bytes()
    record = json.loads(raw)
    result = {str(deadline): statistics(record, deadline) for deadline in (100, 200)}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(dict(results=result, raw_sha256=hashlib.sha256(raw).hexdigest(),
                       scenario_seed=record["scenario_seed"], task=record["task"]), stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
