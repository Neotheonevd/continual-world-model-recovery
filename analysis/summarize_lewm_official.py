"""Audit and summarize the completed LeWorldModel author-entry evaluations."""

import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def main():
    root = Path(__file__).resolve().parents[1]
    runs = root / "runs"
    cohorts = {
        task: set(read(root / "benchmark" / "lewm-author-v1" / f"{task}.json")["kept_episode"])
        for task in ("pusht", "reacher")
    }
    author_source = "6584f009b40550fa0df2f8dee22b9329fbfacdfaf74464aa4fd105f464795245"
    prefixes = ("E00b-", "E00n-", "E00r-", "E08-", "E09-")
    output = {}
    for run in sorted(runs.iterdir()):
        if not run.name.startswith(prefixes) or run.name.startswith("E08-fit-"):
            continue
        record = run / "42"
        if not (record / "metadata.json").is_file() or read(record / "metadata.json")["status"] != "ok":
            continue
        config = read(record / "config.json")
        metrics = read(record / "metrics.json")
        episodes = config["dataset"]["selected_episode"]
        successes = metrics["metrics"]["episode_successes"]
        assert config["upstream_eval_sha256"] == author_source, run
        assert len(episodes) == len(successes) == 50, run
        chosen = [(ep, ok) for ep, ok in zip(episodes, successes) if ep in cohorts[config["task"]]]
        selected, kept = zip(*chosen)
        assert len(selected) == len(cohorts[config["task"]]), run
        assert set(selected) == cohorts[config["task"]], run
        result = {"count": len(episodes), "success": sum(successes),
                  "heldout_count": len(kept), "heldout_success": sum(kept)}
        if "heldout" in metrics:
            assert list(selected) == metrics["heldout"]["episodes"], run
            assert list(kept) == metrics["heldout"]["successes"], run
            assert result["heldout_success"] == metrics["heldout"]["success"], run
        if run.name.startswith("E08-") and "-frozen-" not in run.name:
            task = config["task"]
            method = run.name.split("-")[2]
            fit = read(runs / f"E08-fit-{task}" / "4603" / "metrics.json")
            assert config["weights_sha256"] == fit["methods"][method]["weights_sha256"], run
        output[run.name] = result
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
