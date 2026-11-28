"""Protect predicted action margins while moving along a continual update."""

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.func import functional_call, jacrev, jvp

from propagation import CONFIG as PROBE_CONFIG, StepModel, batch_data, costs, rollout, step, traces
from run import write_json


CONFIG = {
    **PROBE_CONFIG,
    "seeds": [53, 59, 61, 67, 73, 79],
    "horizon": 12, "anchor_size": 192, "guard_count": 12, "forks": 1,
    "reserve": 0.5, "new_eval_groups": 384,
}


def flatten(params):
    return torch.cat([value.reshape(-1) for value in params.values()])


def unpack(vector, template):
    shapes = [p.numel() for p in template.values()]
    return {key: val.reshape_as(template[key]) for key, val in zip(template, vector.split(shapes))}


def project(delta, rows, lower):
    """Project onto affine half spaces using Dykstra updates in the constraint span."""
    matrix = rows.detach().double().cpu().numpy()
    bounds = lower.detach().double().cpu().numpy()
    value = delta.detach().double().cpu().numpy()
    norms = np.linalg.norm(matrix, axis=1)
    valid = norms > 1e-10
    matrix = matrix[valid] / norms[valid, None]
    bounds = bounds[valid] / norms[valid]
    gram = matrix @ matrix.T
    gap = np.einsum("ij,j->i", matrix, value) - bounds
    coefficients = np.zeros(len(bounds))
    for _ in range(120):
        if not len(bounds):
            break
        largest = 0.0
        for idx in range(len(bounds)):
            old = coefficients[idx]
            coefficients[idx] = max(0.0, old - gap[idx])
            change = coefficients[idx] - old
            gap += change * gram[:, idx]
            largest = max(largest, abs(change))
        if largest < 1e-9:
            break
    value = value + np.einsum("i,ij->j", coefficients, matrix)
    violation = max(0.0, -float(gap.min())) if len(bounds) else 0.0
    return torch.as_tensor(value, device=delta.device, dtype=delta.dtype), violation


def change_vector(net, old, delta, support, method, cfg, adaptation=None, cost_fn=costs,
                  check_labels=True):
    states, actions, cue, goals = support
    x = states[:, :, 0]
    target = states[:, :, -1]
    base = flatten(old).detach()

    def predict(vector, local=False):
        return rollout(net, unpack(vector, old), x, actions, cue, local=local)

    with torch.no_grad():
        pred, tangent = jvp(lambda p: predict(p, method == "local"), (base,), (delta,))
        if method == "mse":
            mse_change = 2 * ((pred - target) * tangent).mean((1, 2))
            selected = mse_change.topk(cfg["guard_count"]).indices
            bounds = -0.25 * mse_change[selected].clamp_min(0)
        else:
            base_cost = cost_fn(pred, goals)
            selection = base_cost.argmin(-1)
            if check_labels:
                correct = selection == cost_fn(target, goals).argmin(-1)
            else:
                correct = torch.ones_like(selection, dtype=torch.bool)
            margins = base_cost - base_cost.gather(-1, selection[:, None])
            admissible = (margins > 1e-6) & correct[:, None]
            change = jvp(lambda endpoint: cost_fn(endpoint, goals), (pred,), (tangent,))[1]
            diff = change - change.gather(-1, selection[:, None])
            priorities = (1.0 if method == "margin" else -diff) / margins.clamp_min(1e-5)
            row_scores, candidate = priorities.masked_fill(~admissible, -torch.inf).max(-1)
            count = min(cfg["guard_count"], int(torch.isfinite(row_scores).sum()))
            if not count:
                return delta, 0.0
            selected = row_scores.topk(count).indices
            winner = selection[selected]
            challenger = candidate[selected]
            bounds = -(1 - cfg["reserve"]) * margins[selected, challenger]
    s, a, c, g = x[selected], actions[selected], cue[selected], goals[selected]

    def selected_values(vector):
        future = rollout(net, unpack(vector, old), s, a, c, local=method == "local")
        if method == "mse":
            return -(future - target[selected]).square().mean((1, 2))
        values = cost_fn(future, g)
        return values.gather(-1, challenger[:, None]).squeeze(-1) - values.gather(
            -1, winner[:, None]).squeeze(-1)

    rows = jacrev(selected_values)(base)
    if adaptation is not None:
        row, lower = adaptation
        rows = torch.cat((rows, row[None]))
        bounds = torch.cat((bounds, lower[None]))
    return project(delta, rows, bounds)


def decision_metrics(net, params, data, locked_choice=None, cost_fn=costs):
    states, actions, cue, goals = data
    expected = rollout(net, params, states[:, :, 0], actions, cue)
    actual = cost_fn(states[:, :, -1], goals)
    chosen = cost_fn(expected, goals).argmin(-1)
    regret = actual.gather(-1, chosen[:, None]).squeeze(-1) - actual.min(-1).values
    norm = (actual.max(-1).values - actual.min(-1).values).clamp_min(1e-7)
    if locked_choice is None:
        locked_choice = chosen == actual.argmin(-1)
    return {
        "regret": (regret / norm).mean().item(),
        "correct_old_count": int(locked_choice.sum()),
        "harmful_fraction": ((regret[locked_choice] / norm[locked_choice]) > CONFIG["harm_threshold"]).float().mean().item()
        if locked_choice.any() else None,
    }, locked_choice


def trial(family, seed, cfg, device, profile, *, source=None, task_cost=costs, mpc=None,
          policy_support=None, adaptive_guard=None, special_guard=None):
    sample = source or traces
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed * 631 + 19)
    started = time.perf_counter()
    net = StepModel(cfg["width"]).to(device)
    params = {name: p for name, p in net.named_parameters()}
    horizon = cfg["horizon"]
    size, train_steps = cfg["batch"], cfg["train_steps"]
    all_stages = []
    for stage, regime in enumerate(cfg["old_regimes"]):
        split = 1_000_003 * seed + stage * 1009
        history = sample(family, horizon, size * train_steps, 1, regime, split + 11, device)
        for k in range(train_steps):
            params = step(net, params, history, k * size, size, cfg["lr"])
        visited = cfg["old_regimes"][:stage + 1]
        def old_sample(count, seed_start):
            items = [sample(family, horizon, count, cfg["branches"], cue, seed_start + 13 * i, device)
                     for i, cue in enumerate(visited)]
            return tuple(torch.cat(part) for part in zip(*items))

        support = old_sample(cfg["anchor_size"], split + 23)
        test = old_sample(cfg["anchor_size"] * 2, split + 89)
        n = cfg["fork_steps"]
        future = cfg["future_regimes"][stage]
        novel = sample(family, horizon, size * n, 1, future, split + 167, device)
        calibration = sample(family, horizon, cfg["new_eval_groups"], 1, future, split + 211, device)
        holdout = sample(family, horizon, cfg["new_eval_groups"], cfg["branches"], future, split + 293, device)
        cx, ca, cc, ct = batch_data(calibration, 0, cfg["new_eval_groups"])
        x, a, c, target = batch_data(holdout, 0, cfg["new_eval_groups"])
        next_params = params
        for k in range(n):
            next_params = step(net, next_params, novel, k * size, size, cfg["lr"])
        base = flatten(params).detach()
        delta = flatten(next_params).detach() - base
        results = {}
        vectors = {"full": (delta, 0.0), "hold": (torch.zeros_like(delta), 0.0)}
        times = {}
        adaptation = None
        if cfg.get("adaptation_tolerance") is not None:
            def calibration_loss(vector):
                return (functional_call(net, unpack(vector, params), (cx, ca, cc)) - ct).square().mean()
            full = (base + delta).requires_grad_()
            loss = calibration_loss(full)
            gradient = torch.autograd.grad(loss, full)[0].detach()
            improvement = (calibration_loss(base) - loss).detach().clamp_min(0)
            budget = cfg["adaptation_tolerance"] * improvement
            adaptation = (-gradient, -torch.dot(gradient, delta) - budget)
        for method in ("margin", "local", "mse", "propagate"):
            t0 = time.perf_counter()
            vectors[method] = change_vector(net, params, delta, support, method, cfg,
                                            adaptation, task_cost)
            times[method] = time.perf_counter() - t0
        if policy_support:
            aligned = policy_support(net, params, support, split + 421)
            for tag, basis, strategy in (("propagate_random", support, "propagate"),
                                         ("margin_cem", aligned, "margin"),
                                         ("propagate_cem", aligned, "propagate")):
                t0 = time.perf_counter()
                vectors[tag] = change_vector(net, params, delta, basis, strategy, cfg, adaptation,
                                             task_cost, check_labels=False)
                times[tag] = time.perf_counter() - t0
        assess_trace = None
        if adaptive_guard:
            guarded, assess_trace = adaptive_guard(net, params, delta, support, test,
                                                   adaptation, cfg, task_cost, split + 421)
            vectors.update(guarded)
        if special_guard:
            vectors.update(special_guard(net, params, delta, support, adaptation, cfg))
        with torch.no_grad():
            protected = vectors["propagate"][0]
            ratio = (protected.norm() / delta.norm().clamp_min(1e-12)).item()
            vectors["scale_norm"] = (ratio * delta, 0.0)

            def calibration_error(v):
                return (functional_call(net, unpack(base + v, params), (cx, ca, cc)) - ct).square().mean().item()

            fractions = np.linspace(0, 1, 41)
            calibration_curve = np.array([calibration_error(delta * f) for f in fractions])
            aim = calibration_error(protected)
            scale = fractions[np.argmin(np.abs(calibration_curve - aim))]
            vectors["scale_error"] = (delta * scale, 0.0)
            if policy_support:
                aim = calibration_error(vectors["propagate_cem"][0])
                scale = fractions[np.argmin(np.abs(calibration_curve - aim))]
                vectors["scale_cem_error"] = (delta * scale, 0.0)
            if adaptive_guard:
                aim = calibration_error(vectors["search_trace"][0])
                scale = fractions[np.argmin(np.abs(np.array(calibration_curve) - aim))]
                vectors["scale_trace_error"] = (delta * scale, 0.0)
            if special_guard:
                aim = calibration_error(vectors["viability"][0])
                scale = fractions[np.argmin(np.abs(np.array(calibration_curve) - aim))]
                vectors["scale_viability_error"] = (delta * scale, 0.0)
            _, eligible = decision_metrics(net, params, test, cost_fn=task_cost)
            for method, (direction, violation) in vectors.items():
                use = unpack(base + direction, params)
                result, _ = decision_metrics(net, use, test, eligible, task_cost)
                now, _ = decision_metrics(net, use, holdout, cost_fn=task_cost)
                result.update(
                    new_mse=(functional_call(net, use, (x, a, c)) - target).square().mean().item(),
                    new_regret=now["regret"], guard_seconds=times.get(method),
                    relative_norm=(direction.norm() / delta.norm().clamp_min(1e-12)).item(),
                    projection_residual=violation,
                )
                if mpc:
                    result.update(mpc(net, use, family, visited, split + 661, device))
                if assess_trace:
                    result.update(assess_trace(use))
                results[method] = result
        all_stages.append(results)
    keys = ("regret", "harmful_fraction", "new_regret", "new_mse", "relative_norm", "projection_residual")
    if mpc:
        keys += ("mpc_final", "mpc_average")
    if adaptive_guard:
        keys += ("elite_same", "fixed_final_same", "action_same")
    summary = {method: {metric: float(np.mean([r[method][metric] for r in all_stages
                                                if r[method][metric] is not None]))
                        for metric in keys}
               for method in all_stages[0]}
    return {"stages": all_stages, "summary": summary, "wall_seconds": time.perf_counter() - started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.runs / "C02-protection"
    root.mkdir(parents=True, exist_ok=False)
    files = {name: Path(__file__).with_name(name).read_bytes()
             for name in ("run.py", "propagation.py", "protection.py")}
    for name, content in files.items():
        (root / name).write_bytes(content)
    (root / "plan.md").write_bytes(Path("configs/protection.md").read_bytes())
    for family, seed in itertools.product(CONFIG["families"], CONFIG["seeds"]):
        path = root / f"{family}-{seed}"
        path.mkdir()
        write_json(path / "config.json", {**CONFIG, "family": family, "seed": seed, "device": args.device})
        meta = {"command": sys.argv, "sources": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                "status": "running", "torch": torch.__version__, "numpy": np.__version__,
                "hardware": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                "started": datetime.now(timezone.utc).isoformat()}
        write_json(path / "metadata.json", meta)
        try:
            metrics = trial(family, seed, CONFIG, args.device, path)
            write_json(path / "metrics.json", metrics)
            meta["status"] = "ok"
            print(path.name, {k: (round(v["harmful_fraction"], 4), round(v["new_mse"], 5))
                              for k, v in metrics["summary"].items()}, flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(path / "metadata.json", meta)


if __name__ == "__main__":
    main()
