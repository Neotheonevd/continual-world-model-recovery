"""Separate Taylor error from candidate-set changes in physical-action forecasts."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import jvp

import audit_direction as direction
import audit_reachability as reach
import audit_recovery as ar
import balance
import cartpole
from protection import flatten, unpack
from run import write_json
import visual_data as vd
import visual_pilot as vp


NAME = "cartpole"
SEEDS = (1949, 1951, 1973, 1979, 1987, 1993, 1997, 1999)


@torch.no_grad()
def measure(model, old, new, eye, ports, observation, args, seed):
    _t, _source, history, actions, contexts = observation
    env = ports[int(contexts[0])]
    labels = torch.as_tensor(reach.enumerate_first(env, history[:, -1]), device=args.device)
    data = vd.encode(history, eye, NAME, args.device)
    cmd = torch.as_tensor(actions[..., None], dtype=torch.float32, device=args.device)
    state, context = vd.features(data)[:, -1], vd.context(data, cmd, "history")
    rng = torch.Generator().manual_seed(seed)
    noise = reach.draws(rng, len(history), args.device)

    def bank(params):
        return balance.plan(model, params, state, context, None, ar.CFG, lambda x: vp.path_cost(NAME, x),
                            discrete=True, draws=noise, return_pool=True)

    initial, before = bank(old)
    mask = labels.gather(1, (initial[..., 0, 0] > 0).long())
    x = state[:, None].expand(-1, initial.shape[1], -1)
    c = context[:, None].expand(-1, initial.shape[1], -1)
    base, change = flatten(old).detach(), flatten(new).detach() - flatten(old).detach()

    def evaluate(vector):
        return direction.site_scores(model, old, vector, x, initial, c)

    actual, derivative = jvp(evaluate, (base,), (change,))
    old_gap = direction.gap(actual, mask)
    eligible = torch.isfinite(old_gap) & (old_gap > 0)
    assert torch.equal(mask.gather(1, before[:, None])[:, 0][eligible], torch.ones_like(eligible[eligible]))
    result = {}
    for scale in direction.SCALES:
        revised = base + scale * change
        taylor = direction.gap(actual + scale * derivative, mask)
        fixed = direction.gap(evaluate(revised), mask)
        pool, choice = bank(unpack(revised, old))
        revised_mask = labels.gather(1, (pool[..., 0, 0] > 0).long())
        real_scores = direction.site_scores(model, old, revised, x, pool, c)
        adaptive = direction.gap(real_scores, revised_mask)
        eligible_both = eligible & torch.isfinite(adaptive)
        selected_harm = ~revised_mask.gather(1, choice[:, None])[:, 0]
        fields = {"old_query_count": int(eligible.sum()), "eligible_both": int(eligible_both.sum()),
                  "missing_viable": int((eligible & ~revised_mask.any(-1)).sum()),
                  "missing_nonviable": int((eligible & revised_mask.all(-1)).sum()),
                  "all_adaptive_harm": int(selected_harm[eligible].sum())}
        columns = torch.stack((taylor, fixed, adaptive, old_gap), dim=-1)[eligible_both]
        fields["gaps"] = columns.cpu().tolist()
        fields["harm_labels"] = selected_harm[eligible_both].cpu().tolist()
        result[str(scale)] = fields
    return len(history), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eye", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    eye = vd.Eye().to(args.device)
    eye.load_state_dict(torch.load(args.eye, weights_only=True, map_location=args.device))
    eye.requires_grad_(False).eval()
    root = Path("runs/Q08-search-shift")
    root.mkdir(parents=True, exist_ok=False)
    files = ("audit_search_shift.py", "audit_direction.py", "audit_reachability.py", "audit_recovery.py", "balance.py",
             "cartpole.py", "visual_data.py", "visual_pilot.py", "visual_continual.py", "run.py", "protection.py",
             "adaptation.py", "propagation.py", "continual.py")
    hashes = vp.save_sources(root, files, "configs/audit_search_shift.md")
    for seed in SEEDS:
        out = root / str(seed)
        out.mkdir()
        write_json(out / "config.json", {"seed": seed, "family": NAME, "horizon": reach.HORIZON,
                                        "scales": direction.SCALES, "planning": ar.CFG})
        meta = vp.metadata(hashes, args.device)
        write_json(out / "metadata.json", meta)
        start = time.perf_counter()
        ports = [cartpole.create(cue) for cue in ar.OLD]
        try:
            simulator_error = reach.verify(ports, seed)
            model, freeze, updates, _ = ar.train(NAME, seed, eye, args.device)
            samples = direction.random_viable_frontier(ports, seed * 7757 + 307)
            unpacked = [measure(model, freeze, updates["ft"], eye, ports, sample, args, seed * 181 + i)
                        for i, sample in enumerate(samples)]
            elapsed = time.perf_counter() - start
            write_json(out / "metrics.json", {"queries": sum(n for n, _ in unpacked), "labels": [r for _, r in unpacked],
                                             "simulator_error": simulator_error, "seconds": elapsed})
            meta["status"] = "ok"
            print(seed, [z["1.0"]["eligible_both"] for _, z in unpacked], round(elapsed, 2), flush=True)
        except Exception as error:
            meta.update(status="error", error=repr(error))
            raise
        finally:
            for env in ports:
                env.close()
            meta["ended"] = datetime.now(timezone.utc).isoformat()
            write_json(out / "metadata.json", meta)


if __name__ == "__main__":
    main()
