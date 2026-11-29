"""Run the pinned Continual World entry point with its original Adam semantics."""

import json
import os
import runpy
import sys
from pathlib import Path

import gym
import tensorflow as tf


def account_for_recall_probes():
    from myrecall.methods.recall import RECALL_SAC

    original = RECALL_SAC.get_best_return_head

    class ProbeCounter(gym.Wrapper):
        def __init__(self, env):
            super().__init__(env)
            self.steps = 0

        def step(self, action):
            self.steps += 1
            return self.env.step(action)

    def counted_probe(agent, num_episodes, current_task_idx, num_heads):
        environment = agent.test_envs[current_task_idx]
        probe = ProbeCounter(environment)
        agent.test_envs[current_task_idx] = probe
        try:
            return original(agent, num_episodes, current_task_idx, num_heads)
        finally:
            agent.test_envs[current_task_idx] = environment
            # These are training-time rollouts. The next official evaluation
            # must aggregate only its own 10 stochastic episodes.
            probe_successes = environment.pop_successes()
            log = Path(agent.logger.output_dir) / "transfer_probes.jsonl"
            with log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"task": current_task_idx, "steps": probe.steps,
                                         "episodes": len(probe_successes)}) + "\n")

    RECALL_SAC.get_best_return_head = counted_probe


def main():
    upstream = Path(os.environ["CW_UPSTREAM"]).resolve(strict=True)
    sys.path.insert(0, str(upstream))
    if os.environ.get("CW_ENGINE") == "recall":
        from continualworld.tasks import TASK_SEQS as original_sequences

        upstream = Path(os.environ["CW_RECALL_UPSTREAM"]).resolve(strict=True)
        sys.path.insert(0, str(upstream))
        from myrecall.tasks import TASK_SEQS as recall_sequences

        # This checkout's argument parser imports CW's task registry while its
        # runner imports RECALL's own registry. Agree on the same sequence.
        original_sequences["CW0_1"] = original_sequences["CW10"][:2]
        recall_sequences["CW0_1"] = original_sequences["CW0_1"]
        recall_sequences["CW10"] = original_sequences["CW10"]
        account_for_recall_probes()

    # CW's 2021 SAC reuses one Adam instance across disjoint parameter sets.
    # The modern optimizer API rejects that; legacy.Adam retains the old API.
    tf.keras.optimizers.Adam = tf.keras.optimizers.legacy.Adam
    runpy.run_path(str(upstream / "run_cl.py"), run_name="__main__")


if __name__ == "__main__":
    main()
