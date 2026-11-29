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
    engine = os.environ.get("CW_ENGINE")
    if engine == "recall":
        # The author's entry also sets growth. Set the same value before
        # importing modules that can initialize TensorFlow's GPU context.
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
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
    mode = os.environ.get("CW_LEARNER", "official")
    if mode not in ("official", "seeded-graph", "xla"):
        raise ValueError(f"Unknown learner mode {mode}")
    Path("learner_mode.txt").write_text(mode + "\n", encoding="utf-8")
    if mode != "official":
        if engine == "recall":
            raise ValueError("The optional compiled learner is implemented for CW SAC")
        import run_cl
        from cw_accelerated import configure
        from cw_checkpoint import build_logger
        from cw_resumable import enable
        from continualworld.sac.sac import SAC

        options = vars(run_cl.cl_parse_args())
        if options["cl_method"] is not None or options["seed"] is None:
            raise ValueError("Compiled CW SAC requires plain SAC and an explicit seed")
        run_cl.MlpActor = configure(options["seed"], mode == "xla")
        agent_cls = enable(SAC)
        run_cl.get_sac_class = lambda unused_method: agent_cls
        config = options.copy()
        if os.environ.get("CW_LAST_TASK_STEPS"):
            config["last_task_steps"] = int(os.environ["CW_LAST_TASK_STEPS"])
        logger = build_logger(run_cl.EpochLogger, options["logger_output"], config, options["group_id"])
        del options["logger_output"], options["group_id"]
        run_cl.main(logger, **options)
    else:
        runpy.run_path(str(upstream / "run_cl.py"), run_name="__main__")


if __name__ == "__main__":
    main()
