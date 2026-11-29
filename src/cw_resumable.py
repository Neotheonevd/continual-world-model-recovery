"""Run plain CW SAC across leases using the seeded learner's episode boundaries."""

import json
import os
import time
from pathlib import Path

import tensorflow as tf

from cw_checkpoint import COMPILER_ENV, initialize_variables, restore, resume_path, save
from cw_grouped_updates import compile_group, train_group


def enable(base):
    block_size = int(os.environ.get("CW_UPDATE_BLOCK_SIZE", 1))
    if not os.environ.get("CW_CHECKPOINT_EVERY") and os.environ.get("CW_RESUME") != "1":
        if block_size != 1:
            raise ValueError("Grouped learning requires the checkpointed SAC runner")
        return base
    if os.environ.get("CW_LEARNER") not in ("xla", "seeded-graph"):
        raise ValueError("Resuming needs an explicitly seeded actor")

    class ResumableSAC(base):
        def run(self):
            # Mirrors the upstream SAC loop. At a durable checkpoint the next
            # episode reset happens after evaluation on both run and resume.
            interval = int(os.environ["CW_CHECKPOINT_EVERY"])
            stop_after = int(os.environ.get("CW_STOP_AFTER", 0))
            if block_size <= 0 or self.update_every % block_size:
                raise ValueError("The update block size must divide the official update period")
            if block_size > 1 and os.environ.get("CW_LEARNER") != "xla":
                raise ValueError("Grouped learning requires the XLA SAC runner")
            if interval <= 0 or interval % self.log_every:
                raise ValueError("Checkpoint cadence must be a multiple of the evaluation cadence")
            if stop_after and (stop_after % interval or stop_after >= self.steps):
                raise ValueError("A planned stop must precede the end at a checkpoint boundary")

            location = resume_path()
            initialize_variables(self)
            completed, elapsed = restore(self, location) if location else (0, 0.0)
            Path("checkpoint_cadence.txt").write_text(f"{interval}\n", encoding="ascii")
            Path("update_block_size.txt").write_text(f"{block_size}\n", encoding="ascii")
            flags = {key: os.environ.get(key, "") for key in COMPILER_ENV}
            Path("compiler_flags.json").write_text(json.dumps(flags) + "\n", encoding="utf-8")
            self.start_time = time.time() - elapsed
            task_steps = self.env.steps_per_env
            if completed == self.steps:
                return
            if completed:
                if not 0 < completed < self.steps or completed % interval:
                    raise ValueError("Invalid checkpoint position in the task stream")
                self.env.unwrapped.cur_step = completed
                self.env.unwrapped.cur_seq_idx = completed // task_steps

            current_task_timestep = completed % task_steps
            current_task_idx = (completed - 1) // task_steps
            self.learn_on_batch = self.get_learn_on_batch(current_task_idx)
            grouped_update = compile_group(self) if block_size > 1 else None
            obs, episode_return, episode_len = self.env.reset(), 0, 0

            for global_timestep in range(completed, self.steps):
                if current_task_idx != self.env.cur_seq_idx:
                    current_task_timestep = 0
                    current_task_idx = self.env.cur_seq_idx
                    self._handle_task_change(current_task_idx)
                    if block_size > 1:
                        grouped_update = compile_group(self)

                if current_task_timestep > self.start_steps or (
                    self.agent_policy_exploration and current_task_idx > 0
                ):
                    action = self.get_action(tf.convert_to_tensor(obs))
                else:
                    action = self.env.action_space.sample()

                next_obs, reward, done, info = self.env.step(action)
                episode_return += reward
                episode_len += 1
                done_to_store = done and not (
                    episode_len == self.max_episode_len or info.get("TimeLimit.truncated")
                )
                self.replay_buffer.store(obs, action, reward, next_obs, done_to_store)
                obs = next_obs

                step = global_timestep + 1
                checkpoint_due = step % interval == 0 and step < self.steps
                episode_end = done or episode_len == self.max_episode_len
                if episode_end:
                    self.logger.store({"train/return": episode_return, "train/ep_length": episode_len})
                    episode_return, episode_len = 0, 0
                    if step < self.steps and not checkpoint_due:
                        obs = self.env.reset()

                if current_task_timestep >= self.update_after and current_task_timestep % self.update_every == 0:
                    seq_tensor = tf.convert_to_tensor(current_task_idx)
                    if grouped_update is None:
                        for _ in range(self.update_every):
                            batch = self.replay_buffer.sample_batch(self.batch_size)
                            metrics = self.learn_on_batch(seq_tensor, batch, self.get_episodic_batch(current_task_idx))
                            self._log_after_update(metrics)
                    else:
                        for _ in range(self.update_every // block_size):
                            train_group(self, grouped_update, seq_tensor, block_size)

                if current_task_timestep + 1 == task_steps:
                    self.on_task_end(current_task_idx)

                if step % self.log_every == 0 or step == self.steps:
                    epoch = (step + self.log_every - 1) // self.log_every
                    if epoch % self.save_freq_epochs == 0 or step == self.steps:
                        self.save_model(current_task_idx)
                    self.test_agent(deterministic=False, num_episodes=self.num_test_eps_stochastic)
                    self.test_agent(deterministic=True, num_episodes=self.num_test_eps_deterministic)
                    self._log_after_epoch(epoch, current_task_timestep, global_timestep, info)

                if checkpoint_due:
                    if not episode_end:
                        raise ValueError("The checkpoint cadence must fall at an episode boundary")
                    save(self, step, time.time() - self.start_time)
                    if step == stop_after:
                        raise SystemExit(75)
                    if step % task_steps:
                        self.learn_on_batch = self.get_learn_on_batch(current_task_idx)
                        if block_size > 1:
                            grouped_update = compile_group(self)
                    obs = self.env.reset()
                current_task_timestep += 1

    return ResumableSAC
