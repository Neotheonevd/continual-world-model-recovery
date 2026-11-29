"""Durable, episode-boundary runner state for the optional seeded CW learner."""

import json
import os
import random
import re
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
import tensorflow as tf


ROOT = Path("training-checkpoints")
REPLAY_FIELDS = ("obs_buf", "next_obs_buf", "actions_buf", "rewards_buf", "done_buf")
CHECKPOINT_NAME = re.compile(r"[0-9]+-[0-9a-f]{32}\Z")
COMPILER_ENV = ("XLA_FLAGS", "TF_DETERMINISTIC_OPS")


def resume_path():
    if os.environ.get("CW_RESUME") != "1":
        return None
    name = (ROOT / "latest").read_text(encoding="ascii").strip()
    if not CHECKPOINT_NAME.fullmatch(name):
        raise ValueError("Invalid checkpoint index")
    location = ROOT / name
    if not location.joinpath("state.json").is_file():
        raise ValueError("The latest checkpoint is incomplete")
    return location


def build_logger(logger_cls, output, config, group_id):
    existing = resume_path()
    if not os.environ.get("CW_CHECKPOINT_EVERY") and existing is None:
        return logger_cls(output, config=config, group_id=group_id)
    if "tsv" not in output:
        raise ValueError("Checkpointed runs need the TSV evaluation log")
    log_dir = Path("logs") / group_id / "resumable"
    if existing is not None:
        previous = json.loads(existing.joinpath("config.json").read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError("The resume command must match the checkpoint configuration")
    logger = logger_cls(output, config=config, group_id=group_id, output_dir=str(log_dir))
    if existing is not None:
        progress = existing.joinpath("progress.tsv").read_text(encoding="utf-8")
        logger.output_file.write(progress)
        logger.output_file.flush()
        logger.log_headers = progress.splitlines()[0].split("\t")
        logger.first_row = False
        previous_audit = existing / "actor_core.jsonl"
        if previous_audit.exists():
            shutil.copyfile(previous_audit, log_dir / "actor_core.jsonl")
    return logger


def track(agent):
    variables = {
        "actor": agent.actor, "critic1": agent.critic1, "critic2": agent.critic2,
        "target1": agent.target_critic1, "target2": agent.target_critic2, "optimizer": agent.optimizer,
    }
    if agent.auto_alpha:
        variables["alpha"] = agent.all_log_alpha
    return tf.train.Checkpoint(**variables)


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def save(agent, step, elapsed):
    ROOT.mkdir(exist_ok=True)
    pointer = ROOT / "latest"
    previous = pointer.read_text(encoding="ascii").strip() if pointer.exists() else ""
    generation = f"{step}-{uuid4().hex}"
    work = ROOT / f"{generation}.writing"
    work.mkdir()
    track(agent).write(str(work / "weights"))
    replay = agent.replay_buffer
    np.savez(work / "replay.npz", **{name: getattr(replay, name)[:replay.size] for name in REPLAY_FIELDS})
    numpy_state = np.random.get_state()
    state = dict(step=step, elapsed=elapsed, buffer_size=replay.size, buffer_pointer=replay.ptr,
                 reservoir_timestep=getattr(replay, "timestep", None),
                 numpy_state=[numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
                 python_state=random.getstate(), action_space_state=agent.env.action_space.np_random.bit_generator.state,
                 cadence=int(os.environ["CW_CHECKPOINT_EVERY"]), learner=os.environ["CW_LEARNER"],
                 update_block=int(os.environ.get("CW_UPDATE_BLOCK_SIZE", 1)),
                 compiler={key: os.environ.get(key, "") for key in COMPILER_ENV},
                 actor_core_trainable=agent.actor.core.trainable)
    source = Path(agent.logger.output_dir)
    for filename in ("config.json", "progress.tsv", "actor_core.jsonl"):
        if source.joinpath(filename).exists():
            shutil.copyfile(source / filename, work / filename)
    work.joinpath("state.json").write_text(json.dumps(state) + "\n", encoding="utf-8")
    for file in work.iterdir():
        with file.open("rb") as stream:
            os.fsync(stream.fileno())
    sync_directory(work)
    work.rename(ROOT / generation)
    staged_pointer = ROOT / "latest.writing"
    with staged_pointer.open("w", encoding="ascii") as stream:
        stream.write(f"{generation}\n")
        stream.flush()
        os.fsync(stream.fileno())
    staged_pointer.replace(pointer)
    sync_directory(ROOT)
    if CHECKPOINT_NAME.fullmatch(previous) and previous != generation:
        shutil.rmtree(ROOT / previous)


def initialize_variables(agent):
    # Create optimizer slots in the same naming scope before either compiling a
    # fresh learner or restoring one. Lazy slot creation changes the XLA graph.
    agent.actor(tf.zeros((1, agent.obs_dim), dtype=tf.float32))
    variables = agent.actor.trainable_variables + agent.critic_variables
    if agent.auto_alpha:
        variables += [agent.all_log_alpha]
    agent.optimizer._create_all_weights(variables)


def restore(agent, location):
    state = json.loads(location.joinpath("state.json").read_text(encoding="utf-8"))
    if state["cadence"] != int(os.environ["CW_CHECKPOINT_EVERY"]) or state["learner"] != os.environ["CW_LEARNER"]:
        raise ValueError("Checkpoint cadence and learner mode must match")
    if state["compiler"] != {key: os.environ.get(key, "") for key in COMPILER_ENV}:
        raise ValueError("Checkpoint compiler configuration must match")
    if state.get("update_block", 1) != int(os.environ.get("CW_UPDATE_BLOCK_SIZE", 1)):
        raise ValueError("Checkpoint update block size must match")
    track(agent).read(str(location / "weights")).assert_consumed()
    agent.actor.core.trainable = state["actor_core_trainable"]
    replay = agent.replay_buffer
    replay.size = state["buffer_size"]
    replay.ptr = state["buffer_pointer"]
    if state["reservoir_timestep"] is not None:
        replay.timestep = state["reservoir_timestep"]
    with np.load(location / "replay.npz", allow_pickle=False) as stored:
        for name in REPLAY_FIELDS:
            getattr(replay, name)[:replay.size] = stored[name]
    generator, values, position, has_gauss, cached_gauss = state["numpy_state"]
    np.random.set_state((generator, np.asarray(values, dtype=np.uint32), position, has_gauss, cached_gauss))
    version, py_state, gaussian = state["python_state"]
    random.setstate((version, tuple(py_state), gaussian))
    agent.env.action_space.np_random.bit_generator.state = state["action_space_state"]
    return state["step"], state["elapsed"]
