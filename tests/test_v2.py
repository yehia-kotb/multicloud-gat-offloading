"""Tests for the V2 additions: queue nodes, heuristic-residual scoring,
behaviour-cloning warm start and the parallel-environment trainer."""
import json
import os

import numpy as np
import torch

from mcoffload.agents.baselines import EarliestFinishPolicy
from mcoffload.agents.ppo import GATPolicy, PPOAgent
from mcoffload.config import ExperimentConfig, ModelConfig
from mcoffload.core.entities import TaskStatus
from mcoffload.env.graph import JOB_VM, VM_JOB, GraphBuilder
from mcoffload.env.multicloud_env import MultiCloudOffloadingEnv
from mcoffload.experiments import BehaviourCloning, Evaluator, ExperimentRunner, TrainerV2


def _v2(cfg, **ppo):
    v2 = cfg.as_v2(total_steps=256, num_envs=2)
    v2.ppo.rollout_steps = 64
    v2.ppo.minibatch_size = 32
    v2.ppo.epochs = 1
    v2.ppo.bc_episodes = 1
    v2.ppo.bc_epochs = 1
    v2.ppo.eval_every_updates = 2
    v2.ppo.eval_episodes = 1
    for k, v in ppo.items():
        setattr(v2.ppo, k, v)
    return v2


def test_as_v2_keeps_v1_and_roundtrips(small_config, tmp_path):
    v2 = small_config.as_v2()
    assert small_config.version == "v1" and not small_config.model.queue_nodes
    assert v2.version == "v2" and v2.model.queue_nodes and v2.model.residual_prior
    assert v2.model.hidden_dim == small_config.model.hidden_dim
    assert v2.workload.tasks_per_episode == small_config.workload.tasks_per_episode
    path = tmp_path / "v2.json"
    v2.save(path)
    assert ExperimentConfig.load(path).to_dict() == v2.to_dict()


def test_v1_observation_has_no_job_nodes(small_config):
    env = MultiCloudOffloadingEnv(small_config)
    obs, _ = env.reset(seed=0)
    assert "job" not in obs and "job" not in env.encoder.dims


def test_job_nodes_follow_placed_tasks(small_config):
    cfg = small_config.as_v2()
    env = MultiCloudOffloadingEnv(cfg)
    obs, _ = env.reset(seed=0)
    builder, policy = GraphBuilder(env.topology), EarliestFinishPolicy()
    seen_jobs = 0
    while True:
        sim = env.simulator
        placed = sum(min(len(rt.assigned), cfg.model.max_jobs_per_vm) for rt in sim.vms)
        assert obs["job"].shape == (placed, env.encoder.job_dim)
        g = builder.build(obs)
        assert g[JOB_VM].edge_index.shape == (2, placed)
        assert torch.equal(g[JOB_VM].edge_index.flip(0), g[VM_JOB].edge_index)
        if placed:
            assert obs["job_vm"].max() < env.system.num_vms
            for rt in sim.vms:
                assert all(t.status != TaskStatus.COMPLETED for t in rt.assigned.values())
        seen_jobs += placed
        obs, _, done, _, _ = env.step(policy.act(obs, env))
        if done:
            break
    assert seen_jobs > 0
    # every task finished at the end, so no VM holds placed tasks
    assert all(not rt.assigned for rt in env.simulator.vms)


def test_untrained_residual_policy_equals_earliest_finish(small_config):
    cfg = small_config.as_v2()
    env = MultiCloudOffloadingEnv(cfg)
    agent = PPOAgent(env.encoder.dims, cfg.model, cfg.ppo, device="cpu")
    ev = Evaluator(env)
    gat = ev.evaluate(GATPolicy(agent), episodes=2)
    ef = ev.evaluate(EarliestFinishPolicy(), episodes=2)
    np.testing.assert_allclose(gat["return"], ef["return"])


def test_mlp_v2_runs_without_job_messages(small_config):
    cfg = small_config.as_v2()
    cfg.model.encoder = "mlp"
    env = MultiCloudOffloadingEnv(cfg)
    obs, _ = env.reset(seed=0)
    agent = PPOAgent(env.encoder.dims, cfg.model, cfg.ppo, device="cpu")
    a, _, _ = agent.act(GraphBuilder(env.topology).build(obs))
    assert 0 <= a <= env.reject_action


def test_behaviour_cloning_learns_teacher(small_config):
    cfg = small_config.as_v2()
    cfg.model.residual_prior = False   # start from scratch to see learning
    env = MultiCloudOffloadingEnv(cfg)
    agent = PPOAgent(env.encoder.dims, cfg.model, cfg.ppo, device="cpu")
    bc = BehaviourCloning(env, agent, "EarliestFinish")
    first = bc.train(episodes=2, epochs=1)
    later = bc.train(episodes=2, epochs=8)
    assert later["loss"] < first["loss"]
    assert later["accuracy"] > first["accuracy"]


def test_trainer_v2_parallel_envs(small_config, tmp_path):
    cfg = _v2(small_config)
    envs = [MultiCloudOffloadingEnv(cfg) for _ in range(2)]
    envs[1] = MultiCloudOffloadingEnv(cfg, system=envs[0].system, workload=envs[0].workload)
    eval_env = MultiCloudOffloadingEnv(cfg, system=envs[0].system, workload=envs[0].workload)
    agent = PPOAgent(envs[0].encoder.dims, cfg.model, cfg.ppo, device="cpu")
    trainer = TrainerV2(envs, agent, str(tmp_path), eval_env=eval_env)
    trainer.train()
    assert trainer.steps_done >= cfg.ppo.total_steps
    assert envs[1].reward_fn.cost_scale == envs[0].reward_fn.cost_scale
    for f in ("best.pt", "last.pt", "bc_log.csv", "update_log.csv", "train_log.csv"):
        assert os.path.exists(tmp_path / f)
    assert agent.optimizer.param_groups[0]["lr"] < cfg.ppo.learning_rate   # decayed


def test_runner_trains_v2_and_loads_it(small_config, tmp_path):
    runner = ExperimentRunner(small_config, str(tmp_path), device="cpu")
    info = runner.train("v2", _v2(small_config))
    assert info["version"] == "v2"
    with open(tmp_path / "v2" / "done.json") as f:
        assert json.load(f)["version"] == "v2"
    pol = runner.load_policy("v2")
    assert pol.agent.model_config.queue_nodes
    df = runner.evaluate([pol, EarliestFinishPolicy()], episodes=1)
    assert len(df) == 2


def test_v1_and_v2_policies_share_one_environment(small_config):
    """A V2 policy computes its queue nodes itself in a V1 environment and gives
    the same decisions as in a V2 environment; a V1 policy ignores job rows."""
    v2 = small_config.as_v2()
    env_v1, env_v2 = MultiCloudOffloadingEnv(small_config), MultiCloudOffloadingEnv(v2)
    torch.manual_seed(0)
    agent = PPOAgent(env_v2.encoder.dims, v2.model, v2.ppo, device="cpu")
    with torch.no_grad():
        agent.network.prior_scale.fill_(0.5)        # make the network matter
        for p in agent.network.vm_scorer[-1].parameters():
            p.normal_(0, 1.0)
    r1 = Evaluator(env_v1).evaluate(GATPolicy(agent), 1)["return"].iloc[0]
    r2 = Evaluator(env_v2).evaluate(GATPolicy(agent), 1)["return"].iloc[0]
    assert r1 == r2
    v1_agent = PPOAgent(env_v1.encoder.dims, small_config.model, small_config.ppo, device="cpu")
    Evaluator(env_v2).evaluate(GATPolicy(v1_agent), 1)


def test_v1_checkpoint_without_v2_fields_loads(small_config, tmp_path):
    env = MultiCloudOffloadingEnv(small_config)
    agent = PPOAgent(env.encoder.dims, small_config.model, small_config.ppo, device="cpu")
    path = str(tmp_path / "v1.pt")
    agent.save(path)
    ckpt = torch.load(path, weights_only=False)
    for k in ("queue_nodes", "max_jobs_per_vm", "residual_prior", "prior_init"):
        ckpt["model_config"].pop(k)
    for k in ("num_envs", "lr_decay", "bc_episodes", "bc_epochs", "bc_teacher"):
        ckpt["ppo_config"].pop(k)
    torch.save(ckpt, path)
    loaded = PPOAgent.load(path, device="cpu")
    assert loaded.model_config == ModelConfig(**{**small_config.model.__dict__})
    assert loaded.network.prior_scale is None


class _Interrupt(Exception):
    pass


def _interrupted_run(cfg, out, stop_after_episodes):
    """Start a V2 run in ``out`` and kill it (exception) after some episodes."""
    envs = [MultiCloudOffloadingEnv(cfg)]
    envs.append(MultiCloudOffloadingEnv(cfg, system=envs[0].system, workload=envs[0].workload))
    eval_env = MultiCloudOffloadingEnv(cfg, system=envs[0].system, workload=envs[0].workload)
    agent = PPOAgent(envs[0].encoder.dims, cfg.model, cfg.ppo, device="cpu")
    trainer = TrainerV2(envs, agent, str(out), eval_env=eval_env)

    def stop(row):
        if row["episode"] >= stop_after_episodes:
            raise _Interrupt()
    try:
        trainer.train(callback=stop)
    except _Interrupt:
        pass
    return envs, eval_env


def test_trainer_v2_resumes_after_interruption(small_config, tmp_path):
    import pandas as pd
    cfg = _v2(small_config, total_steps=512)
    envs, eval_env = _interrupted_run(cfg, tmp_path, stop_after_episodes=6)
    assert os.path.exists(tmp_path / "resume.pt")
    saved = torch.load(tmp_path / "resume.pt", weights_only=False)
    assert 0 < saved["steps"] < 512

    agent = PPOAgent(envs[0].encoder.dims, cfg.model, cfg.ppo, device="cpu")
    trainer = TrainerV2(envs, agent, str(tmp_path), eval_env=eval_env, resume=True)
    assert trainer.resumed
    trainer.train()
    assert trainer.steps_done >= 512
    assert not os.path.exists(tmp_path / "resume.pt")        # removed when finished
    upd = pd.read_csv(tmp_path / "update_log.csv")
    ups = upd["update"].tolist()
    assert ups == sorted(set(ups)) and ups[-1] == 512 // cfg.ppo.rollout_steps
    eps = pd.read_csv(tmp_path / "train_log.csv")["episode"].tolist()
    assert eps == list(range(1, len(eps) + 1))               # no duplicated or missing rows
    assert not os.path.exists(tmp_path / "bc_log.csv") or \
        len(pd.read_csv(tmp_path / "bc_log.csv")) == cfg.ppo.bc_epochs   # warm start ran once


def test_runner_resumes_interrupted_v2_run(small_config, tmp_path):
    cfg = _v2(small_config, total_steps=512)
    runner = ExperimentRunner(small_config, str(tmp_path), device="cpu")
    out = tmp_path / "gat_v2_seed0"
    _interrupted_run(cfg, out, stop_after_episodes=6)
    steps_before = torch.load(out / "resume.pt", weights_only=False)["steps"]
    info = runner.train("gat_v2_seed0", cfg)
    assert steps_before > 0 and info["steps"] >= 512
    assert runner.is_done("gat_v2_seed0") and not os.path.exists(out / "resume.pt")
