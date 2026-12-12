import numpy as np
import torch
from torch_geometric.data import Batch

from mcoffload.agents import GATPolicy, PPOAgent, default_baselines
from mcoffload.env import GraphBuilder, MultiCloudOffloadingEnv
from mcoffload.experiments import Evaluator, Trainer


def test_env_episode_and_masks(small_config):
    env = MultiCloudOffloadingEnv(small_config)
    obs, info = env.reset(seed=1)
    assert info["num_tasks"] == 60
    assert obs["vm"].shape == env.observation_space["vm"].shape
    assert obs["action_mask"][-1] == 1
    steps, done = 0, False
    while not done:
        mask = env.action_masks()
        action = int(np.flatnonzero(mask)[0])
        obs, reward, done, _, info = env.step(action)
        steps += 1
    assert steps == 60
    assert info["metrics"]["tasks"] == 60


def test_invalid_action_is_rejection(small_config):
    env = MultiCloudOffloadingEnv(small_config)
    env.reset(seed=0)
    infeasible = np.flatnonzero(~env.estimates.feasible)
    if infeasible.size:
        env.step(int(infeasible[0]))
        assert env.simulator.metrics.outcomes[-1].rejected


def test_network_forward_mixed_sizes(small_config):
    env_a = MultiCloudOffloadingEnv(small_config)
    small_config.infrastructure.clouds[0].vms = 7          # different number of VMs
    env_b = MultiCloudOffloadingEnv(small_config)
    agent = PPOAgent(env_a.encoder.dims, small_config.model, small_config.ppo, device="cpu")
    ga = GraphBuilder(env_a.topology).build(env_a.reset(seed=0)[0])
    gb = GraphBuilder(env_b.topology).build(env_b.reset(seed=0)[0])
    logits, values = agent.network(Batch.from_data_list([ga, gb]))
    assert logits.shape == (2, max(env_a.system.num_vms, env_b.system.num_vms) + 1)
    assert values.shape == (2,)
    assert torch.isfinite(logits[:, -1]).all()               # reject always allowed
    action, _, _ = agent.act(gb)
    assert 0 <= action <= env_b.reject_action


def test_attention_weights(small_config):
    env = MultiCloudOffloadingEnv(small_config)
    agent = PPOAgent(env.encoder.dims, small_config.model, small_config.ppo, device="cpu")
    g = GraphBuilder(env.topology).build(env.reset(seed=0)[0])
    index, alpha = agent.network.attention_weights(Batch.from_data_list([g]),
                                                   ("cloud", "link", "cloud"))
    C = env.system.num_clouds
    assert alpha.shape == (C * (C - 1),)


def test_short_training_and_checkpoint(small_config, tmp_path):
    env = MultiCloudOffloadingEnv(small_config)
    agent = PPOAgent(env.encoder.dims, small_config.model, small_config.ppo, device="cpu")
    eval_env = MultiCloudOffloadingEnv(small_config, system=env.system)
    Trainer(env, agent, str(tmp_path), eval_env=eval_env, eval_episodes=1,
            eval_every_updates=1).train(128)
    loaded = PPOAgent.load(str(tmp_path / "best.pt"), device="cpu")
    res = Evaluator(eval_env).compare(default_baselines() + [GATPolicy(loaded)], episodes=1)
    assert set(res["policy"]) >= {"GAT-PPO", "DeadlineCheapest", "Random"}
    assert (tmp_path / "train_log.csv").exists()


def test_mlp_ablation_runs(small_config):
    small_config.model.encoder = "mlp"
    env = MultiCloudOffloadingEnv(small_config)
    agent = PPOAgent(env.encoder.dims, small_config.model, small_config.ppo, device="cpu")
    g = GraphBuilder(env.topology).build(env.reset(seed=0)[0])
    action, _, _ = agent.act(g)
    assert 0 <= action <= env.reject_action
