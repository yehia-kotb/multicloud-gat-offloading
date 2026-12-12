import json
import os

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Batch

from mcoffload.agents import PPOAgent
from mcoffload.config import ExperimentConfig, ModelConfig
from mcoffload.core import NetworkModel, InfrastructureBuilder
from mcoffload.env import GraphBuilder, MultiCloudOffloadingEnv
from mcoffload.experiments import EarlyStopping, ExperimentRunner, Trainer


def test_early_stopping_rule():
    es = EarlyStopping(patience=2, min_delta=0.01)
    assert es.update(100.0)          # first value is always best
    assert not es.update(100.5)      # +0.5% < 1%
    assert not es.should_stop
    assert not es.update(99.0)
    assert es.should_stop
    es2 = EarlyStopping(patience=0, min_delta=0.01)
    es2.update(1.0); es2.update(0.5); es2.update(0.1)
    assert not es2.should_stop       # patience 0 = never stop


def test_train_log_has_fixed_columns_and_backup(small_config, tmp_path):
    small_config.ppo.early_stop_patience = 0
    env = MultiCloudOffloadingEnv(small_config)
    eval_env = MultiCloudOffloadingEnv(small_config, system=env.system)
    for _ in range(2):  # second run in the same folder must back up the first log
        agent = PPOAgent(env.encoder.dims, small_config.model, small_config.ppo, device="cpu")
        Trainer(env, agent, str(tmp_path), eval_env=eval_env, eval_every_updates=1).train(128)
    log = pd.read_csv(tmp_path / "train_log.csv")      # must parse: fixed columns
    assert {"step", "return", "miss_rate_p0", "miss_rate_p2"} <= set(log.columns)
    assert log["step"].is_monotonic_increasing          # only one run in the file
    assert any(p.startswith("train_log_") for p in os.listdir(tmp_path))
    upd = pd.read_csv(tmp_path / "update_log.csv")
    assert "eval_return" in upd.columns and upd["eval_return"].notna().all()


def test_early_stopping_stops_training(small_config, tmp_path):
    small_config.ppo.early_stop_patience = 1
    small_config.ppo.early_stop_min_delta = 10.0       # impossible to improve by 1000%
    env = MultiCloudOffloadingEnv(small_config)
    eval_env = MultiCloudOffloadingEnv(small_config, system=env.system)
    agent = PPOAgent(env.encoder.dims, small_config.model, small_config.ppo, device="cpu")
    tr = Trainer(env, agent, str(tmp_path), eval_env=eval_env, eval_every_updates=1)
    tr.train(64 * 20)
    assert tr.stopped_early
    assert len(pd.read_csv(tmp_path / "update_log.csv")) == 2


@pytest.mark.parametrize("changes", [
    {"encoder": "gat1"}, {"use_edge_features": False}, {"use_cloud_links": False},
    {"scorer_pair_features": False}, {"encoder": "mlp", "scorer_pair_features": False}])
def test_ablation_variants_run(small_config, changes):
    for k, v in changes.items():
        setattr(small_config.model, k, v)
    env = MultiCloudOffloadingEnv(small_config)
    agent = PPOAgent(env.encoder.dims, small_config.model, small_config.ppo, device="cpu")
    g = GraphBuilder(env.topology).build(env.reset(seed=0)[0])
    logits, value = agent.network(Batch.from_data_list([g, g]))
    assert logits.shape[0] == 2 and torch.isfinite(value).all()
    action, _, _ = agent.act(g)
    assert 0 <= action <= env.reject_action


def test_system_seed_is_separate_from_training_seed():
    a = MultiCloudOffloadingEnv(ExperimentConfig.synthetic(seed=0))
    b = MultiCloudOffloadingEnv(ExperimentConfig.synthetic(seed=5))
    assert [vm.type_name for vm in a.system.vms] == [vm.type_name for vm in b.system.vms]


def test_with_num_clouds_and_latency_fallback(tmp_path):
    cfg = ExperimentConfig.synthetic()
    six = cfg.with_num_clouds(6)
    assert len(six.infrastructure.clouds) == 6
    assert six.infrastructure.clouds[:4] == cfg.infrastructure.clouds
    # measured CSV for the first 4 clouds only; the other 2 are estimated
    sys4 = InfrastructureBuilder(cfg.infrastructure).build(np.random.default_rng(0))
    path = tmp_path / "rtt.csv"
    sys4.network.to_csv(str(path), sys4.clouds)
    six.infrastructure.latency_csv = str(path)
    with pytest.warns(UserWarning, match="ESTIMATED"):
        sys6 = InfrastructureBuilder(six.infrastructure).build(np.random.default_rng(0))
    assert sys6.network.rtt_ms.shape == (6, 6)
    assert np.allclose(sys6.network.rtt_ms[:4, :4], np.round(sys4.network.rtt_ms, 1))


def test_runner_train_skip_compare_and_transfer(small_config, tmp_path):
    small_config.ppo.total_steps = 128
    small_config.ppo.eval_every_updates = 1
    small_config.ppo.eval_episodes = 1
    runner = ExperimentRunner(small_config, str(tmp_path), device="cpu")
    info = runner.train("gat_s0", runner.variant(seed=0))
    assert runner.is_done("gat_s0") and info["steps"] == 128
    runner.train("gat_s1", runner.variant(seed=1))
    runner.train("mlp_s0", runner.variant(**{"model.encoder": "mlp"}))
    again = runner.train("gat_s0")                       # skipped, same info
    assert again["best_eval_return"] == info["best_eval_return"]
    res = runner.compare_seeds({"GAT-PPO": ["gat_s0", "gat_s1"], "MLP-PPO": ["mlp_s0"]},
                               episodes=2, reference=("GAT-PPO", "MLP-PPO"))
    assert res["summary"].loc["GAT-PPO", ("seeds", "n")] == 2
    assert "DeadlineCheapest" in res["summary"].index
    assert set(res["test"]["metric"]) == {"return", "deadline_miss_rate", "total_cost"}
    sweep = runner.load_sweep({"GAT-PPO": "gat_s0"}, [0.5, 0.9], episodes=1, include_baselines=False)
    assert set(sweep["utilization"]) == {0.5, 0.9}
    tr = runner.transfer({"GAT-PPO": "gat_s0"}, [3, 6], episodes=1, include_baselines=False)
    assert set(tr["num_clouds"]) == {3, 6}
    with pytest.raises(AttributeError):
        runner.variant(**{"model.nonexistent": 1})
