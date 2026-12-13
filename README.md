# Multicloud Task Offloading with Graph Attention and PPO

A discrete-event simulator and a deep reinforcement learning agent for
**offloading real-time tasks between cooperating clouds** to reduce latency
and cost. The multicloud system is modelled as a **heterogeneous graph**
(tasks, virtual machines, clouds), and a **graph attention network (GATv2)**
trained with **PPO** decides where each arriving task runs.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yehia-kotb/multicloud-gat-offloading/blob/main/notebooks/colab_quickstart.ipynb)

---

## System model

| Entity | Attributes |
|---|---|
| **Cloud** | provider, region, location, egress price, set of VMs |
| **Virtual machine** | operating system, installed services, vCPUs, per-core speed, memory, disk, price per hour |
| **Task** | required services, required OS (optional), CPU work, memory, disk, input data size, priority, real-time deadline |

* A task arrives at its **source cloud** and is either placed on a VM in any cloud or rejected.
* A VM can host a task only if it offers **all required services**, the **required OS**, and enough **memory and disk**.
* Each VM serves tasks from a **priority ready queue** (non-preemptive) on its `vcpus` cores; running tasks hold memory and disk.
* **Run time** on a VM = `cpu_work / cpu_speed`. **Offloading** adds transfer time (`RTT/2 + data / bandwidth`) and **egress cost**.
* **Cost** = core-time × VM price + egress.

## Data

| Part of the model | Source | Real or generated |
|---|---|---|
| Task arrivals, run time, memory, disk, priority | [Google cluster trace 2011](https://github.com/google/cluster-data) `task_events` | **Real** |
| Required services | Google trace `task_constraints` (most frequent attributes → service ids) | **Real** (anonymised) |
| VM types and prices | AWS m5/c5/r5, Azure Dsv5/Fsv2/Esv5, GCP n2/c2 on-demand list prices | **Real** (verify, see below) |
| Latency between clouds | `data/latency_rtt_ms.csv` | **Replace with measured values** |
| Deadlines, required OS, input data size | Not in any public trace | Generated (documented) |

**Trace parts:** a task is used only if its submit, schedule and finish
events all fall inside the downloaded parts, so a single part favours short
tasks. Download several consecutive parts for final experiments. Run times
are clipped to `[min_cpu_work, max_cpu_work]` and arrival times are rescaled
to `target_utilization` when `time_scale = 0`.

**Deadlines:** `deadline = arrival + slack × run_time`, with
`slack ~ U(range[priority])`; higher priorities get tighter ranges
(`DeadlineConfig`). State this in your methodology.

**Latency:** the CSV shipped in the repo contains **estimates from
geographic distance** and prints a warning while it does. Replace the values
with measured round-trip times, e.g. from CloudCast (arXiv:2201.06989), the
Azure or Google Cloud published inter-region latency tables, the Kentik
Cloud Latency Map, or your own ping tests between VMs, then delete the
comment lines at the top of the file.

**Prices:** the catalogue in `mcoffload/config.py` uses US on-demand Linux
list prices. Prices change and vary by region; check them with the AWS Price
List API, the Azure Retail Prices API or the Google Cloud Billing Catalog API
and record the date. `price_multiplier` per cloud adjusts for the region.

### Using another trace
Convert it to the CSV format described in `mcoffload/workload/csv_workload.py`
and set `"kind": "csv"` in the config, or subclass `WorkloadSource` and
register it with `WorkloadFactory.register("name", MyWorkload)`.

## The agent

```
observation ──► heterogeneous graph ──► GATv2 layers (per edge type) ──► actor: score each feasible VM + reject
                                                                     └► critic: state value
```

**Graph** (`mcoffload/env/graph.py`)

| Edge | Meaning | Edge features |
|---|---|---|
| task → VM (and back) | only to VMs that can host the task | predicted run, transfer and wait time, deadline slack, cost, egress |
| VM → cloud (and back) | membership | – |
| cloud → cloud | network link | round-trip time, egress price |
| job → VM (and back), V2 only | a task already placed on that VM | – (job node features) |

Feature widths do not depend on the number of clouds or VMs, so a model
trained on one system can be **tested on larger or smaller systems**.

**Reward** (per task, weighted by priority): bonus if the deadline is met,
penalty if missed or rejected, minus normalised response time and cost.
Weights are in `RewardConfig`.

**Baselines** (`mcoffload/agents/baselines.py`): Random, LocalFirst,
EarliestFinish, Cheapest, DeadlineCheapest (cheapest VM predicted to meet the
deadline). **Ablation:** `model.encoder = "mlp"` removes message passing.

## Quick start

### On Google Colab (GPU)
Open `notebooks/colab_quickstart.ipynb`, set `REPO_URL` to your repository,
choose a GPU runtime and run all cells. The notebook mounts Google Drive and keeps
everything that must survive the session in `MyDrive/mcoffload/`:

* `data/google2011/` – trace files, downloaded only the first time
  (raising `NUM_PARTS` later fetches just the missing parts);
* `data/latency_rtt_ms.csv` – the latency matrix the experiments use; edit this
  copy with your measured values;
* `runs/` – checkpoints, logs, evaluation tables and figures, written during
  training, so a disconnected session loses at most one PPO update.

Set `USE_DRIVE = False` in the notebook to use the temporary Colab disk instead.

### Additional experiments (seeds, load, system size, ablations)
`notebooks/additional_experiments.ipynb` reuses finished runs from Drive and adds:
extra training seeds with a paired Wilcoxon test, a load sweep (utilization
0.5 to 0.9), transfer to 3, 6 and 8 clouds without retraining, and design
ablations (`encoder="gat1"`, `use_edge_features`, `use_cloud_links`,
`scorer_pair_features` in `ModelConfig`). Finished runs are skipped, so the
notebook can be re-run after a disconnect.

### V2: queue nodes, heuristic-residual scoring, long GPU training
`notebooks/v2_experiments.ipynb` trains the V2 agent next to your V1 runs
(V1 code, checkpoints and results are unchanged; `version="v1"` is the default).
`ExperimentConfig.as_v2()` switches on:

| Setting | Effect |
|---|---|
| `model.queue_nodes` | tasks already placed on a VM (in transit, queued, running) become `job` nodes with `job → VM` edges: priority, remaining run time, slack, whether the new task would overtake them and by how much |
| `model.residual_prior` | VM score = learned correction + learned scale × EarliestFinish ranking; corrections start at zero, so the untrained policy *is* EarliestFinish |
| `ppo.bc_episodes` | warm start before PPO: the critic learns the returns of EarliestFinish episodes (without residual scoring, the policy imitates the heuristic instead) |
| `ppo.num_envs`, `ppo.lr_decay` | parallel environments with one batched forward pass, linear learning-rate decay, 1M steps by default (the notebook uses 500k) |
| resume | after every update the full state is saved to `resume.pt`; `runner.train` continues an interrupted run from its last update |

```python
cfg = ExperimentConfig.load("runs/gat_ppo/config.json").as_v2(total_steps=1_000_000)
runner.train("gat_v2_seed0", cfg)          # ExperimentRunner picks TrainerV2 for version "v2"
```
or `python scripts/train.py --v2 --out runs/gat_v2`. A V2 model can be
evaluated in a V1 environment (it computes its queue nodes itself), so V1 and V2
policies are compared on exactly the same episodes.

### Training options
- **Early stopping:** `ppo.early_stop_patience` evaluations without a relative
  gain of `ppo.early_stop_min_delta` stop training (default 5 and 0.5%;
  0 turns it off). The best model is restored at the end.
- **Seeds:** `seed` controls training; `system_seed` controls the VMs of each
  cloud. Keep `system_seed` fixed when repeating training with several seeds.
- **Logs:** `train_log.csv` and `update_log.csv` have fixed columns; an
  existing log is renamed with a timestamp when a new run starts in the same folder.

### Locally
```bash
pip install -r requirements.txt
bash scripts/download_google_trace.sh 1          # real data (1 of 500 parts)
python scripts/train.py --steps 200000 --out runs/gat_ppo
python scripts/train.py --steps 200000 --encoder mlp --out runs/mlp_ppo
python scripts/evaluate.py --run runs/gat_ppo --extra-run runs/mlp_ppo --episodes 20
pytest                                           # unit tests (no downloads needed)
```
`python scripts/train.py --synthetic --steps 5000` runs without any downloaded data.

### From Python
```python
from mcoffload.config import ExperimentConfig
from mcoffload.env import MultiCloudOffloadingEnv
from mcoffload.agents import PPOAgent, GATPolicy, default_baselines
from mcoffload.experiments import Trainer, Evaluator

cfg = ExperimentConfig.load("configs/default.json")
env = MultiCloudOffloadingEnv(cfg)
eval_env = MultiCloudOffloadingEnv(cfg, system=env.system, workload=env.workload)
agent = PPOAgent(env.encoder.dims, cfg.model, cfg.ppo)
Trainer(env, agent, "runs/gat_ppo", eval_env=eval_env).train()

results = Evaluator(eval_env).compare(default_baselines() + [GATPolicy(agent)], episodes=20)
print(Evaluator.summarize(results))
```

## Project layout

```
mcoffload/
  config.py              nested dataclass configuration (JSON load/save)
  core/
    entities.py          Task, VirtualMachine, Cloud
    network.py           NetworkModel: RTT, bandwidth, egress cost
    infrastructure.py    MultiCloudSystem, InfrastructureBuilder
  workload/
    base.py              WorkloadSource (abstract), DeadlinePolicy
    google_trace.py      Google cluster trace 2011 parser and workload
    csv_workload.py      generic CSV workload
    synthetic.py         synthetic workload (tests only)
  simulation/
    simulator.py         SimPy engine: VMRuntime, MultiCloudSimulator, Estimates
    metrics.py           TaskOutcome, MetricsCollector
    reward.py            RewardFunction
  env/
    features.py          FeatureEncoder, Topology
    graph.py             GraphBuilder -> PyG HeteroData
    multicloud_env.py    Gymnasium environment
  agents/
    base.py              SchedulingPolicy interface
    baselines.py         heuristic policies
    gat_network.py       HeteroGATEncoder, MLPEncoder, GATActorCritic
    ppo.py               PPOAgent, RolloutBuffer, GATPolicy
  experiments/
    trainer.py           Trainer (logs, checkpoints, periodic evaluation)
    trainer_v2.py        TrainerV2 (parallel envs, LR decay), BehaviourCloning warm start
    evaluator.py         Evaluator (same test episodes for every policy)
    runner.py            ExperimentRunner (seeds, load sweep, transfer, paired tests)
scripts/                 train.py, evaluate.py, download_google_trace.sh
notebooks/               colab_quickstart.ipynb, additional_experiments.ipynb,
                         v2_experiments.ipynb
configs/                 default.json (real data), synthetic_quick.json
data/                    latency_rtt_ms.csv (+ downloaded trace, git-ignored)
tests/                   pytest suite
```

## Metrics reported

Deadline-miss rate (overall and per priority; a rejection counts as a miss),
rejection rate, average and 95th-percentile response time, waiting time,
total / execution / egress cost, and offload rate.

## Citing the data

If you use the Google trace, cite: C. Reiss, J. Wilkes, J. L. Hellerstein,
*Google cluster-usage traces: format + schema*, Google Inc., 2011, and
follow the terms in the [cluster-data repository](https://github.com/google/cluster-data).

## License

MIT (see `LICENSE`; put your name in it).
