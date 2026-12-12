import numpy as np
import pytest

from mcoffload.config import ExperimentConfig
from mcoffload.core import InfrastructureBuilder, NetworkModel, Task, VirtualMachine
from mcoffload.simulation import MultiCloudSimulator
from mcoffload.workload import GoogleTraceWorkload, WorkloadFactory, map_priority


def _task(**kw):
    base = dict(task_id=0, arrival_time=0.0, source_cloud=0, required_services=frozenset({1}),
                required_os=None, cpu_work=10.0, memory_gb=1.0, disk_gb=1.0,
                data_size_mb=10.0, priority=1, deadline=100.0)
    base.update(kw)
    return Task(**base)


def test_config_json_roundtrip(tmp_path):
    cfg = ExperimentConfig()
    cfg.workload.tasks_per_episode = 123
    path = tmp_path / "cfg.json"
    cfg.save(str(path))
    loaded = ExperimentConfig.load(str(path))
    assert loaded == cfg
    assert loaded.infrastructure.clouds[0].provider == "aws"


def test_vm_feasibility_and_cost():
    vm = VirtualMachine(0, 0, "t", os_id=1, services=frozenset({1, 2}), vcpus=2,
                        cpu_speed=2.0, memory_gb=4, disk_gb=10, price_per_hour=7.2)
    assert vm.can_host(_task())
    assert not vm.can_host(_task(required_services=frozenset({3})))
    assert not vm.can_host(_task(required_os=0))
    assert not vm.can_host(_task(memory_gb=8))
    assert vm.execution_time(_task()) == pytest.approx(5.0)
    assert vm.execution_cost(_task()) == pytest.approx(5.0 * 7.2 / 3600 / 2)


def test_network_transfer_and_egress():
    net = NetworkModel(np.array([[1.0, 100.0], [100.0, 1.0]]),
                       np.array([[10000.0, 80.0], [80.0, 10000.0]]), [0.1, 0.2])
    assert net.transfer_time(0, 0, 100) == 0.0
    assert net.transfer_time(0, 1, 10) == pytest.approx(0.05 + 10 * 8 / 80)
    assert net.egress_cost(1, 0, 1024) == pytest.approx(0.2)


def test_builder_covers_services_and_uses_provider_catalogue():
    cfg = ExperimentConfig.synthetic()
    system = InfrastructureBuilder(cfg.infrastructure).build(np.random.default_rng(3))
    for s in range(cfg.infrastructure.num_services):
        assert sum(s in vm.services for vm in system.vms) >= cfg.infrastructure.min_vms_per_service
    assert {vm.os_id for vm in system.vms} == set(range(cfg.infrastructure.num_os))
    providers = {vt.name: vt.provider for vt in cfg.infrastructure.vm_types}
    for cloud, cc in zip(system.clouds, cfg.infrastructure.clouds):
        assert all(providers[vm.type_name] == cc.provider for vm in cloud.vms)


def test_simulator_completes_every_task(small_config):
    rng = np.random.default_rng(0)
    system = InfrastructureBuilder(small_config.infrastructure).build(rng)
    tasks = WorkloadFactory.create(small_config).generate(system, rng)
    sim = MultiCloudSimulator(system)
    sim.reset(tasks)
    while (t := sim.advance_to_next_decision()) is not None:
        feasible = np.flatnonzero(system.feasibility_mask(t))
        sim.decide(int(feasible[0]))
    sim.finish()
    assert len(sim.metrics.outcomes) == len(tasks)
    assert all(t.finish_time is not None for t in tasks)


def test_priority_queue_serves_high_priority_first():
    cfg = ExperimentConfig.synthetic()
    cfg.infrastructure.clouds = cfg.infrastructure.clouds[:1]
    cfg.infrastructure.clouds[0].vms = 1
    cfg.infrastructure.vm_types = [cfg.infrastructure.vm_types[0]]
    cfg.infrastructure.min_vms_per_service = 1
    cfg.infrastructure.num_os = 1
    system = InfrastructureBuilder(cfg.infrastructure).build(np.random.default_rng(0))
    svc = frozenset({next(iter(system.vms[0].services))})
    vcpus = system.vms[0].vcpus
    # fill all cores, then a low- and a high-priority task arrive
    tasks = [_task(task_id=i, arrival_time=0.0, required_services=svc, priority=0)
             for i in range(vcpus)]
    tasks += [_task(task_id=vcpus, arrival_time=1.0, required_services=svc, priority=0),
              _task(task_id=vcpus + 1, arrival_time=2.0, required_services=svc, priority=2)]
    sim = MultiCloudSimulator(system)
    sim.reset(tasks)
    while sim.advance_to_next_decision() is not None:
        sim.decide(0)
    sim.finish()
    low, high = tasks[-2], tasks[-1]
    assert high.start_time <= low.start_time


def test_google_trace_parsing(fake_google_trace):
    ev, cons = fake_google_trace
    cfg = ExperimentConfig.synthetic()
    cfg.workload.kind = "google2011"
    cfg.workload.trace_paths = [ev]
    cfg.workload.constraint_paths = [cons]
    cfg.workload.tasks_per_episode = 50
    cfg.workload.time_scale = 0.0
    rng = np.random.default_rng(0)
    system = InfrastructureBuilder(cfg.infrastructure).build(rng)
    wl = WorkloadFactory.create(cfg)
    assert isinstance(wl, GoogleTraceWorkload)
    assert len(wl.table) == 90
    tasks = wl.generate(system, rng)
    assert len(tasks) == 50
    assert all(system.feasibility_mask(t).any() for t in tasks)
    assert all(t.deadline > t.arrival_time for t in tasks)
    assert {t.priority for t in tasks} <= {0, 1, 2}
    assert [map_priority(p) for p in (0, 1, 2, 8, 9, 11)] == [0, 0, 1, 1, 2, 2]


def test_latency_csv_roundtrip(tmp_path):
    cfg = ExperimentConfig.synthetic()
    system = InfrastructureBuilder(cfg.infrastructure).build(np.random.default_rng(0))
    path = tmp_path / "rtt.csv"
    system.network.to_csv(str(path), system.clouds, note="measured")
    loaded = NetworkModel.from_csv(str(path), system.clouds)
    assert np.allclose(loaded.rtt_ms, np.round(system.network.rtt_ms, 1))
