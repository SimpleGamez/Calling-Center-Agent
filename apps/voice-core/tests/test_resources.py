import os

import pytest
from fastapi.testclient import TestClient

from voicecore.config import Settings, load_settings
from voicecore.resources import (
    GpuInfo,
    HardwareInfo,
    ModelPlanError,
    ResourceBudget,
    ResourceMonitor,
    Sample,
    apply_thread_env,
    check_model_plan,
    pick_profile,
    plan_from_profile,
)
from voicecore.server import create_app

# Reference machine: i5-12450H, 16 GB, RTX 3050 4 GB
LAPTOP = HardwareInfo(cpu_logical=12, cpu_physical=8, ram_total_mb=16109, gpus=[GpuInfo(0, "RTX 3050 Laptop", 4096)])


def _sample(cpu=20.0, avail=8000, vram_used=500, vram_total=4096):
    return Sample(cpu_pct=cpu, ram_available_mb=avail, proc_rss_mb=200, proc_cpu_pct=1.0, vram_used_mb=vram_used, vram_total_mb=vram_total)


class Feed:
    def __init__(self, *samples):
        self.samples = list(samples)

    def __call__(self):
        return self.samples.pop(0) if len(self.samples) > 1 else self.samples[0]


def test_budget_keeps_20_percent_free_on_laptop():
    b = ResourceBudget.from_hardware(LAPTOP)
    assert b.cpus_allowed == 9  # floor(12 * 0.8)
    assert b.cpu_limit_pct == 80
    assert b.ram_min_available_mb == 3221
    assert b.vram_budget_mb == 3276
    assert b.native_threads == 4


@pytest.mark.parametrize("reserve,cpus", [(0.15, 10), (0.20, 9), (0.5, 6)])
def test_budget_reserve_configurable(reserve, cpus):
    assert ResourceBudget.from_hardware(LAPTOP, reserve_cpu=reserve).cpus_allowed == cpus


def test_budget_rejects_bad_reserve():
    with pytest.raises(ValueError):
        ResourceBudget.from_hardware(LAPTOP, reserve_ram=1.0)


def test_profile_detection():
    assert pick_profile(LAPTOP) == "gpu-4gb"
    assert pick_profile(HardwareInfo(8, 4, 16000)) == "cpu"
    assert pick_profile(HardwareInfo(32, 16, 64000, [GpuInfo(0, "L4", 23034)])) == "gpu-16gb"


def test_laptop_profile_model_plan_fits_vram_budget():
    s = load_settings(profile="gpu-4gb")
    assert s.max_concurrent_calls == 3 and s.reserve_cpu == 0.20
    vram, ram = plan_from_profile(s.profile_data)
    b = ResourceBudget.from_hardware(LAPTOP)
    assert sum(vram.values()) <= b.vram_budget_mb, vram
    # with typical free RAM on the reference box (~6.5 GB) the plan fits while keeping 20% free
    rep = check_model_plan(b, vram, ram, available_ram_mb=6500)
    assert rep["problems"] == []


def test_model_plan_refuses_when_ram_too_tight():
    b = ResourceBudget.from_hardware(LAPTOP)
    with pytest.raises(ModelPlanError, match="RAM plan"):
        check_model_plan(b, {}, {"llm": 2000, "asr": 1500}, available_ram_mb=5000)
    with pytest.raises(ModelPlanError, match="GPU plan"):
        check_model_plan(b, {"llm": 3000, "tts": 900}, {}, available_ram_mb=12000)


def test_all_profiles_load():
    for name in ("cpu", "gpu-4gb", "gpu-16gb"):
        s = load_settings(profile=name)
        assert s.profile == name and s.profile_data["models"]


def test_env_overrides_profile(monkeypatch):
    monkeypatch.setenv("VC_RESERVE_CPU", "0.15")
    assert load_settings(profile="gpu-4gb").reserve_cpu == 0.15


def test_monitor_admission_cpu_smoothed():
    b = ResourceBudget.from_hardware(LAPTOP)
    m = ResourceMonitor(b, sampler=Feed(_sample(cpu=95)), alpha=0.5)
    m.cpu_ema = 30.0
    m.poll()  # ema = 62.5: a single spike is not enough
    assert m.admit_call()[0]
    m.poll()  # 78.75
    m.poll()  # 86.9
    ok, why = m.admit_call()
    assert not ok and "cpu" in why and m.level == "high"


def test_monitor_admission_ram_and_vram():
    b = ResourceBudget.from_hardware(LAPTOP)
    m = ResourceMonitor(b, sampler=Feed(_sample(avail=3000)))
    m.poll()
    ok, why = m.admit_call()
    assert not ok and "ram" in why
    m2 = ResourceMonitor(b, sampler=Feed(_sample(vram_used=3400)))
    m2.poll()
    assert not m2.admit_call()[0]
    m3 = ResourceMonitor(b, sampler=Feed(_sample(avail=1200)))
    m3.poll()
    assert m3.level == "critical"


def test_can_allocate_preserves_reserve():
    b = ResourceBudget.from_hardware(LAPTOP)
    m = ResourceMonitor(b, sampler=Feed(_sample(avail=5000, vram_used=1000)))
    assert m.can_allocate(ram_mb=1500)[0]
    ok, why = m.can_allocate(ram_mb=2000)  # would leave 3000 < 3221
    assert not ok and "free" in why
    assert m.can_allocate(vram_mb=2200)[0]
    assert not m.can_allocate(vram_mb=2400)[0]


def test_pressure_callbacks():
    b = ResourceBudget.from_hardware(LAPTOP)
    feed = Feed(_sample(avail=8000), _sample(avail=3000), _sample(avail=8000))
    m = ResourceMonitor(b, sampler=feed)
    seen = []
    m.on_pressure_change(seen.append)
    m.poll(), m.poll(), m.poll()
    assert seen == ["high", "ok"]


def test_server_refuses_calls_under_pressure():
    b = ResourceBudget.from_hardware(LAPTOP)
    m = ResourceMonitor(b, sampler=Feed(_sample(avail=2500)))
    app = create_app(Settings(log_json=False, resource_guard=True, monitor_interval_s=60), monitor=m)
    with TestClient(app) as c:
        r = c.get("/readyz")
        assert r.status_code == 503 and "ram" in r.json()["reason"]
        res = c.get("/resources").json()
        assert res["budget"]["vram_budget_mb"] == 3276
        twiml = c.post("/telephony/twilio/voice", data={"CallSid": "CA1"}).text
        assert "<Hangup/>" in twiml  # polite refusal instead of a degraded call


def test_server_admits_when_healthy():
    b = ResourceBudget.from_hardware(LAPTOP)
    m = ResourceMonitor(b, sampler=Feed(_sample()))
    with TestClient(create_app(Settings(log_json=False, monitor_interval_s=60), monitor=m)) as c:
        assert c.get("/readyz").json()["ready"] is True


def test_apply_thread_env_caps_but_respects_lower(monkeypatch):
    b = ResourceBudget.from_hardware(LAPTOP)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setenv("MKL_NUM_THREADS", "64")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    apply_thread_env(b)
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert os.environ["MKL_NUM_THREADS"] == "4"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "4"
