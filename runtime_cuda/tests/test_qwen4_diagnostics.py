from types import SimpleNamespace

import pytest
import torch

from runtime_cuda.qwen4.codec import ColdExpertBlobStore
from runtime_cuda.qwen4.diagnostics import measure_tokens


@pytest.fixture
def target(tmp_path):
    (tmp_path / "experts.bin").write_bytes(b"ab")
    parts = [{"side": "gu", "name": "codes", "dtype": "uint8", "shape": [1], "nbytes": 1}]
    index = {
        str(i): {"offset": i, "nbytes": 1, "parts": parts, "gu_fmt": "rtr2", "dn_fmt": "rtr2"}
        for i in range(2)
    }
    store = ColdExpertBlobStore(tmp_path, [{"experts": {"cold_file": "experts.bin", "cold_index": index}}])
    try:
        yield SimpleNamespace(device=torch.device("cpu"), cold_store=store,
                              active_router_mode="stock", kv_mode="bf16")
    finally:
        store.close()


def test_phase_counters_and_bounded_trace(target):
    store = target.cold_store

    def tokens():
        store.get_expert_raw(0, 0)
        yield 10
        store.get_expert_raw(0, 0)
        store.get_expert_raw(0, 1)
        yield 11

    ids, metrics = measure_tokens(target, tokens(), trace_steps=1)
    assert ids == [10, 11]
    assert len(metrics["token_intervals_seconds"]) == 2
    assert metrics["expert_trace"] == [{"step": 0, "layer": 0, "expert": 0, "read_bytes": 1}]
    prefill, decode = (metrics["phases"][phase] for phase in ("prefill", "decode"))
    assert (prefill["cold_requests"], prefill["cold_misses"], prefill["expert_read_bytes"]) == (1, 1, 1)
    assert (decode["cold_requests"], decode["cold_misses"], decode["expert_read_bytes"]) == (2, 1, 1)
    assert sum(phase["layers"][0]["expert_read_bytes"] for phase in (prefill, decode)) == store.bytes_read
    assert store.read_observer is None


def test_restores_observer_after_failed_generation(target):
    original = lambda *_: None
    target.cold_store.read_observer = original

    def tokens():
        yield 10
        raise RuntimeError("generation failed")

    with pytest.raises(RuntimeError, match="generation failed"):
        measure_tokens(target, tokens())
    assert target.cold_store.read_observer is original


def test_trace_capacity_does_not_limit_counters(target, monkeypatch):
    monkeypatch.setattr("runtime_cuda.qwen4.diagnostics._MAX_TRACE_RECORDS", 1)

    def tokens():
        target.cold_store.get_expert_raw(0, 0)
        target.cold_store.get_expert_raw(0, 1)
        yield 10

    _, metrics = measure_tokens(target, tokens(), trace_steps=1)
    assert len(metrics["expert_trace"]) == metrics["dropped_trace_records"] == 1
    assert metrics["phases"]["prefill"]["expert_read_bytes"] == 2
