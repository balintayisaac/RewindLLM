"""KV accounting: the telemetry numbers are the ones the manager and the calls measured."""
from __future__ import annotations

import json

from rewindllm import Session

PROMPT = "A list of three fruits is:"


def _open(**kwargs) -> Session:
    defaults = dict(prompt=PROMPT, max_tokens=None, n_ctx=512, n_seq_max=2,
                    n_batch=64, n_ubatch=64, cfg={"temperature": 0.0},
                    budget_bytes=8 << 20, spill_dir=".rewind-test-accounting")
    defaults.update(kwargs)
    return Session(**defaults)


def test_telemetry_reports_measured_bytes_budget_and_timings():
    with _open() as session:
        before = session.telemetry()
        assert before.last_step_ms is None and before.last_restore_ms is None
        assert before.kv_bytes_per_token > 0
        assert before.kv_total_bytes == before.kv_bytes_per_token * 512
        assert before.kv_budget_bytes == 8 << 20

        session.run(2)
        after_step = session.telemetry()
        assert after_step.last_step_ms is not None and after_step.last_step_ms > 0
        assert after_step.snapshot_count >= 1
        assert after_step.kv_live_bytes > 0

        tip = session.path()[-1]
        session.fork(tip.node_id, tip.candidates[0].token_id)
        after_fork = session.telemetry()
        assert after_fork.last_restore_ms is not None and after_fork.last_restore_ms > 0

        wire = after_fork.to_wire()
        assert wire["type"] == "telemetry"
        assert json.loads(json.dumps(wire)) == wire
        assert wire["kv_bytes_per_token"] == after_fork.kv_bytes_per_token
        assert wire["kv_budget_bytes"] == 8 << 20
