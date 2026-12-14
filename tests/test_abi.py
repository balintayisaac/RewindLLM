"""ABI guard: the C headers and the ctypes declarations must agree exactly.

These numbers are read off the b6500 headers by a gcc-compiled probe, not copied from
the binding layer. engine/llama_bindings.py declares the mirrored ctypes structures and
asserts the same values at import time, so a mismatch can never reach a decode call.
"""
from __future__ import annotations

EXPECTED = {
    # llama_batch — 7 members, one int + 6 pointers
    "sizeof struct llama_batch": 56,
    "offsetof struct llama_batch.n_tokens": 0,
    "offsetof struct llama_batch.token": 8,
    "offsetof struct llama_batch.embd": 16,
    "offsetof struct llama_batch.pos": 24,
    "offsetof struct llama_batch.n_seq_id": 32,
    "offsetof struct llama_batch.seq_id": 40,
    "offsetof struct llama_batch.logits": 48,
    # llama_model_params
    "sizeof struct llama_model_params": 72,
    "offsetof struct llama_model_params.devices": 0,
    "offsetof struct llama_model_params.n_gpu_layers": 16,
    "offsetof struct llama_model_params.split_mode": 20,
    "offsetof struct llama_model_params.tensor_split": 32,
    "offsetof struct llama_model_params.progress_callback": 40,
    "offsetof struct llama_model_params.kv_overrides": 56,
    "offsetof struct llama_model_params.vocab_only": 64,
    "offsetof struct llama_model_params.use_extra_bufts": 68,
    # llama_context_params
    "sizeof struct llama_context_params": 120,
    "offsetof struct llama_context_params.n_ctx": 0,
    "offsetof struct llama_context_params.n_batch": 4,
    "offsetof struct llama_context_params.n_ubatch": 8,
    "offsetof struct llama_context_params.n_seq_max": 12,
    "offsetof struct llama_context_params.n_threads": 16,
    "offsetof struct llama_context_params.rope_scaling_type": 24,
    "offsetof struct llama_context_params.flash_attn_type": 36,
    "offsetof struct llama_context_params.rope_freq_base": 40,
    "offsetof struct llama_context_params.yarn_orig_ctx": 64,
    "offsetof struct llama_context_params.defrag_thold": 68,
    "offsetof struct llama_context_params.cb_eval": 72,
    "offsetof struct llama_context_params.type_k": 88,
    "offsetof struct llama_context_params.abort_callback": 96,
    "offsetof struct llama_context_params.embeddings": 112,
    "offsetof struct llama_context_params.offload_kqv": 113,
    "offsetof struct llama_context_params.swa_full": 116,
    "offsetof struct llama_context_params.kv_unified": 117,
    # token data — sizes AND field offsets: a same-size field reorder must not slip through
    "sizeof llama_token_data": 12,
    "offsetof llama_token_data.id": 0,
    "offsetof llama_token_data.logit": 4,
    "offsetof llama_token_data.p": 8,
    "sizeof llama_token_data_array": 32,
    "offsetof llama_token_data_array.data": 0,
    "offsetof llama_token_data_array.size": 8,
    "offsetof llama_token_data_array.selected": 16,
    "offsetof llama_token_data_array.sorted": 24,
    "sizeof struct llama_sampler_chain_params": 1,
    # enums the binding layer hardcodes
    "llama_rope_type_none": -1,
    "llama_rope_type_norm": 0,
}


def test_probe_reports_every_expected_key(probe_output: dict[str, int]) -> None:
    missing = sorted(set(EXPECTED) - set(probe_output))
    assert not missing, f"abi_probe.c did not report: {missing}"


def test_struct_sizes_and_offsets(probe_output: dict[str, int]) -> None:
    wrong = {
        key: (expected, probe_output[key])
        for key, expected in EXPECTED.items()
        if probe_output[key] != expected
    }
    assert not wrong, "ABI drift (key: expected vs actual): " + repr(wrong)


def test_batch_layout_is_pointer_clean(probe_output: dict[str, int]) -> None:
    """Every llama_batch pointer member must be 8-byte aligned on x86-64."""
    for field in ("token", "embd", "pos", "n_seq_id", "seq_id", "logits"):
        offset = probe_output[f"offsetof struct llama_batch.{field}"]
        assert offset % 8 == 0, f"{field} at unaligned offset {offset}"
