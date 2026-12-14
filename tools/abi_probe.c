/*
 * ABI guard for the ctypes binding layer.
 *
 * Emits one "KEY=VALUE" line per struct size and per field offset. tests/test_abi.py
 * compiles this against the *fetched* headers and compares the result with the hardcoded
 * Python declarations. If llama.cpp changes a struct, the suite fails before any
 * ctypes structure can silently corrupt memory.
 *
 * Zero-Magic note: the expected values in the test are not derived from this file;
 * both sides are independent, and the test is what forces them to agree.
 */
#include <stdio.h>
#include <stddef.h>
#include "llama.h"

#define SZ(T) printf("sizeof " #T "=%zu\n", sizeof(T))
#define OFF(T, f) printf("offsetof " #T "." #f "=%zu\n", offsetof(T, f))

int main(void) {
    SZ(struct llama_batch);
    OFF(struct llama_batch, n_tokens);
    OFF(struct llama_batch, token);
    OFF(struct llama_batch, embd);
    OFF(struct llama_batch, pos);
    OFF(struct llama_batch, n_seq_id);
    OFF(struct llama_batch, seq_id);
    OFF(struct llama_batch, logits);

    SZ(struct llama_model_params);
    OFF(struct llama_model_params, devices);
    OFF(struct llama_model_params, n_gpu_layers);
    OFF(struct llama_model_params, split_mode);
    OFF(struct llama_model_params, tensor_split);
    OFF(struct llama_model_params, progress_callback);
    OFF(struct llama_model_params, kv_overrides);
    OFF(struct llama_model_params, vocab_only);
    OFF(struct llama_model_params, use_extra_bufts);

    SZ(struct llama_context_params);
    OFF(struct llama_context_params, n_ctx);
    OFF(struct llama_context_params, n_batch);
    OFF(struct llama_context_params, n_ubatch);
    OFF(struct llama_context_params, n_seq_max);
    OFF(struct llama_context_params, n_threads);
    OFF(struct llama_context_params, rope_scaling_type);
    OFF(struct llama_context_params, flash_attn_type);
    OFF(struct llama_context_params, rope_freq_base);
    OFF(struct llama_context_params, yarn_orig_ctx);
    OFF(struct llama_context_params, defrag_thold);
    OFF(struct llama_context_params, cb_eval);
    OFF(struct llama_context_params, type_k);
    OFF(struct llama_context_params, abort_callback);
    OFF(struct llama_context_params, embeddings);
    OFF(struct llama_context_params, offload_kqv);
    OFF(struct llama_context_params, swa_full);
    OFF(struct llama_context_params, kv_unified);

    SZ(llama_token_data);
    OFF(llama_token_data, id);
    OFF(llama_token_data, logit);
    OFF(llama_token_data, p);

    SZ(llama_token_data_array);
    OFF(llama_token_data_array, data);
    OFF(llama_token_data_array, size);
    OFF(llama_token_data_array, selected);
    OFF(llama_token_data_array, sorted);

    SZ(struct llama_sampler_chain_params);

    /* enum values the binding layer hardcodes */
    printf("llama_rope_type_none=%d\n", (int) LLAMA_ROPE_TYPE_NONE);
    printf("llama_rope_type_norm=%d\n", (int) LLAMA_ROPE_TYPE_NORM);
    return 0;
}
