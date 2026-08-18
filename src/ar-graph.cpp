#include "ar-graph.h"

#include <algorithm>
#include <vector>
#include <utility>

// ── Helper: ensure tensor is F32 (for bias add after quantization) ──
static struct ggml_tensor * ensure_f32(struct ggml_context * ctx, struct ggml_tensor * t) {
    if (!t) return nullptr;
    if (t->type != GGML_TYPE_F32) return ggml_cast(ctx, t, GGML_TYPE_F32);
    return t;
}

static size_t ar_max_graph_nodes(const diffuse_model * model) {
    return (size_t)model->hparams.n_layer * 4096
         + (size_t)model->hparams.n_layer * 8 + 256;
}

static bool ar_set_scheduled_inputs(
        struct ggml_cgraph * graph,
        const int32_t * tokens,
        int n_new,
        int n_past,
        const ar_kv_cache * cache) {
    struct ggml_tensor * inp_tokens = ggml_graph_get_tensor(graph, "inp_tokens");
    struct ggml_tensor * inp_pos = ggml_graph_get_tensor(graph, "inp_pos");
    struct ggml_tensor * attn_mask = ggml_graph_get_tensor(graph, "attn_mask");
    if (inp_tokens == nullptr || inp_pos == nullptr || attn_mask == nullptr) {
        DIFFUSE_LOG("scheduled autoregressive graph inputs not found");
        return false;
    }

    ggml_backend_tensor_set(inp_tokens, tokens, 0, n_new * sizeof(int32_t));

    std::vector<int32_t> positions(n_new);
    for (int i = 0; i < n_new; ++i) positions[i] = n_past + i;
    ggml_backend_tensor_set(inp_pos, positions.data(), 0,
                            positions.size() * sizeof(int32_t));

    const int n_kv = n_past + n_new;
    const ggml_fp16_t zero_f16 = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf_f16 = ggml_fp32_to_fp16(-INFINITY);
    const int sliding_window = cache->sliding_window;
    std::vector<ggml_fp16_t> mask((size_t)n_kv * n_new);
    for (int q = 0; q < n_new; ++q) {
        const int q_abs = n_past + q;
        for (int k = 0; k < n_kv; ++k) {
            bool visible = k <= q_abs;
            if (sliding_window > 0 && q_abs - k >= sliding_window) {
                visible = false;
            }
            mask[(size_t)q * n_kv + k] = visible ? zero_f16 : ninf_f16;
        }
    }
    ggml_backend_tensor_set(attn_mask, mask.data(), 0,
                            mask.size() * sizeof(ggml_fp16_t));

    if (n_past == 0) return true;

    const size_t cache_bytes = (size_t)n_past * cache->pos_stride() * sizeof(float);
    char name_buf[32];
    for (int il = 0; il < cache->n_layer; ++il) {
        if ((size_t)il < cache->skip_layers.size() && cache->skip_layers[il]) continue;

        snprintf(name_buf, sizeof(name_buf), "Kcache.%02d", il);
        struct ggml_tensor * K_t = ggml_graph_get_tensor(graph, name_buf);
        snprintf(name_buf, sizeof(name_buf), "Vcache.%02d", il);
        struct ggml_tensor * V_t = ggml_graph_get_tensor(graph, name_buf);
        if (K_t == nullptr || V_t == nullptr) {
            DIFFUSE_LOG("scheduled autoregressive K/V inputs not found for layer %d", il);
            return false;
        }
        ggml_backend_tensor_set(K_t, cache->k_data(il), 0, cache_bytes);
        ggml_backend_tensor_set(V_t, cache->v_data(il), 0, cache_bytes);
    }

    return true;
}

// ── Build autoregressive forward graph ──────────────────────────
//
// Standard transformer with causal attention and KV cache.
// Uses ggml_flash_attn_ext for fused attention (handles GQA natively).
//   1. Causal mask via F16 mask tensor + flash attention kernel
//   2. KV cache append (only compute new tokens' K,V)
//   3. RoPE with absolute positions (n_past + i)
//   4. No GQA expansion needed (flash_attn broadcasts n_head_kv → n_head)
//
// n_new:  number of NEW tokens (full prompt for prefill, 1 for decode)
// n_past: number of tokens already in KV cache

static struct ggml_cgraph * ar_build_graph(
        diffuse_context * dctx,
        struct ggml_context * ctx,
        const int32_t * tokens,
        int n_new,
        int n_past,
        ar_kv_cache * cache,
        bool profile = false) {

    const auto & model = *dctx->model;
    const auto & hp    = model.hparams;
    const int n_embd      = (int)hp.n_embd;
    const int n_head      = (int)hp.n_head;
    const int n_head_kv   = (int)hp.n_head_kv;
    const int n_embd_head = (int)hp.n_embd_head();
    const int n_layer     = (int)hp.n_layer;
    const int n_kv        = n_past + n_new;  // total KV length

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx,
            (size_t)(4096 * n_layer + n_layer * 4 + 256), false);

    // ── Input tokens ─────────────────────────────────────────────
    struct ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_new);
    ggml_set_name(inp_tokens, "inp_tokens");
    ggml_set_input(inp_tokens);
    if (inp_tokens->data != nullptr) {
        memcpy(inp_tokens->data, tokens, n_new * sizeof(int32_t));
    }

    // ── Position indices for new tokens ──────────────────────────
    struct ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_new);
    ggml_set_name(inp_pos, "inp_pos");
    ggml_set_input(inp_pos);
    if (inp_pos->data != nullptr) {
        int32_t * pos_data = (int32_t *)inp_pos->data;
        for (int i = 0; i < n_new; i++) {
            pos_data[i] = n_past + i;
        }
    }

    // ── Causal attention mask (F16 for ggml_flash_attn_ext) ──────
    // Shape: [n_kv, n_new] — broadcasts over heads and batch dims
    // mask[k, q] = 0.0 if position k can be attended by query q, else -inf
    // For causal: q at absolute position (n_past+q) can see positions 0..(n_past+q)
    struct ggml_tensor * attn_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_new);
    ggml_set_name(attn_mask, "attn_mask");
    ggml_set_input(attn_mask);
    if (attn_mask->data != nullptr) {
        ggml_fp16_t * mask_data = (ggml_fp16_t *)attn_mask->data;
        const ggml_fp16_t zero_f16 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf_f16 = ggml_fp32_to_fp16(-INFINITY);
        const int sw = (cache && cache->sliding_window > 0) ? cache->sliding_window : 0;
        for (int q = 0; q < n_new; q++) {
            int q_abs = n_past + q;
            for (int k = 0; k < n_kv; k++) {
                bool visible = (k <= q_abs);
                if (sw > 0 && q_abs - k >= sw) visible = false;
                mask_data[q * n_kv + k] = visible ? zero_f16 : ninf_f16;
            }
        }
    }

    // ── Embedding lookup ─────────────────────────────────────────
    struct ggml_tensor * cur = ggml_get_rows(ctx, model.tok_embd, inp_tokens);

    // Profile tensors collected here, added to graph after main forward
    std::vector<struct ggml_tensor *> profile_tensors;

    // ── Transformer layers ───────────────────────────────────────
    for (int il = 0; il < n_layer; il++) {
        // Layer skip (VSIDS-inspired): skip least important layers during decode
        if (cache && !cache->skip_layers.empty() &&
            (size_t)il < cache->skip_layers.size() && cache->skip_layers[il]) {
            continue;
        }

        struct ggml_tensor * layer_input = profile ? cur : nullptr;

        const auto & layer = model.layers[il];
        struct ggml_tensor * residual = cur;

        // Pre-attention RMSNorm
        cur = ggml_rms_norm(ctx, cur, hp.rms_norm_eps);
        {
            struct ggml_tensor * norm_w = layer.attn_norm;
            if (norm_w->type != GGML_TYPE_F32) {
                norm_w = ggml_cast(ctx, norm_w, GGML_TYPE_F32);
            }
            cur = ggml_mul(ctx, cur, norm_w);
        }

        // QKV projections for new tokens only
        struct ggml_tensor * Q = ggml_mul_mat(ctx, layer.wq, cur);
        struct ggml_tensor * K_new = ggml_mul_mat(ctx, layer.wk, cur);
        struct ggml_tensor * V_new = ggml_mul_mat(ctx, layer.wv, cur);

        // Add QKV biases if present (Qwen2.5)
        if (layer.bq) Q = ggml_add(ctx, Q, ensure_f32(ctx, layer.bq));
        if (layer.bk) K_new = ggml_add(ctx, K_new, ensure_f32(ctx, layer.bk));
        if (layer.bv) V_new = ggml_add(ctx, V_new, ensure_f32(ctx, layer.bv));

        // Reshape: [n_embd, n_new] → [n_embd_head, n_head(_kv), n_new]
        Q     = ggml_reshape_3d(ctx, Q,     n_embd_head, n_head,    n_new);
        K_new = ggml_reshape_3d(ctx, K_new, n_embd_head, n_head_kv, n_new);
        V_new = ggml_reshape_3d(ctx, V_new, n_embd_head, n_head_kv, n_new);

        // RoPE on Q and K_new with absolute positions
        Q = ggml_rope_ext(ctx, Q, inp_pos, nullptr, n_embd_head,
                          GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta,
                          1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        K_new = ggml_rope_ext(ctx, K_new, inp_pos, nullptr, n_embd_head,
                              GGML_ROPE_TYPE_NEOX, 0, hp.rope_theta,
                              1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        // Materialize independent K,V outputs for cache extraction.
        {
            char name_buf[32];
            struct ggml_tensor * K_cache = ggml_dup(ctx, K_new);
            snprintf(name_buf, sizeof(name_buf), "Kn.%02d", il);
            ggml_set_name(K_cache, name_buf);
            ggml_set_output(K_cache);
            ggml_build_forward_expand(gf, K_cache);

            struct ggml_tensor * V_cache = ggml_dup(ctx, V_new);
            snprintf(name_buf, sizeof(name_buf), "Vn.%02d", il);
            ggml_set_name(V_cache, name_buf);
            ggml_set_output(V_cache);
            ggml_build_forward_expand(gf, V_cache);
        }

        // ── Build full K,V: concat cached + new ─────────────────
        struct ggml_tensor * K_full;
        struct ggml_tensor * V_full;

        if (n_past > 0) {
            // Zero-copy: point GGML tensor directly at cache memory
            // Shape: [n_embd_head, n_head_kv, n_past]
            struct ggml_tensor * K_cached = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,
                    n_embd_head, n_head_kv, n_past);
            char name_buf[32];
            snprintf(name_buf, sizeof(name_buf), "Kcache.%02d", il);
            ggml_set_name(K_cached, name_buf);
            ggml_set_input(K_cached);
            if (K_cached->data != nullptr) {
                K_cached->data = (void *)cache->k_data(il);
            }

            struct ggml_tensor * V_cached = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,
                    n_embd_head, n_head_kv, n_past);
            snprintf(name_buf, sizeof(name_buf), "Vcache.%02d", il);
            ggml_set_name(V_cached, name_buf);
            ggml_set_input(V_cached);
            if (V_cached->data != nullptr) {
                V_cached->data = (void *)cache->v_data(il);
            }

            K_full = ggml_concat(ctx, K_cached, K_new, 2);
            V_full = ggml_concat(ctx, V_cached, V_new, 2);
        } else {
            K_full = K_new;
            V_full = V_new;
        }
        // K_full, V_full: [n_embd_head, n_head_kv, n_kv]

        // ── Flash Attention (fused, handles GQA natively) ─────────
        // ggml_flash_attn_ext expects:
        //   Q: [n_embd_head, n_new,  n_head,    1]
        //   K: [n_embd_head, n_kv,   n_head_kv, 1]
        //   V: [n_embd_head, n_kv,   n_head_kv, 1]  (NOT transposed, contiguous)
        //   mask: [n_kv, n_new, 1, 1] (F16)
        //   result: [n_embd_head, n_head, n_new, 1] (already permuted)
        //
        // GQA broadcast: n_head % n_head_kv == 0 → handled by kernel

        // Q: [n_embd_head, n_head, n_new] → [n_embd_head, n_new, n_head]
        Q = ggml_permute(ctx, Q, 0, 2, 1, 3);
        // K: [n_embd_head, n_head_kv, n_kv] → [n_embd_head, n_kv, n_head_kv]
        K_full = ggml_permute(ctx, K_full, 0, 2, 1, 3);
        // V: same permutation, must be contiguous
        V_full = ggml_cont(ctx, ggml_permute(ctx, V_full, 0, 2, 1, 3));

        float scale = 1.0f / sqrtf((float)n_embd_head);
        struct ggml_tensor * attn_out = ggml_flash_attn_ext(
                ctx, Q, K_full, V_full, attn_mask,
                scale, 0.0f, 0.0f);

        // Result: [n_embd_head, n_head, n_new, 1] → [n_embd, n_new]
        attn_out = ggml_reshape_2d(ctx, attn_out, n_embd, n_new);

        // Output projection
        cur = ggml_mul_mat(ctx, layer.wo, attn_out);
        cur = ggml_add(ctx, cur, residual);

        // ── FFN (SwiGLU) ─────────────────────────────────────────
        residual = cur;
        cur = ggml_rms_norm(ctx, cur, hp.rms_norm_eps);
        {
            struct ggml_tensor * norm_w = layer.ffn_norm;
            if (norm_w->type != GGML_TYPE_F32) {
                norm_w = ggml_cast(ctx, norm_w, GGML_TYPE_F32);
            }
            cur = ggml_mul(ctx, cur, norm_w);
        }

        struct ggml_tensor * gate = ggml_mul_mat(ctx, layer.ffn_gate, cur);
        struct ggml_tensor * up   = ggml_mul_mat(ctx, layer.ffn_up,   cur);
        gate = ggml_silu(ctx, gate);
        cur  = ggml_mul(ctx, gate, up);
        cur  = ggml_mul_mat(ctx, layer.ffn_down, cur);

        cur = ggml_add(ctx, cur, residual);

        // Layer importance profiling: ||layer_output - layer_input||²
        // Used to identify least important layers for skip during decode
        if (profile && layer_input) {
            struct ggml_tensor * delta = ggml_sub(ctx, cur, layer_input);
            struct ggml_tensor * dsq = ggml_sum(ctx, ggml_sqr(ctx, delta));
            char name_buf[32];
            snprintf(name_buf, sizeof(name_buf), "limp.%02d", il);
            ggml_set_name(dsq, name_buf);
            ggml_set_output(dsq);
            profile_tensors.push_back(dsq);
        }
    }

    // ── Final norm + logits ──────────────────────────────────────
    cur = ggml_rms_norm(ctx, cur, hp.rms_norm_eps);
    {
        struct ggml_tensor * norm_w = model.output_norm;
        if (norm_w->type != GGML_TYPE_F32) {
            norm_w = ggml_cast(ctx, norm_w, GGML_TYPE_F32);
        }
        cur = ggml_mul(ctx, cur, norm_w);
    }
    cur = ggml_mul_mat(ctx, model.output, cur);
    ggml_set_name(cur, "logits");
    ggml_set_output(cur);

    ggml_build_forward_expand(gf, cur);

    // Add profiling tensors to forward graph (they depend on layer outputs
    // already in the graph, so only sub/sqr/sum nodes get added)
    for (auto * pt : profile_tensors) {
        ggml_build_forward_expand(gf, pt);
    }

    return gf;
}

// ── Execute forward pass and extract K,V into cache ──────────────
static bool ar_forward_impl(
        diffuse_context * ctx,
        const int32_t * tokens,
        int n_new,
        ar_kv_cache * cache,
        float * logits_out,
        bool profile = false) {

    const auto & hp = ctx->model->hparams;
    const int n_past = cache->n_past;
    const int n_kv   = n_past + n_new;

    // ── Compute buffer sizing ────────────────────────────────────
    // flash_attn_ext: no GQA expansion, no full attention matrix materialization
    size_t per_layer = (size_t)n_new * hp.n_embd * sizeof(float) * 10  // QKV proj + norms
                     + (size_t)n_new * hp.n_ff   * sizeof(float) * 3   // FFN (gate, up, down)
                     // Cached K,V input: [n_embd_head, n_head_kv, n_past] × 2
                     + (size_t)n_past * hp.n_embd_head() * hp.n_head_kv * sizeof(float) * 2
                     // K,V full (with new): [n_embd_head, n_head_kv, n_kv] × 2 (permuted + cont)
                     + (size_t)n_kv * hp.n_embd_head() * hp.n_head_kv * sizeof(float) * 4
                     // flash_attn working memory (per-thread)
                     + (size_t)hp.n_embd_head() * sizeof(float) * 4 * ctx->n_threads
                     + hp.n_embd * sizeof(float) * 2;
    size_t buf_size = per_layer * hp.n_layer;

    // Logits buffer
    buf_size += (size_t)n_new * hp.n_vocab * sizeof(float) * 2;

    // Mask tensor (F16) + positions
    buf_size += (size_t)n_kv * n_new * sizeof(ggml_fp16_t);
    buf_size += n_new * sizeof(int32_t) * 2;

    // Profile mode: extra tensors (sub + sqr per layer, ~2 * n_embd * n_new each)
    if (profile) {
        buf_size += (size_t)hp.n_layer * hp.n_embd * n_new * sizeof(float) * 2;
    }

    // Graph metadata overhead
    buf_size += 256ull * 1024 * 1024;
    buf_size = (size_t)(buf_size * 1.2);

    const bool scheduled = ctx->sched != nullptr;
    if (!scheduled) {
        // CPU execution reuses the compute allocation across decode steps.
        cache->ensure_compute_buf(buf_size);
    }

    const size_t graph_nodes = ar_max_graph_nodes(ctx->model);
    const size_t context_size = scheduled
        ? ggml_tensor_overhead() * graph_nodes + ggml_graph_overhead_custom(graph_nodes, false)
        : cache->compute_buf_size;

    struct ggml_init_params cparams = {
        /*.mem_size   = */ context_size,
        /*.mem_buffer = */ scheduled ? nullptr : cache->compute_buf,
        /*.no_alloc   = */ scheduled,
    };
    struct ggml_context * ctx_compute = ggml_init(cparams);
    if (!ctx_compute) {
        DIFFUSE_LOG("ar_forward: failed to init compute context (%zu MB)",
                    buf_size / (1024 * 1024));
        return false;
    }

    struct ggml_cgraph * gf = ar_build_graph(ctx, ctx_compute, tokens,
                                              n_new, n_past, cache, profile);

    enum ggml_status status = GGML_STATUS_SUCCESS;
    if (scheduled) {
        if (!diffuse_backend_sched_prepare(ctx, gf, "autoregressive",
                                           ctx->ar_placement_logged) ||
            !ar_set_scheduled_inputs(gf, tokens, n_new, n_past, cache) ||
            !diffuse_backend_sched_compute(ctx, gf)) {
            status = GGML_STATUS_FAILED;
        }
    } else {
        // Use the persistent CPU threadpool and work buffer.
        struct ggml_cplan plan = ggml_graph_plan(gf, ctx->n_threads, cache->threadpool);
        if (plan.work_size > 0) {
            cache->ensure_work_buf(plan.work_size);
            plan.work_data = cache->work_buf;
        }
        status = ggml_graph_compute(gf, &plan);
    }
    if (status != GGML_STATUS_SUCCESS) {
        DIFFUSE_LOG("ar_forward: graph compute failed with status %d", (int)status);
        ggml_free(ctx_compute);
        return false;
    }

    // Extract logits
    struct ggml_tensor * logits = ggml_graph_get_tensor(gf, "logits");
    if (!logits) {
        DIFFUSE_LOG("ar_forward: logits tensor not found");
        ggml_free(ctx_compute);
        return false;
    }
    const size_t logits_bytes = (size_t)n_new * hp.n_vocab * sizeof(float);
    if (scheduled) {
        ggml_backend_tensor_get(logits, logits_out, 0, logits_bytes);
    } else {
        memcpy(logits_out, logits->data, logits_bytes);
    }

    // Extract K_new, V_new and append to cache
    {
        char name_buf[32];
        const size_t kv_count = (size_t)n_new * cache->pos_stride();
        std::vector<float> K_new;
        std::vector<float> V_new;
        if (scheduled) {
            K_new.resize(kv_count);
            V_new.resize(kv_count);
        }
        for (int il = 0; il < (int)hp.n_layer; il++) {
            snprintf(name_buf, sizeof(name_buf), "Kn.%02d", il);
            struct ggml_tensor * K_t = ggml_graph_get_tensor(gf, name_buf);
            snprintf(name_buf, sizeof(name_buf), "Vn.%02d", il);
            struct ggml_tensor * V_t = ggml_graph_get_tensor(gf, name_buf);

            if (K_t && V_t) {
                if (scheduled) {
                    ggml_backend_tensor_get(K_t, K_new.data(), 0,
                                            kv_count * sizeof(float));
                    ggml_backend_tensor_get(V_t, V_new.data(), 0,
                                            kv_count * sizeof(float));
                    cache->append(il, K_new.data(), V_new.data(), n_new);
                } else {
                    cache->append(il, (const float *)K_t->data,
                                      (const float *)V_t->data, n_new);
                }
            } else if (cache->skip_layers.empty() ||
                       (size_t)il >= cache->skip_layers.size() ||
                       !cache->skip_layers[il]) {
                DIFFUSE_LOG("WARNING: could not extract K/V for layer %d", il);
            }
            // Skipped layers produce no K/V — expected
        }
    }
    cache->advance(n_new);

    // Extract layer impact scores if profiling
    if (profile) {
        const int n_lay = (int)hp.n_layer;
        cache->layer_impact.resize(n_lay, 0.0f);
        char name_buf[32];
        for (int il = 0; il < n_lay; il++) {
            snprintf(name_buf, sizeof(name_buf), "limp.%02d", il);
            struct ggml_tensor * imp_t = ggml_graph_get_tensor(gf, name_buf);
            if (imp_t == nullptr) {
                cache->layer_impact[il] = 0.0f;
            } else if (scheduled) {
                ggml_backend_tensor_get(imp_t, &cache->layer_impact[il], 0,
                                        sizeof(float));
            } else {
                cache->layer_impact[il] = *(float *)imp_t->data;
            }
        }
    }

    ggml_free(ctx_compute);
    return true;
}

// ── Public API: Prefill ──────────────────────────────────────────
bool ar_forward_prefill(
        diffuse_context * ctx,
        const int32_t * tokens,
        int n_tokens,
        ar_kv_cache * cache,
        float * logits_out) {

    if (!cache || !cache->initialized) {
        DIFFUSE_LOG("ar_forward_prefill: cache not initialized");
        return false;
    }

    cache->reset();
    DIFFUSE_LOG("ar_forward_prefill: %d tokens", n_tokens);
    return ar_forward_impl(ctx, tokens, n_tokens, cache, logits_out);
}

// ── Public API: Decode one token ─────────────────────────────────
bool ar_forward_decode(
        diffuse_context * ctx,
        int32_t token,
        ar_kv_cache * cache,
        float * logits_out) {

    if (!cache || !cache->initialized) {
        DIFFUSE_LOG("ar_forward_decode: cache not initialized");
        return false;
    }

    return ar_forward_impl(ctx, &token, 1, cache, logits_out);
}

// ── Public API: Batch forward (no cache reset) ──────────────────
// Used by speculative decoding to verify K candidate tokens at once.
bool ar_forward_batch(
        diffuse_context * ctx,
        const int32_t * tokens,
        int n_tokens,
        ar_kv_cache * cache,
        float * logits_out) {

    if (!cache || !cache->initialized) {
        DIFFUSE_LOG("ar_forward_batch: cache not initialized");
        return false;
    }

    DIFFUSE_LOG("ar_forward_batch: %d tokens, n_past=%d", n_tokens, cache->n_past);
    return ar_forward_impl(ctx, tokens, n_tokens, cache, logits_out);
}

// ── Public API: Profile layers and configure skip mask ──────────
//
// VSIDS-inspired optimization: profile per-layer importance during prefill,
// then skip the N least important layers during decode to save bandwidth.
//
// For Qwen2.5-32B (64 layers, ~244 MB/layer): skipping 6 layers saves
// ~1.5 GB of weight reads per decode step (~5% bandwidth reduction).
//
// Importance metric: ||layer_output - layer_input||² (sum of squared delta).
// Layers with smallest delta contribute least to the representation.
// First and last 2 layers are always protected (never skipped).
//
bool ar_profile_layers(
        diffuse_context * ctx,
        const int32_t * tokens,
        int n_tokens,
        ar_kv_cache * cache,
        float * logits_out,
        int n_skip) {

    if (!cache || !cache->initialized) {
        DIFFUSE_LOG("ar_profile_layers: cache not initialized");
        return false;
    }

    const int n_layer = (int)ctx->model->hparams.n_layer;

    // Clear any existing skip mask (profile with all layers active)
    cache->skip_layers.clear();
    cache->reset();

    DIFFUSE_LOG("ar_profile_layers: %d tokens, target skip=%d/%d layers",
                n_tokens, n_skip, n_layer);

    // Run prefill with profiling enabled
    if (!ar_forward_impl(ctx, tokens, n_tokens, cache, logits_out, /*profile=*/true)) {
        DIFFUSE_LOG("ar_profile_layers: prefill failed");
        return false;
    }

    // Select layers to skip based on impact scores
    if (n_skip > 0 && !cache->layer_impact.empty()) {
        // Rank layers by impact (ascending = least important first)
        std::vector<std::pair<float, int>> ranked;
        ranked.reserve(n_layer);
        for (int il = 0; il < n_layer; il++) {
            ranked.push_back({cache->layer_impact[il], il});
        }
        std::sort(ranked.begin(), ranked.end());

        // Report top/bottom layer impacts
        DIFFUSE_LOG("  lowest impact layers:");
        for (int i = 0; i < std::min(n_skip + 4, n_layer); i++) {
            DIFFUSE_LOG("    layer %2d: impact = %.6e%s",
                        ranked[i].second, ranked[i].first,
                        (ranked[i].second < 2 || ranked[i].second >= n_layer - 2)
                            ? " [PROTECTED]" : "");
        }

        // Skip the N least impactful, protecting first/last 2 layers
        cache->skip_layers.resize(n_layer, false);
        int skipped = 0;
        for (auto & [imp, il] : ranked) {
            if (skipped >= n_skip) break;
            if (il < 2 || il >= n_layer - 2) continue;
            cache->skip_layers[il] = true;
            skipped++;
        }

        DIFFUSE_LOG("  layer-skip: %d/%d layers skipped during decode", skipped, n_layer);
    }

    return true;
}
