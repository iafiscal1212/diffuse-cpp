#include "ar-graph.h"
#include "diffuse.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); \
        return 1; \
    } \
} while (0)

static double nmse(const float * reference, const float * actual, size_t count) {
    double squared_error = 0.0;
    double squared_reference = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double diff = (double)actual[i] - reference[i];
        squared_error += diff * diff;
        squared_reference += (double)reference[i] * reference[i];
    }
    return squared_error / std::max(squared_reference, 1e-30);
}

static double cache_nmse(const ar_kv_cache & reference,
                         const ar_kv_cache & actual) {
    const size_t count = (size_t)reference.n_past * reference.pos_stride();
    double squared_error = 0.0;
    double squared_reference = 0.0;
    for (int il = 0; il < reference.n_layer; ++il) {
        for (size_t i = 0; i < count; ++i) {
            const double k_diff = (double)actual.K[il][i] - reference.K[il][i];
            const double v_diff = (double)actual.V[il][i] - reference.V[il][i];
            squared_error += k_diff * k_diff + v_diff * v_diff;
            squared_reference += (double)reference.K[il][i] * reference.K[il][i]
                               + (double)reference.V[il][i] * reference.V[il][i];
        }
    }
    return squared_error / std::max(squared_reference, 1e-30);
}

static bool all_finite(const std::vector<float> & values) {
    return std::all_of(values.begin(), values.end(), [](float value) {
        return std::isfinite(value);
    });
}

static int compare_state(const char * label,
                         const std::vector<float> & cpu_logits,
                         const std::vector<float> & device_logits,
                         const ar_kv_cache & cpu_cache,
                         const ar_kv_cache & device_cache,
                         double max_nmse) {
    if (!all_finite(device_logits)) {
        fprintf(stderr, "FAIL: %s produced non-finite logits\n", label);
        return 1;
    }
    if (cpu_cache.n_past != device_cache.n_past) {
        fprintf(stderr, "FAIL: %s cache positions differ: CPU=%d device=%d\n",
                label, cpu_cache.n_past, device_cache.n_past);
        return 1;
    }

    const double logits_error = nmse(cpu_logits.data(), device_logits.data(),
                                     cpu_logits.size());
    const double cache_error = cache_nmse(cpu_cache, device_cache);
    fprintf(stderr, "%s: logits NMSE=%.6g, K/V NMSE=%.6g\n",
            label, logits_error, cache_error);
    if (logits_error > max_nmse || cache_error > max_nmse) {
        fprintf(stderr, "FAIL: %s should match CPU (NMSE <= %.6g)\n",
                label, max_nmse);
        return 1;
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "SKIP: autoregressive comparison requires MODEL DEVICE\n");
        return 0;
    }

    const char * model_path = argv[1];
    const char * device_name = argv[2];
    constexpr int n_ctx = 16;
    constexpr int n_threads = 4;
    const double max_nmse = argc > 3 ? std::atof(argv[3]) : 2e-3;

    using model_ptr = std::unique_ptr<diffuse_model, decltype(&diffuse_model_free)>;
    using context_ptr = std::unique_ptr<diffuse_context, decltype(&diffuse_context_free)>;
    model_ptr cpu_model(diffuse_model_load(model_path, n_threads), diffuse_model_free);
    model_ptr device_model(
        diffuse_model_load(model_path, n_threads, device_name), diffuse_model_free);
    ASSERT(cpu_model != nullptr, "CPU model should load");
    ASSERT(device_model != nullptr, "device model should load");

    const auto & hp = diffuse_model_hparams(cpu_model.get());
    context_ptr cpu_ctx(
        diffuse_context_new(cpu_model.get(), n_ctx, n_threads), diffuse_context_free);
    context_ptr device_ctx(
        diffuse_context_new(device_model.get(), n_ctx, n_threads), diffuse_context_free);
    ASSERT(cpu_ctx != nullptr, "CPU context should initialize");
    ASSERT(device_ctx != nullptr, "device context should initialize");

    ar_kv_cache cpu_cache;
    ar_kv_cache device_cache;
    cpu_cache.init(n_ctx, (int)hp.n_layer, (int)hp.n_embd_head(), (int)hp.n_head_kv);
    device_cache.init(n_ctx, (int)hp.n_layer, (int)hp.n_embd_head(), (int)hp.n_head_kv);

    const std::vector<int32_t> prompt = {1, 2, 3, 4};
    std::vector<float> cpu_logits((size_t)prompt.size() * hp.n_vocab);
    std::vector<float> device_logits(cpu_logits.size());
    ASSERT(ar_forward_prefill(cpu_ctx.get(), prompt.data(), (int)prompt.size(),
                              &cpu_cache, cpu_logits.data()),
           "CPU autoregressive prefill should succeed");
    ASSERT(ar_forward_prefill(device_ctx.get(), prompt.data(), (int)prompt.size(),
                              &device_cache, device_logits.data()),
           "device autoregressive prefill should succeed");
    ASSERT(compare_state("autoregressive prefill", cpu_logits, device_logits,
                         cpu_cache, device_cache, max_nmse) == 0,
           "autoregressive prefill should match CPU");

    cpu_logits.resize(hp.n_vocab);
    device_logits.resize(hp.n_vocab);
    ASSERT(ar_forward_decode(cpu_ctx.get(), 5, &cpu_cache, cpu_logits.data()),
           "CPU autoregressive decode should succeed");
    ASSERT(ar_forward_decode(device_ctx.get(), 5, &device_cache, device_logits.data()),
           "device autoregressive decode should succeed");
    ASSERT(compare_state("autoregressive decode", cpu_logits, device_logits,
                         cpu_cache, device_cache, max_nmse) == 0,
           "autoregressive decode should match CPU");

    const std::vector<int32_t> batch = {6, 7};
    cpu_logits.resize((size_t)batch.size() * hp.n_vocab);
    device_logits.resize(cpu_logits.size());
    ASSERT(ar_forward_batch(cpu_ctx.get(), batch.data(), (int)batch.size(),
                            &cpu_cache, cpu_logits.data()),
           "CPU autoregressive batch should succeed");
    ASSERT(ar_forward_batch(device_ctx.get(), batch.data(), (int)batch.size(),
                            &device_cache, device_logits.data()),
           "device autoregressive batch should succeed");
    ASSERT(compare_state("autoregressive batch", cpu_logits, device_logits,
                         cpu_cache, device_cache, max_nmse) == 0,
           "autoregressive batch should match CPU");

    cpu_cache.reset();
    device_cache.reset();
    cpu_cache.sliding_window = 2;
    device_cache.sliding_window = 2;
    cpu_logits.resize((size_t)prompt.size() * hp.n_vocab);
    device_logits.resize(cpu_logits.size());
    ASSERT(ar_forward_prefill(cpu_ctx.get(), prompt.data(), (int)prompt.size(),
                              &cpu_cache, cpu_logits.data()),
           "CPU sliding-window prefill should succeed");
    ASSERT(ar_forward_prefill(device_ctx.get(), prompt.data(), (int)prompt.size(),
                              &device_cache, device_logits.data()),
           "device sliding-window prefill should succeed");
    ASSERT(compare_state("autoregressive sliding-window prefill",
                         cpu_logits, device_logits, cpu_cache, device_cache,
                         max_nmse) == 0,
           "sliding-window prefill should match CPU");

    cpu_cache.skip_layers.assign(hp.n_layer, false);
    device_cache.skip_layers.assign(hp.n_layer, false);
    cpu_cache.skip_layers[0] = true;
    device_cache.skip_layers[0] = true;
    cpu_logits.resize(hp.n_vocab);
    device_logits.resize(hp.n_vocab);
    ASSERT(ar_forward_decode(cpu_ctx.get(), 8, &cpu_cache, cpu_logits.data()),
           "CPU layer-skip decode should succeed");
    ASSERT(ar_forward_decode(device_ctx.get(), 8, &device_cache, device_logits.data()),
           "device layer-skip decode should succeed");
    ASSERT(compare_state("autoregressive layer-skip decode",
                         cpu_logits, device_logits, cpu_cache, device_cache,
                         max_nmse) == 0,
           "layer-skip decode should match CPU");

    cpu_cache.skip_layers.clear();
    device_cache.skip_layers.clear();
    cpu_cache.sliding_window = 0;
    device_cache.sliding_window = 0;
    cpu_logits.resize((size_t)prompt.size() * hp.n_vocab);
    device_logits.resize(cpu_logits.size());
    ASSERT(ar_profile_layers(cpu_ctx.get(), prompt.data(), (int)prompt.size(),
                             &cpu_cache, cpu_logits.data(), 0),
           "CPU layer profiling should succeed");
    ASSERT(ar_profile_layers(device_ctx.get(), prompt.data(), (int)prompt.size(),
                             &device_cache, device_logits.data(), 0),
           "device layer profiling should succeed");
    ASSERT(compare_state("autoregressive layer profiling",
                         cpu_logits, device_logits, cpu_cache, device_cache,
                         max_nmse) == 0,
           "layer profiling should match CPU");
    ASSERT(device_cache.layer_impact.size() == hp.n_layer,
           "device layer profiling should return every layer impact");
    ASSERT(all_finite(device_cache.layer_impact),
           "device layer impacts should be finite");

    ar_sampler_params sampler_params;
    sampler_params.temperature = 0.0f;
    sampler_params.repeat_penalty = 1.0f;
    int cpu_callbacks = 0;
    int device_callbacks = 0;
    const auto cpu_generated = ar_generate(
        cpu_ctx.get(), prompt, 3, sampler_params,
        [&cpu_callbacks](int32_t, int) { ++cpu_callbacks; return true; });
    const auto device_generated = ar_generate(
        device_ctx.get(), prompt, 3, sampler_params,
        [&device_callbacks](int32_t, int) { ++device_callbacks; return true; });
    ASSERT(device_generated == cpu_generated,
           "greedy device autoregressive generation should match CPU");
    ASSERT(device_generated.size() == 3,
           "autoregressive generation should return every requested token");
    ASSERT(cpu_callbacks == 3 && device_callbacks == 3,
           "autoregressive generation should invoke each callback");

    context_ptr draft_ctx(
        diffuse_context_new(device_model.get(), n_ctx, n_threads), diffuse_context_free);
    ASSERT(draft_ctx != nullptr, "device draft context should initialize");
    ar_spec_params spec_params;
    spec_params.K = 2;
    ar_spec_stats spec_stats;
    const auto speculative = ar_speculative_generate(
        device_ctx.get(), draft_ctx.get(), prompt, 4, spec_params, nullptr, &spec_stats);
    ASSERT(speculative.size() == 4,
           "device speculative decoding should return every requested token");
    ASSERT(spec_stats.total_generated == (int)speculative.size(),
           "speculative statistics should count generated tokens");
    ASSERT(spec_stats.total_target_batches > 0,
           "speculative decoding should run a device target batch");

    cpu_cache.clear();
    device_cache.clear();
    fprintf(stderr, "PASS: %s autoregressive paths match CPU\n", device_name);
    return 0;
}
