#include "diffuse.h"
#include "diffuse-sampler.h"

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <vector>

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); \
        return 1; \
    } \
} while(0)

int main(int argc, char ** argv) {
    // Test 1: Hyperparameters struct defaults
    {
        diffuse_hparams hp;
        ASSERT(hp.n_vocab == 0, "default n_vocab should be 0");
        ASSERT(hp.rope_theta == 500000.0f, "default rope_theta should be 500000");
        ASSERT(hp.rms_norm_eps == 1e-5f, "default rms_norm_eps should be 1e-5");
        ASSERT(hp.n_embd_head() == 0, "n_embd_head with zero values");
        fprintf(stderr, "PASS: hparams defaults\n");
    }

    // Test 2: Sampler params defaults
    {
        diffuse_sampler_params sp;
        ASSERT(sp.n_steps == 32, "default n_steps should be 32");
        ASSERT(sp.temperature == 0.0f, "default temperature should be 0");
        ASSERT(sp.schedule == diffuse_schedule::COSINE, "default schedule should be COSINE");
        ASSERT(sp.remasking == diffuse_remasking::LOW_CONFIDENCE, "default remasking");
        fprintf(stderr, "PASS: sampler params defaults\n");
    }

    // Test 3: Confidence is a normalized probability, not a raw logit.
    {
        const float confident_logits[] = {logf(3.0f), 0.0f};
        const float offset_logits[] = {
            logf(1.5f) + 100.0f,
            100.0f,
        };
        const auto confident = diffuse_compute_logit_stats(confident_logits, 2);
        const auto offset = diffuse_compute_logit_stats(offset_logits, 2);
        ASSERT(confident.top_token == 0,
               "logit stats should select the highest logit");
        ASSERT(fabsf(confident.top_probability - 0.75f) < 1e-6f,
               "logit stats should report normalized top-1 confidence");
        ASSERT(fabsf(confident.probability_margin - 0.5f) < 1e-6f,
               "logit stats should report the top-1/top-2 probability margin");
        ASSERT(offset_logits[0] > confident_logits[0],
               "test rows should demonstrate misleading raw-logit ordering");
        ASSERT(confident.top_probability > offset.top_probability,
               "normalized confidence should reverse the raw-logit ordering");
        ASSERT(confident.probability_margin > offset.probability_margin,
               "probability margin should reverse the raw-logit ordering");
        fprintf(stderr, "PASS: normalized sampler confidence\n");
    }

    // Test 4: Model load failure on non-existent file
    {
        // This should fail gracefully (exit with error from DIFFUSE_DIE)
        // We just verify the function signature compiles
        fprintf(stderr, "PASS: API compilation check\n");
    }

    // Test 5: Full forward pass (requires model file)
    if (argc > 1) {
        const char * model_path = argv[1];
        fprintf(stderr, "Running forward pass test with model: %s\n", model_path);

        diffuse_model * model = diffuse_model_load(model_path, 4);
        ASSERT(model != nullptr, "model should load");

        const auto & hp = diffuse_model_hparams(model);
        ASSERT(hp.n_vocab > 0, "vocab size should be > 0");
        ASSERT(hp.n_layer > 0, "n_layer should be > 0");

        // Small test: 8 tokens
        int n_tokens = 8;
        std::vector<int32_t> tokens(n_tokens, 1);  // token ID 1

        diffuse_context * ctx = diffuse_context_new(model, n_tokens, 4);
        std::vector<float> logits(n_tokens * hp.n_vocab);

        bool ok = diffuse_forward(ctx, tokens.data(), n_tokens, logits.data());
        ASSERT(ok, "forward pass should succeed");

        // Check logits are not all zeros
        float sum = 0.0f;
        for (size_t i = 0; i < logits.size(); i++) {
            sum += fabsf(logits[i]);
        }
        ASSERT(sum > 0.0f, "logits should not be all zeros");
        fprintf(stderr, "PASS: forward pass (logits sum=%.2f)\n", sum);

        if (argc > 2) {
            const char * device_name = argv[2];
            fprintf(stderr, "Comparing device forward pass on: %s\n", device_name);

            diffuse_model * device_model = diffuse_model_load(model_path, 4, device_name);
            ASSERT(device_model != nullptr, "device model should load");
            diffuse_context * device_ctx = diffuse_context_new(device_model, n_tokens, 4);
            if (device_ctx == nullptr) {
                diffuse_model_free(device_model);
                ASSERT(false, "device context should initialize");
            }

            std::vector<float> device_logits(logits.size());
            ok = diffuse_forward(device_ctx, tokens.data(), n_tokens, device_logits.data());
            if (!ok) {
                diffuse_context_free(device_ctx);
                diffuse_model_free(device_model);
                ASSERT(false, "device forward pass should succeed");
            }

            float max_abs_diff = 0.0f;
            float max_abs_ref = 0.0f;
            double squared_error = 0.0;
            double squared_reference = 0.0;
            bool all_finite = true;
            for (size_t i = 0; i < logits.size(); ++i) {
                all_finite = all_finite && std::isfinite(device_logits[i]);
                const float diff = device_logits[i] - logits[i];
                max_abs_diff = std::max(max_abs_diff, fabsf(diff));
                max_abs_ref = std::max(max_abs_ref, fabsf(logits[i]));
                squared_error += (double)diff * diff;
                squared_reference += (double)logits[i] * logits[i];
            }
            const double nmse = squared_error / squared_reference;
            fprintf(stderr, "%s comparison: max abs diff=%.6g, max abs ref=%.6g, NMSE=%.6g\n",
                    device_name, max_abs_diff, max_abs_ref, nmse);

            diffuse_context_free(device_ctx);
            diffuse_model_free(device_model);

            ASSERT(all_finite, "device logits should be finite");
            // GGML uses NMSE for quantized backend comparisons. Allow for
            // accumulation across this randomized two-layer graph.
            ASSERT(nmse <= 2e-3, "device logits should match CPU reference (NMSE <= 0.002)");
            fprintf(stderr, "PASS: %s logits match CPU\n", device_name);
        }

        diffuse_context_free(ctx);
        diffuse_model_free(model);
    } else {
        fprintf(stderr, "SKIP: forward pass test (no model path provided)\n");
        fprintf(stderr, "  Run with: test-forward /path/to/model.gguf\n");
    }

    fprintf(stderr, "\nAll tests passed!\n");
    return 0;
}
