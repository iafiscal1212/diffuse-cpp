#pragma once

#include "diffuse-common.h"
#include "diffuse.h"

struct diffuse_logit_stats {
    int   top_token;
    float top_probability;
    float probability_margin;
    float entropy;
};

// Compute normalized confidence statistics without materializing a full
// probability vector. Exposed internally so the sampler policy can be tested.
diffuse_logit_stats diffuse_compute_logit_stats(
    const float * logits,
    int n_vocab);

// Run the full iterative unmasking diffusion loop.
std::vector<int32_t> diffuse_sample(
    diffuse_context * ctx,
    const std::vector<int32_t> & prompt_tokens,
    int n_generate,
    const diffuse_sampler_params & params,
    diffuse_step_callback callback);
