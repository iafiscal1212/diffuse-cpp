#include "diffuse-cache.h"

#include <cstdio>
#include <vector>

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); \
        return 1; \
    } \
} while (0)

int main() {
    constexpr int n_tokens = 6;
    const int32_t tokens[n_tokens] = {1, 1, 1, 1, 1, 1};

    diffuse_step_cache cache;
    cache.init(n_tokens, 2, 1, 1, 1);
    cache.update_seq(tokens, n_tokens);

    const std::vector<bool> is_masked = {
        false, false, false, true, false, true,
    };
    std::vector<int> cached_positions;
    std::vector<int> active_positions;
    std::vector<int> active_to_orig;

    cache.compute_active_set(
            tokens, is_masked, n_tokens, 1, 0, false,
            cached_positions, active_positions, active_to_orig);
    ASSERT(active_positions == std::vector<int>({3, 5}),
           "unshifted models should keep masked positions active");

    cache.compute_active_set(
            tokens, is_masked, n_tokens, 1, 0, true,
            cached_positions, active_positions, active_to_orig);
    ASSERT(active_positions == std::vector<int>({2, 3, 4, 5}),
           "Dream should also keep each masked position's logit source active");
    ASSERT(cached_positions == std::vector<int>({0, 1}),
           "Dream should still cache unrelated stable positions");
    ASSERT(active_to_orig == active_positions,
           "active indices should map back to their original positions");

    fprintf(stderr, "PASS: shifted-logit cache active set\n");
    return 0;
}
