// Host adapters exercise the production headers, without CUDA or a GPU.
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <vector>
using std::isnan;
#define __device__
static inline int __popc(unsigned value) { return __builtin_popcount(value); }
static inline float __int_as_float(int value) {
    float result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}
static inline void __trap() { std::abort(); }
#include "../jax/threefry.cuh"
#include "../jax/sampling.cuh"

extern "C" {
void rng_key(uint32_t seed, uint32_t* out) {
    auto key = craftax_prng_key(seed);
    std::memcpy(out, key.word, sizeof(key.word));
}
void rng_split(const uint32_t* words, uint32_t* out, size_t n) {
    CraftaxThreefryKey key = {{words[0], words[1]}};
    std::vector<CraftaxThreefryKey> children(n);
    if (n == 2)
        craftax_threefry_split(key, &children[0], &children[1]);
    else
        craftax_threefry_split_n(key, children.data(), n);
    for (size_t i = 0; i < n; ++i)
        std::memcpy(out + 2*i, children[i].word, sizeof(children[i].word));
}
void rng_fold(const uint32_t* words, uint32_t data, uint32_t* out) {
    auto key = craftax_threefry_fold_in({{words[0], words[1]}}, data);
    std::memcpy(out, key.word, sizeof(key.word));
}
void rng_uniform(const uint32_t* words, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i)
        out[i] = craftax_threefry_uniform_f32_at({{words[0], words[1]}}, i);
}
void rng_randint(const uint32_t* words, int32_t lo, int32_t hi, int32_t* out, size_t n) {
    for (size_t i = 0; i < n; ++i)
        out[i] = official_randint_i32_at({{words[0], words[1]}}, i, lo, hi);
}
int rng_choice(const uint32_t* words, const float* weights, int n) {
    return official_choice_small({{words[0], words[1]}}, weights, n);
}
int rng_mask(const uint32_t* words, const bool* valid, int n, bool normalized) {
    return official_choice_mask({{words[0], words[1]}}, valid, n, normalized);
}
}
