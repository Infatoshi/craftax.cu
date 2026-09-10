// JAX 0.6.2 threefry2x32, partitionable=True.
// These primitives alone do NOT establish whole-engine Craftax parity.
typedef struct CraftaxThreefryKey { uint32_t word[2]; } CraftaxThreefryKey;
static __device__ inline uint64_t craftax_key_to_u64(CraftaxThreefryKey k) {
    return ((uint64_t)k.word[1] << 32) | k.word[0];
}
static __device__ inline CraftaxThreefryKey craftax_u64_to_key(uint64_t x) {
    return {{(uint32_t)x, (uint32_t)(x >> 32)}};
}
static __device__ inline uint32_t craftax_rotl32(uint32_t x, uint32_t r) {
    return (x << r) | (x >> (32-r));
}
static __device__ inline CraftaxThreefryKey craftax_prng_key(uint32_t seed) {
    return {{0, seed}};
}
static __device__ inline void craftax_threefry2x32(
    CraftaxThreefryKey k, uint32_t c0, uint32_t c1, uint32_t out[2]) {
    uint32_t x = c0 + k.word[0], y = c1 + k.word[1];
    uint32_t k2 = k.word[0] ^ k.word[1] ^ 0x1BD11BDAu;
#define TF_ROUND(r) x += y; y = craftax_rotl32(y, r) ^ x
#define TF_A TF_ROUND(13); TF_ROUND(15); TF_ROUND(26); TF_ROUND(6)
#define TF_B TF_ROUND(17); TF_ROUND(29); TF_ROUND(16); TF_ROUND(24)
    TF_A; x += k.word[1]; y += k2 + 1u;
    TF_B; x += k2; y += k.word[0] + 2u;
    TF_A; x += k.word[0]; y += k.word[1] + 3u;
    TF_B; x += k.word[1]; y += k2 + 4u;
    TF_A; x += k2; y += k.word[0] + 5u;
#undef TF_A
#undef TF_B
#undef TF_ROUND
    out[0] = x; out[1] = y;
}
static __device__ inline CraftaxThreefryKey craftax_threefry_counter_key(
    CraftaxThreefryKey k, uint32_t c0, uint32_t c1) {
    CraftaxThreefryKey result;
    craftax_threefry2x32(k, c0, c1, result.word);
    return result;
}
// Adapter for the port's non-JAX integer sampler, retained only for the
// whole-engine cost ablation. That sampler still requires separate correction.
static __device__ inline uint64_t craftax_fast_hash64(CraftaxThreefryKey k, uint64_t i) {
    return craftax_key_to_u64(craftax_threefry_counter_key(k, (uint32_t)(i>>32), (uint32_t)i));
}
static __device__ inline void craftax_threefry_split(
    CraftaxThreefryKey k, CraftaxThreefryKey* left, CraftaxThreefryKey* right) {
    *left = craftax_threefry_counter_key(k, 0, 0);
    *right = craftax_threefry_counter_key(k, 0, 1);
}
static __device__ inline void craftax_threefry_split_n(
    CraftaxThreefryKey k, CraftaxThreefryKey* out, size_t n) {
    for (size_t i=0; i<n; ++i)
        out[i] = craftax_threefry_counter_key(k, (uint32_t)((uint64_t)i>>32), (uint32_t)i);
}
static __device__ inline CraftaxThreefryKey craftax_threefry_fold_in(
    CraftaxThreefryKey k, uint32_t data) {
    return craftax_threefry_counter_key(k, 0, data);
}
static __device__ inline uint32_t craftax_threefry_uniform_u32_at(
    CraftaxThreefryKey k, uint64_t i) {
    auto r = craftax_threefry_counter_key(k, (uint32_t)(i>>32), (uint32_t)i);
    return r.word[0] ^ r.word[1];
}
static __device__ inline uint32_t craftax_threefry_uniform_u32(CraftaxThreefryKey k) {
    return craftax_threefry_uniform_u32_at(k, 0);
}
static __device__ inline float craftax_threefry_uniform_f32_at(
    CraftaxThreefryKey k, uint64_t i) {
    uint32_t bits = (craftax_threefry_uniform_u32_at(k, i)>>9) | 0x3F800000u;
    float value; memcpy(&value, &bits, sizeof(value));
    return value-1.f;
}
static __device__ inline float craftax_threefry_uniform_f32(CraftaxThreefryKey k) {
    return craftax_threefry_uniform_f32_at(k, 0);
}
