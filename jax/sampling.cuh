// Distribution semantics used by Craftax 1.6.1 under JAX 0.6.2 CPU,
// threefry2x32, partitionable=True, x64=False. Requires the Threefry header.
// Float CDF evaluation is pinned to the CPU XLA 16-element window lowering.
// This header does not claim whole-game/numerical parity.
#pragma once

static __device__ inline uint32_t official_randint_offset(
    CraftaxThreefryKey key, uint64_t index, uint32_t span) {
    if (span == 1u) return 0u;
    // JAX's multiplier is zero for power-of-two spans. Its high draw is dead.
    CraftaxThreefryKey lower = craftax_threefry_counter_key(key, 0, 1);
    uint32_t lo = craftax_threefry_uniform_u32_at(lower, index);
    if ((span & (span-1u)) == 0u) return lo & (span-1u);
    CraftaxThreefryKey higher = craftax_threefry_counter_key(key, 0, 0);
    uint32_t hi = craftax_threefry_uniform_u32_at(higher, index);
    uint32_t mult = 65536u % span;
    mult = (mult * mult) % span;
    return ((hi % span) * mult + lo % span) % span;
}
static __device__ inline uint32_t official_randint_u32_at(
    CraftaxThreefryKey key, uint64_t index, uint32_t lo, uint32_t hi) {
    uint32_t span = hi > lo ? hi-lo : 1u;
    return lo + official_randint_offset(key,index,span);
}
static __device__ inline int32_t official_randint_i32_at(
    CraftaxThreefryKey key, uint64_t index, int32_t lo, int32_t hi) {
    uint32_t span = hi > lo ? (uint32_t)hi-(uint32_t)lo : 1u;
    return (int32_t)((uint32_t)lo + official_randint_offset(key,index,span));
}

static __device__ inline int official_choice_small(
    CraftaxThreefryKey key, const float* weights, int n) {
    float cdf[16], total=0.f;
    for(int i=0;i<n;++i) { total += weights[i]; cdf[i]=total; }
    float draw=total*(1.f-craftax_threefry_uniform_f32(key));
    int low=0,high=n;
    while(low<high) {
        int mid=(low+high)/2;
        // jnp.searchsorted sorts NaNs after real numbers; NaN vs NaN is equal.
        bool less=isnan(draw) ? !isnan(cdf[mid]) : cdf[mid]<draw;
        if(less) low=mid+1;else high=mid;
    }
    return low;
}

// A 48x48 indicator distribution. Preserve normalized float32 probabilities
// and XLA CPU's prefix-sum operation order, including zero-probability cells.
struct OfficialMaskCdf {
    uint16_t mask[144];
    float block_prefix[144];
    float local[17];
    __device__ void prepare(bool normalized) {
        int total=0;
        for(int b=0;b<144;++b) total+=__popc(mask[b]);
        float q=normalized ? (total ? 1.f/(float)total : __int_as_float(0x7fc00000)) : 1.f;
        local[0]=0.f;
        for(int i=1;i<=16;++i) local[i]=local[i-1]+q;
        // A local prefix over each group of sixteen 16-cell blocks.
        float group_total[9];
        for(int g=0;g<9;++g) {
            float s=0.f;
            for(int j=0;j<16;++j) {
                int b=16*g+j;s+=local[__popc(mask[b])];block_prefix[b]=s;
            }
            group_total[g]=s;
        }
        float carry=0.f;
        for(int g=0;g<9;++g) {
            for(int j=0;j<16;++j) block_prefix[16*g+j]+=carry;
            carry+=group_total[g];
        }
    }
    __device__ float at(int i) const {
        int b=i/16, bit=i%16;
        unsigned prefix=(1u<<(bit+1))-1u;
        float value=local[__popc((unsigned)mask[b]&prefix)];
        return value+(b ? block_prefix[b-1] : 0.f);
    }
    __device__ int choose(CraftaxThreefryKey key) const {
        float draw=at(2303)*(1.f-craftax_threefry_uniform_f32(key));
        int low=0,high=2304;
        while(low<high) {
            int mid=(low+high)/2;float c=at(mid);
            bool less=isnan(draw) ? !isnan(c) : c<draw;
            if(less) low=mid+1;else high=mid;
        }
        return low;
    }
};

static __device__ inline int official_choice_mask(
    CraftaxThreefryKey key, const bool* valid, int n, bool normalized) {
    if(n<=16) {
        float p[16];int total=0;for(int i=0;i<n;++i) total+=valid[i];
        for(int i=0;i<n;++i) p[i]=normalized ? (float)valid[i]/(float)total : (float)valid[i];
        return official_choice_small(key,p,n);
    }
    if(n!=2304) { __trap();return 0; }
    OfficialMaskCdf c;
    for(int b=0;b<144;++b) {
        unsigned mask=0;
        for(int j=0;j<16;++j) mask|=(unsigned)valid[16*b+j]<<j;
        c.mask[b]=mask;
    }
    c.prepare(normalized);return c.choose(key);
}
