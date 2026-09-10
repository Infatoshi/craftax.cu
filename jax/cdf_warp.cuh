#pragma once
// A warp evaluates the *same* blocked float32 scan as CPU XLA. Lane g<9
// owns one 256-cell group. Each 16-cell block and each 16-block group retains
// the reference's left-to-right additions. Only independent groups run in
// parallel; a normal parallel float reduction would change the answer.
// All 32 lanes must call. group_masks is meaningful only for lanes 0..8.
static __device__ inline int official_cdf_group_warp(
    const unsigned group_masks[16],CraftaxThreefryKey key,unsigned lane) {
    constexpr unsigned FULL=0xffffffffu;
    int count=0;
    if(lane<9)for(int j=0;j<16;++j)count+=__popc(group_masks[j]);
    for(int off=16;off;off>>=1)count+=__shfl_xor_sync(FULL,count,off);
    if(!count)return 0; // stock normalized all-zero choice returns index zero
    float q=__fdiv_rn(1.f,(float)count),local[17],prefix[16];
    local[0]=0.f;
    for(int j=1;j<=16;++j)local[j]=local[j-1]+q;
    float total=0.f;
    if(lane<9)for(int j=0;j<16;++j) {
        total+=local[__popc(group_masks[j])];prefix[j]=total;
    }
    float carry=0.f;
    for(int g=0;g<9;++g) {
        float t=__shfl_sync(FULL,total,g);
        if((unsigned)g<lane)carry+=t;
    }
    float last=lane==8?local[__popc(group_masks[15])]+(prefix[14]+carry):0.f;
    float draw=__shfl_sync(FULL,last,8)*(1.f-craftax_threefry_uniform_f32(key));
    // Follow the reference's global binary search too. Rounding can make
    // zero-probability plateaus non-monotone by one ULP across group edges;
    // independent local searches + min are not a safe replacement.
    int lo=0,hi=2304;
    while(lo<hi) {
        int mid=(lo+hi)/2,owner=mid/256;
        float value=0.f;
        if(lane==(unsigned)owner) {
            int b=(mid%256)/16,bit=mid%16;
            float preceding=b?prefix[b-1]+carry:carry;
            value=local[__popc(group_masks[b]&((1u<<(bit+1))-1u))]+preceding;
        }
        value=__shfl_sync(FULL,value,owner);
        if(value<draw)lo=mid+1;else hi=mid;
    }
    return lo;
}
