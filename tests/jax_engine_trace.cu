// Build with the JAX engine and its generated constants available:
// nvcc -O3 -arch=sm_120 --expt-relaxed-constexpr -fmad=false -DCRAFTAX_JAX \
//   tests/jax_engine_trace.cu -lcublas -o jax_engine_trace
// Keep gradient_table.bin beside the executable. This exercises the real
// cu_vec_init/cu_step_launch path, including its sampled actions and auto-reset.
#define CRAFTAX_CU_LIB
#ifndef CRAFTAX_JAX
#error "Build this reference test with -DCRAFTAX_JAX"
#endif
#include "../craftax_full.cu"

struct TraceScalars {
    int32_t ints[11];
    float floats[8];
    uint32_t key[2];
};

__global__ void trace_scalars(Craftax* envs, TraceScalars* out) {
    Craftax* env = envs;
    CraftaxState* state = env->state;
    out->ints[0] = (int32_t)env->actions[0];
    out->ints[1] = (int32_t)env->terminals[0];
    out->ints[2] = CF2(player_position, 0, state);
    out->ints[3] = CF2(player_position, 1, state);
    out->ints[4] = CF(player_level, state);
    out->ints[5] = CF(player_direction, state);
    out->ints[6] = CF(timestep, state);
    out->ints[7] = CF(player_food, state);
    out->ints[8] = CF(player_drink, state);
    out->ints[9] = CF(player_energy, state);
    out->ints[10] = CF(player_mana, state);
    out->floats[0] = env->rewards[0];
    out->floats[1] = CF(player_health, state);
    out->floats[2] = CF(player_recover, state);
    out->floats[3] = CF(player_hunger, state);
    out->floats[4] = CF(player_thirst, state);
    out->floats[5] = CF(player_fatigue, state);
    out->floats[6] = CF(player_recover_mana, state);
    out->floats[7] = CF(light_level, state);
    out->key[0] = CF2(state_rng, 0, state);
    out->key[1] = CF2(state_rng, 1, state);
}

static void trace_write(FILE* file, const void* data, size_t size) {
    if (fwrite(data, 1, size, file) != size) {
        perror("trace write");
        exit(1);
    }
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s OUTPUT SEED STEPS\n", argv[0]);
        return 2;
    }
    uint64_t seed = strtoull(argv[2], NULL, 10);
    int steps = atoi(argv[3]);
    if (seed > UINT32_MAX || steps < 0 || steps > 10000) return 2;
    // Eager floors allow direct full-map comparison without engine hooks.
    setenv("CRAFTAX_CU_LAZY", "0", 1);
    setenv("CRAFTAX_CU_MEGA", "0", 1);
    setenv("CRAFTAX_CU_CURR_P", "0", 1);
    setenv("CRAFTAX_CU_DESCEND_BONUS", "1", 1);
    FILE* file = fopen(argv[1], "wb");
    if (!file) { perror("trace open"); return 1; }
    uint32_t header[3] = {0x4a415831u, (uint32_t)seed, (uint32_t)steps};
    trace_write(file, header, sizeof(header));
    CuVec vec;
    cu_vec_init(&vec, 1, seed);
    TraceScalars* device_scalars;
    CU_CHECK(cudaMalloc(&device_scalars, sizeof(TraceScalars)));
    CraftaxState* host_state = (CraftaxState*)malloc(sizeof(CraftaxState));
    if (!host_state) return 1;
    for (int step = 0; step <= steps; ++step) {
        if (step) cu_step_launch(&vec);
        trace_scalars<<<1, 1>>>(vec.d_envs, device_scalars);
        CU_CHECK(cudaGetLastError());
        TraceScalars scalars;
        CU_CHECK(cudaMemcpy(&scalars, device_scalars, sizeof(scalars), cudaMemcpyDeviceToHost));
        CU_CHECK(cudaMemcpy(host_state, vec.d_states, sizeof(*host_state), cudaMemcpyDeviceToHost));
        if (!step) scalars.ints[0] = -1;
        // Write components separately, so the format has no struct padding.
        trace_write(file, scalars.ints, sizeof(scalars.ints));
        trace_write(file, scalars.floats, sizeof(scalars.floats));
        trace_write(file, scalars.key, sizeof(scalars.key));
        trace_write(file, host_state->map, sizeof(host_state->map));
        trace_write(file, host_state->item_map, sizeof(host_state->item_map));
        trace_write(file, host_state->light_map, sizeof(host_state->light_map));
    }
    if (fclose(file)) { perror("trace close"); return 1; }
    free(host_state);
    cudaFree(device_scalars);
    cu_vec_free(&vec);
    return 0;
}
