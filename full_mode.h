#pragma once

// Host-only selection and artifact identity for the full CUDA CLI.
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <unistd.h>

#ifdef CRAFTAX_JAX
static constexpr bool CF_JAX_MODE = true;
static constexpr const char* CF_ENGINE_ID =
    "jax;craftax=1.6.1;jax=0.6.2;reference=cpu;"
    "constants=c98bc78e219728e63b38192928fd22a2304d3b73eb62dccf0b755c7797098654;"
    "gradients=2cebb5f8d944eaa5edf3f1669c629d979df735b4efa67d41e0cf63d52226dd06";
#else
static constexpr bool CF_JAX_MODE = false;
static constexpr const char* CF_ENGINE_ID = "default;reference=craftax.cu@13202363";
#endif

// Resolve beside the executable, not relative to the current directory or
// PATH. exec preserves arguments, exit status and signal handling. The JAX
// binary accepts --jax itself, so no second parser or argument rewriting is
// needed. Default builds never load the JAX engine or its assets.
static int cf_select_engine(bool requested_jax, char** argv) {
    if (!requested_jax || CF_JAX_MODE) return 0;
    char executable[4096];
    ssize_t n = readlink("/proc/self/exe", executable, sizeof(executable) - 1);
    if (n < 0 || n == (ssize_t)sizeof(executable) - 1) {
        fprintf(stderr, "cannot resolve executable for --jax\n");
        return 1;
    }
    executable[n] = 0;
    std::string path(executable);
#ifdef CRAFTAX_COMPACT_OBS
    const char* binary = "craftax_full_cuda_compact_jax";
    const char* target = "full-compact-jax";
#else
    const char* binary = "craftax_full_cuda_jax";
    const char* target = "full-jax";
#endif
    path = path.substr(0, path.find_last_of('/') + 1) + binary;
    execv(path.c_str(), argv);
    fprintf(stderr, "--jax could not start %s: %s. Build with `make %s` "
                    "and keep the companion beside this executable.\n",
            path.c_str(), strerror(errno), target);
    return 1;
}

static constexpr uint32_t CF_CKPT_V1 = 0x31574643u;  // CFW1: legacy default
static constexpr uint32_t CF_CKPT_V2 = 0x32574643u;  // CFW2: explicit identity

static bool cf_write_weight_header(FILE* f, uint32_t hidden, uint32_t layers,
                                   uint32_t count) {
    uint32_t hdr[6] = {CF_CKPT_V2, hidden, layers, count,
                      CF_JAX_MODE ? 1u : 0u, (uint32_t)strlen(CF_ENGINE_ID)};
    return fwrite(hdr, sizeof(hdr), 1, f) == 1
        && fwrite(CF_ENGINE_ID, 1, hdr[5], f) == hdr[5];
}

static bool cf_read_weight_header(FILE* f, uint32_t hidden, uint32_t layers,
                                  uint32_t count) {
    uint32_t hdr[4];
    if (fread(hdr, sizeof(hdr), 1, f) != 1 || hdr[1] != hidden
        || hdr[2] != layers || hdr[3] != count) return false;
    if (hdr[0] == CF_CKPT_V1) return !CF_JAX_MODE;
    if (hdr[0] != CF_CKPT_V2) return false;
    uint32_t mode[2];
    char identity[256];
    if (fread(mode, sizeof(mode), 1, f) != 1
        || mode[0] != (CF_JAX_MODE ? 1u : 0u)
        || mode[1] != strlen(CF_ENGINE_ID) || mode[1] >= sizeof(identity))
        return false;
    return fread(identity, 1, mode[1], f) == mode[1]
        && memcmp(identity, CF_ENGINE_ID, mode[1]) == 0;
}

// Raw frame/level bytes remain readable by existing rendering tools.
static bool cf_write_replay_metadata(const char* path, uint64_t seed) {
    std::string metadata = std::string(path) + ".meta.json";
    FILE* f = fopen(metadata.c_str(), "w");
    if (!f) return false;
    int written = fprintf(f, "{\"jax\":%s,\"engine\":\"%s\",\"seed\":%llu}\n",
                          CF_JAX_MODE ? "true" : "false", CF_ENGINE_ID,
                          (unsigned long long)seed);
    int closed = fclose(f);
    return written >= 0 && closed == 0;
}
