// The timing method shared by every benchmark in the project, both algorithms, GPU, CPU
// and MPI alike: TIMED_RUNS runs after one warm-up, caches flushed before each run, and
// the median reported, so one run slowed by the OS doesn't move the result.
// scripts/run_experiments.sh also launches each configuration 3 times and
// scripts/summarize.py takes each time's median across the launches.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <vector>
#include <unistd.h>

constexpr int TIMED_RUNS = 20;

inline double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t h = v.size() / 2;
    return v.size() % 2 ? v[h] : (v[h - 1] + v[h]) / 2;
}

inline double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// CPU cache sizes in bytes, from the OS. Falls back to sizes larger than this server's
// (45 MB L3, 2 MB L2 per core) if the OS doesn't report them.
inline size_t cpu_cache_bytes(int level) {
    const long b = sysconf(level == 3 ? _SC_LEVEL3_CACHE_SIZE : _SC_LEVEL2_CACHE_SIZE);
    return b > 0 ? static_cast<size_t>(b) : (level == 3 ? 64u : 4u) << 20;
}

// Pushes the tensor out of the CPU caches before a timed run, like the GPU's L2 flush in
// calib_gpu.cu. Writing one byte per 64-byte line loads and dirties the whole line; volatile
// stops the compiler from deleting stores nobody reads.
inline void flush_cpu_caches(size_t bytes) {
    static std::vector<unsigned char> buf;
    static unsigned char fill = 0;
    if (buf.size() < bytes) buf.resize(bytes);
    volatile unsigned char* p = buf.data();
    ++fill;
    for (size_t i = 0; i < bytes; i += 64) p[i] = fill;
}
