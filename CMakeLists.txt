cmake_minimum_required(VERSION 3.24)
project(CudaProject LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_ARCHITECTURES native) # compile for the server's GPU (Blackwell)

# Algorithm code lives in common/ (one-thread reference), cuda/ (P1, P3) and mpi/ (P2, P4).
# Timing, cache flushes and checks live in bench/, whose programs call the algorithm code.

# Algorithm 1's activation bits: 8 (default) or 4, in its own build folder, e.g.
#   cmake -S . -B cmake-build-int4 -DCMAKE_BUILD_TYPE=Release -DCALIB_BITS=4
set(CALIB_BITS 8 CACHE STRING "Algorithm 1 activation bits (8 or 4)")
math(EXPR CALIB_LEVELS "1 << (${CALIB_BITS} - 1)") # non-negative levels: 128 or 8

# P1: Algorithm 1 in CUDA, benchmarked against the one-thread baseline
add_executable(calib bench/calib_gpu.cu bench/calib_cpu.cpp)
target_include_directories(calib PRIVATE common cuda bench)
target_compile_definitions(calib PRIVATE LEVELS=${CALIB_LEVELS})

# Algorithm 2's one-thread version (T(1) for P3 and P4), benchmarked on its own until
# P3's benchmark links bench/gptq_cpu.cpp too
add_executable(gptq_cpu bench/gptq_cpu_main.cpp bench/gptq_cpu.cpp)
target_include_directories(gptq_cpu PRIVATE common bench)

# P2: Algorithm 1 in MPI, built only where MPI is installed (the server)
find_package(MPI COMPONENTS CXX)
if (MPI_CXX_FOUND)
    add_executable(calib_mpi bench/calib_mpi.cpp)
    target_include_directories(calib_mpi PRIVATE common mpi bench)
    target_link_libraries(calib_mpi PRIVATE MPI::MPI_CXX)
    target_compile_definitions(calib_mpi PRIVATE LEVELS=${CALIB_LEVELS})

    # P4: Algorithm 2 in MPI
    add_executable(gptq_mpi bench/gptq_mpi.cpp)
    target_include_directories(gptq_mpi PRIVATE common mpi bench)
    target_link_libraries(gptq_mpi PRIVATE MPI::MPI_CXX)
endif ()
