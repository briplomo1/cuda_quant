cmake_minimum_required(VERSION 3.24)
project(CudaProject LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_ARCHITECTURES native) # compile for the server's GPU (Blackwell)

# Algorithm code lives in common/ (one-thread reference), cuda/ (P1, P3) and mpi/ (P2, P4).
# Timing, cache flushes and checks live in bench/, whose programs call the algorithm code.

# P1: Algorithm 1 in CUDA, benchmarked against the one-thread baseline
add_executable(calib bench/calib_gpu.cu bench/calib_cpu.cpp)
target_include_directories(calib PRIVATE common cuda bench)

# P2: Algorithm 1 in MPI, built only where MPI is installed (the server)
find_package(MPI COMPONENTS CXX)
if (MPI_CXX_FOUND)
    add_executable(calib_mpi bench/calib_mpi.cpp)
    target_include_directories(calib_mpi PRIVATE common mpi bench)
    target_link_libraries(calib_mpi PRIVATE MPI::MPI_CXX)
endif ()
