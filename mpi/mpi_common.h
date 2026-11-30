// MPI code shared by P2 and P4: each rank reads its own share of the images straight from
// the file. No timing here.
#pragma once

#include <mpi.h>

#include <cstdint>
#include <cstdio>
#include <vector>

// This rank's share of the chosen images, read straight from the file.
struct Slice {
    std::vector<float> x;  // my values
    size_t file_images = 0; // images in the file
    size_t images = 0;      // images all ranks use together
    size_t per_image = 0;   // values per image
    size_t my_first = 0;    // first image of mine
    size_t my_images = 0;   // how many images are mine
};

// Rank r owns images r * N / p .. (r + 1) * N / p - 1 of the N chosen, so shares differ
// by at most one image. Images are first in the file, so each share is one contiguous read.
inline Slice read_slice(const char* path, size_t first, size_t images, int rank, int p) {
    MPI_File f;
    if (MPI_File_open(MPI_COMM_WORLD, path, MPI_MODE_RDONLY, MPI_INFO_NULL, &f) != MPI_SUCCESS) {
        if (rank == 0) std::fprintf(stderr, "cannot open %s\n", path);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // Header: int32 ndim, then ndim int32 dims
    int32_t ndim = 0;
    MPI_File_read_at(f, 0, &ndim, 1, MPI_INT32_T, MPI_STATUS_IGNORE);
    std::vector<int32_t> dims(ndim > 0 ? ndim : 1);
    MPI_File_read_at(f, sizeof(int32_t), dims.data(), ndim, MPI_INT32_T, MPI_STATUS_IGNORE);

    Slice s;
    s.file_images = dims[0];
    s.per_image = 1;
    for (int i = 1; i < ndim; ++i) s.per_image *= dims[i];
    if (images == 0 && first < s.file_images) images = s.file_images - first;
    if (ndim < 1 || images == 0 || first + images > s.file_images) {
        if (rank == 0) std::fprintf(stderr, "%s has %zu images\n", path, s.file_images);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    s.images = images;
    s.my_first = first + rank * images / p;
    s.my_images = first + (rank + 1) * images / p - s.my_first;

    // Skip the header and the images before mine
    s.x.resize(s.my_images * s.per_image);
    const MPI_Offset offset = sizeof(int32_t) * (1 + ndim) + s.my_first * s.per_image * sizeof(float);
    MPI_File_read_at(f, offset, s.x.data(), static_cast<int>(s.x.size()), MPI_FLOAT, MPI_STATUS_IGNORE);
    MPI_File_close(&f);
    return s;
}
