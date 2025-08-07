#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define SIZE 200
#define SCALAR 5

void scalar_add_static(int *vec, int chunk_size, int num_threads) {
    double start = omp_get_wtime();
    omp_set_num_threads(num_threads);

    #pragma omp parallel for schedule(static, chunk_size)
    for (int i = 0; i < SIZE; i++) {
        vec[i] += SCALAR;
    }

    double end = omp_get_wtime();
    printf("[STATIC] Threads: %d, Chunk Size: %d, Time: %f sec\n", num_threads, chunk_size, end - start);
}

void scalar_add_dynamic(int *vec, int chunk_size, int num_threads) {
    double start = omp_get_wtime();
    omp_set_num_threads(num_threads);

    #pragma omp parallel for schedule(dynamic, chunk_size)
    for (int i = 0; i < SIZE; i++) {
        vec[i] += SCALAR;
    }

    double end = omp_get_wtime();
    printf("[DYNAMIC] Threads: %d, Chunk Size: %d, Time: %f sec\n", num_threads, chunk_size, end - start);
}

void scalar_add_nowait_demo(int *vec1, int *vec2) {
    double start = omp_get_wtime();

    #pragma omp parallel num_threads(4)
    {
        #pragma omp for nowait
        for (int i = 0; i < SIZE; i++) {
            vec1[i] += SCALAR;
        }

        #pragma omp for
        for (int i = 0; i < SIZE; i++) {
            vec2[i] += SCALAR;
        }
    }

    double end = omp_get_wtime();
    printf("[NOWAIT Demo] Time: %f sec\n", end - start);
}

int main() {
    int vec[SIZE], vec1[SIZE], vec2[SIZE];

    // Initialize vectors
    for (int i = 0; i < SIZE; i++) {
        vec[i] = i;
        vec1[i] = i;
        vec2[i] = i;
    }

    int chunk_sizes[] = {1, 5, 10, 20, 50};
    int threads[] = {2, 4};

    for (int t = 0; t < 2; t++) {
        for (int c = 0; c < 5; c++) {
            // Reinitialize vector for each run
            for (int i = 0; i < SIZE; i++) vec[i] = i;
            scalar_add_static(vec, chunk_sizes[c], threads[t]);

            for (int i = 0; i < SIZE; i++) vec[i] = i;
            scalar_add_dynamic(vec, chunk_sizes[c], threads[t]);

            printf("\n");
        }
    }

    scalar_add_nowait_demo(vec1, vec2);

    return 0;
}
