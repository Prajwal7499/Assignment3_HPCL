#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

void matrix_add(int **A, int **B, int **C, int n, int num_threads) {
    omp_set_num_threads(num_threads);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            C[i][j] = A[i][j] + B[i][j];
        }
    }
}

int main() {
    int sizes[] = {250, 500, 750, 1000, 2000};
    int num_sizes = sizeof(sizes)/sizeof(sizes[0]);
    int thread_counts[] = {1, 2, 4, 8};
    int num_threads_count = sizeof(thread_counts)/sizeof(thread_counts[0]);

    for (int s = 0; s < num_sizes; s++) {
        int n = sizes[s];
        printf("\nMatrix size: %d x %d\n", n, n);

        // Allocate matrices dynamically
        int **A = (int **)malloc(n * sizeof(int *));
        int **B = (int **)malloc(n * sizeof(int *));
        int **C = (int **)malloc(n * sizeof(int *));
        for (int i = 0; i < n; i++) {
            A[i] = (int *)malloc(n * sizeof(int));
            B[i] = (int *)malloc(n * sizeof(int));
            C[i] = (int *)malloc(n * sizeof(int));
        }

        // Initialize matrices A and B with some values
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                A[i][j] = i + j;
                B[i][j] = i - j;
            }
        }

        double baseline_time = 0.0;

        for (int t = 0; t < num_threads_count; t++) {
            int num_threads = thread_counts[t];

            double start = omp_get_wtime();
            matrix_add(A, B, C, n, num_threads);
            double end = omp_get_wtime();

            double exec_time = end - start;

            if (num_threads == 1) {
                baseline_time = exec_time;
            }

            double speedup = baseline_time / exec_time;

            printf("Threads: %d, Time: %.6f seconds, Speedup: %.2f\n", num_threads, exec_time, speedup);
        }

        // Free matrices
        for (int i = 0; i < n; i++) {
            free(A[i]);
            free(B[i]);
            free(C[i]);
        }
        free(A);
        free(B);
        free(C);
    }

    return 0;
}
