#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <string.h>

int compareAsc(const void *a, const void *b) {
    return (*(int *)a - *(int *)b);
}

int compareDesc(const void *a, const void *b) {
    return (*(int *)b - *(int *)a);
}

void compute_min_scalar(int *A, int *B, int n, int num_threads, char *schedule_type) {
    long long result = 0;
    double start, end;

    omp_set_num_threads(num_threads);
    result = 0;

    start = omp_get_wtime();

    if (strcmp(schedule_type, "static") == 0) {
        #pragma omp parallel for schedule(static) reduction(+:result)
        for (int i = 0; i < n; i++) {
            result += (long long)A[i] * B[i];
        }
    } else if (strcmp(schedule_type, "dynamic") == 0) {
        #pragma omp parallel for schedule(dynamic, 1000) reduction(+:result)
        for (int i = 0; i < n; i++) {
            result += (long long)A[i] * B[i];
        }
    } else if (strcmp(schedule_type, "guided") == 0) {
        #pragma omp parallel for schedule(guided) reduction(+:result)
        for (int i = 0; i < n; i++) {
            result += (long long)A[i] * B[i];
        }
    }

    end = omp_get_wtime();

    printf("Schedule: %-8s | Time: %.6f sec | Result: %lld\n", schedule_type, end - start, result);
}

int main() {
    int n, num_threads;
    printf("Enter size of vectors: ");
    scanf("%d", &n);

    printf("Enter number of threads: ");
    scanf("%d", &num_threads);

    int *A = (int *)malloc(n * sizeof(int));
    int *B = (int *)malloc(n * sizeof(int));

    if (A == NULL || B == NULL) {
        printf("Memory allocation failed.\n");
        return -1;
    }

    // Initialize random data
    srand(42);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        A[i] = rand() % 1000;
        B[i] = rand() % 1000;
    }

    // Sort A ascending, B descending
    qsort(A, n, sizeof(int), compareAsc);
    qsort(B, n, sizeof(int), compareDesc);

    // Try different strategies
    compute_min_scalar(A, B, n, num_threads, "static");
    compute_min_scalar(A, B, n, num_threads, "dynamic");
    compute_min_scalar(A, B, n, num_threads, "guided");

    free(A);
    free(B);
    return 0;
}
