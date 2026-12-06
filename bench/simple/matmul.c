// Simple benchmark: double-precision matrix multiply (FLOPs).
#include <stdio.h>
#include <stdlib.h>

#define N 120

int main(void) {
    double *a = (double *)malloc((size_t)N * N * sizeof(double));
    double *b = (double *)malloc((size_t)N * N * sizeof(double));
    double *c = (double *)malloc((size_t)N * N * sizeof(double));
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            a[i * N + j] = (double)((i * 31 + j * 17) % 97) * 0.25;
            b[i * N + j] = (double)((i * 13 + j * 7) % 89) * 0.5;
        }
    for (int rep = 0; rep < 200; rep++) {
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                double sum = 0.0;
                for (int k = 0; k < N; k++)
                    sum += a[i * N + k] * b[k * N + j];
                c[i * N + j] = sum;
            }
        }
    }
    double check = 0.0;
    for (int i = 0; i < N; i += 7)
        for (int j = 0; j < N; j += 5)
            check += c[i * N + j];
    printf("matmul: check = %.6f\n", check);
    return 0;
}