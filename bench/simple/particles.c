// Simple benchmark: particle walk (double math + builtin sqrt).
#include <stdio.h>
#include <stdlib.h>

#define P 20000
#define STEPS 2000

int main(void) {
    double *px = (double *)malloc((size_t)P * sizeof(double));
    double *py = (double *)malloc((size_t)P * sizeof(double));
    double *vx = (double *)malloc((size_t)P * sizeof(double));
    double *vy = (double *)malloc((size_t)P * sizeof(double));
    for (int i = 0; i < P; i++) {
        px[i] = (double)(i * 37 % 1000) * 0.1;
        py[i] = (double)(i * 53 % 1000) * 0.1;
        vx[i] = (double)((i * 11) % 100 - 50) * 0.01;
        vy[i] = (double)((i * 19) % 100 - 50) * 0.01;
    }
    double energy = 0.0;
    for (int s = 0; s < STEPS; s++) {
        for (int i = 0; i < P; i++) {
            // Gentle attraction toward (50, 50).
            double dx = 50.0 - px[i];
            double dy = 50.0 - py[i];
            double r2 = dx * dx + dy * dy + 1.0;
            double inv = 1.0 / __builtin_sqrt(r2);
            vx[i] += dx * inv * 0.001;
            vy[i] += dy * inv * 0.001;
            px[i] += vx[i];
            py[i] += vy[i];
            energy += vx[i] * vx[i] + vy[i] * vy[i];
        }
    }
    printf("particles: energy = %.6f p0 = (%.4f, %.4f)\n",
           energy, px[0], py[0]);
    return 0;
}