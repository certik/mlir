// Simple benchmark: sieve of Eratosthenes, sum of primes below 5,000,000.
#include <stdio.h>

#define N 5000000

static unsigned char sieve[N];

int main(void) {
    long long sum = 0;
    int count = 0;
    for (int rep = 0; rep < 20; rep++) {
        for (int i = 0; i < N; i++) sieve[i] = 1;
        sieve[0] = 0;
        sieve[1] = 0;
        for (int i = 2; (long long)i * i < N; i++) {
            if (sieve[i]) {
                for (int j = i * i; j < N; j += i)
                    sieve[j] = 0;
            }
        }
        if (rep == 0) {
            for (int i = 0; i < N; i++) {
                if (sieve[i]) { sum += i; count++; }
            }
        }
    }
    printf("primes: count=%d sum=%lld\n", count, sum);
    return 0;
}