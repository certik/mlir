// Simple benchmark: Collatz sequences (integer branches + %//).
#include <stdio.h>

int main(void) {
    int best_len = 0, best_n = 0, total = 0;
    for (int n = 1; n <= 2000000; n++) {
        long long x = n;
        int len = 0;
        while (x != 1) {
            if (x % 2 == 0) x /= 2;
            else x = 3 * x + 1;
            len++;
        }
        total += len;
        if (len > best_len) { best_len = len; best_n = n; }
    }
    printf("collatz: best=%d len=%d total=%d\n", best_n, best_len, total);
    return 0;
}