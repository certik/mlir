// C0 feature test: prints a checksum line per feature; must match clang
// (cc -o t c0_features.c ../stage1/host_libc.c). Like every C0 program, it
// does not depend on the size of int or on the signedness of char.
long host_write(long fd, char *buf, long n);
char *host_alloc(long n);
struct Pt { char c; long x; long y; struct Pt *next; char name[5]; };
enum { A, B = 7, C, NEG = -3 };
long g;
long garr[10];
struct Pt gpt;
char buf[64];
long blen;
void out(long v) {
    char tmp[24];
    long n;
    long neg;
    n = 0; neg = v < 0;
    if (neg) v = -v;
    if (v == 0) tmp[n++] = '0';
    while (v) { tmp[n++] = '0' + v % 10; v = v / 10; }
    if (neg) tmp[n++] = '-';
    while (n) { n--; buf[blen++] = tmp[n]; }
    buf[blen++] = ' ';
}
void nl() { buf[blen++] = '\n'; host_write(1, buf, blen); blen = 0; }
long fib(long n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }
char retc(long x) { return x; }
long many(long a, long b, long c, long d, long e, long f, long g2, long h, long i) {
    return a - b * c + d / e - f % g2 + (h << 3) - (i >> 1);
}
int main(int argc, char **argv) {
    long i;
    long s;
    char *p;
    long iv;
    char cv;
    struct Pt *q;
    long *lp;
    out(A); out(B); out(C); out(NEG); out(sizeof(struct Pt)); out(sizeof(long)); out(sizeof(char *)); nl();
    s = 0; i = 0;
    while (i < 10) { if (i == 3) { i++; continue; } if (i == 8) break; s = s + i * i; i++; }
    out(s); out(i); nl();
    i = 0; s = 0;
    while (1) { i++; if (i > 100) break; if (i % 3) continue; s = s + i; }
    out(s); nl();
    out(fib(20)); out(many(100, 3, 4, 50, 7, 23, 5, 9, -17)); nl();
    cv = 100; iv = 3000000000; out(cv); out(iv); cv = 'a'; cv = cv + 1; out(cv); nl();
    out(-7 / 2); out(-7 % 2); out(7 % -2); out(-1 >> 1); s = 1; out(s << 40); out(~5); out(!0); out(!9); nl();
    out(3 < 4); out(4 < 3); out(3 <= 3); out(5 >= 6); out(5 == 5); out(5 != 5); out(-1 < 0); nl();
    out(1 && 2); out(0 && 1); out(0 || 0); out(0 || 7); out(5 & 3); out(5 | 3); out(5 ^ 3); nl();
    q = (struct Pt *)host_alloc(sizeof(struct Pt) * 3);
    q->x = 11; q[1].x = 22; (q + 2)->x = 33; q->next = q + 2; q->next->y = -5;
    q->name[0] = 'h'; q->name[4] = 'z';
    out(q->x + q[1].x + q[2].x); out(q[2].y); out(q->name[4]); out(&q[2] - q); nl();
    gpt.x = 9; gpt.c = 1; garr[3] = 44; g = garr[3] + gpt.x + gpt.c; out(g); nl();
    lp = garr; lp = lp + 3; out(*lp); lp--; *lp = 7; out(garr[2]); out(lp[1]); nl();
    p = "hello" " world"; s = 0; while (*p) s = s * 31 + *p++; out(s); nl();
    s = 1; s = s << 10; s = s | 5; s = s ^ 1; s = s - 2; s = s * 3; s = s / 2; s = s % 1000; s = s & 255; s = s >> 1; out(s); nl();
    i = 5; s = i++; i++; s = s + i; out(s); out(i--); i--; out(i); nl();
    out("abc"[1]); out('\n'); out('\\'); out('\''); out(0x1F); out(0xffffffff); out(-65536); out(-65537); out(1234567890123); nl();
    i = 0; while (i < 7) { i = i + 2; } out(i); nl();
    { long i; i = 99; out(i); } out(i); nl();
    { struct Pt lpt; long arr[4]; char cs[3]; lpt.x = 5; lpt.name[1] = 'q'; arr[0] = 1; arr[3] = lpt.x + lpt.name[1];
      cs[2] = 'z'; out(arr[3] + arr[0]); out(cs[2]); out((char)(256 + 65)); if (i > 3) { if (i < 9) out(1); else out(2); } else out(3); } nl();
    cv = 127; out(cv++); out(cv); cv = -128; out(cv--); out(cv); out(retc(300)); out(retc(200)); nl();
    return 3;
}
