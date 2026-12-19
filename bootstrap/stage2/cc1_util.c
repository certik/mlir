// ------------------------------------------------------------ util

long g_minlong;          // 0x8000000000000000, set in util_init

void util_init() {
    g_minlong = 1;
    g_minlong = g_minlong << 63;
}

char *rt_heap;
long rt_heap_left;

// Zero-filled memory that is never freed.
char *rt_alloc(long n) {
    char *p;
    n = (n + 15) / 16 * 16;
    if (n > rt_heap_left) {
        rt_heap_left = 1073741824;
        if (n > rt_heap_left) rt_heap_left = n;
        rt_heap = host_alloc(rt_heap_left);
        if (!rt_heap) { host_write(2, "cc1: out of memory\n", 19); host_exit(1); }
    }
    p = rt_heap;
    rt_heap = rt_heap + n;
    rt_heap_left = rt_heap_left - n;
    return p;
}

long cstrlen(char *s) {
    long n;
    n = 0;
    while (s[n]) n++;
    return n;
}

long memeq(char *a, char *b, long n) {
    long i;
    i = 0;
    while (i < n) {
        if (a[i] != b[i]) return 0;
        i++;
    }
    return 1;
}

void memcpy0(char *d, char *s, long n) {
    long i;
    i = 0;
    while (i < n) { d[i] = s[i]; i++; }
}

long streq0(char *a, char *b) {
    while (*a && *a == *b) { a++; b++; }
    return *a == *b;
}

char *strndup0(char *s, long n) {
    char *d;
    d = rt_alloc(n + 1);
    memcpy0(d, s, n);
    d[n] = 0;
    return d;
}

char *strcat0(char *a, char *b) {
    long na;
    long nb;
    char *d;
    na = cstrlen(a);
    nb = cstrlen(b);
    d = rt_alloc(na + nb + 1);
    memcpy0(d, a, na);
    memcpy0(d + na, b, nb);
    d[na + nb] = 0;
    return d;
}

// unsigned 64-bit helpers (C0 only has signed arithmetic)
long ult(long a, long b) { return (a ^ g_minlong) < (b ^ g_minlong); }
long ule(long a, long b) { return (a ^ g_minlong) <= (b ^ g_minlong); }
long lsr(long a, long n) {
    if (n <= 0) return a;
    if (n >= 64) return 0;
    return (a >> n) & ~(g_minlong >> (n - 1));
}
long udiv(long a, long b) {
    long q;
    long r;
    long i;
    if (b < 0) { if (ule(b, a)) return 1; return 0; }
    if (a >= 0) return a / b;
    // a >= 2^63: long division one bit at a time
    q = 0;
    r = 0;
    i = 63;
    while (i >= 0) {
        r = (r << 1) | ((a >> i) & 1);
        q = q << 1;
        if (r < 0 || r >= b) { r = r - b; q = q | 1; }
        i--;
    }
    return q;
}
long umod(long a, long b) { return a - udiv(a, b) * b; }

// ------------------------------------------------------------ output to stderr

void eputs(char *s) { host_write(2, s, cstrlen(s)); }
void eputsn(char *s, long n) { host_write(2, s, n); }
void eputn(long n) {
    char b[24];
    long i;
    i = 23;
    b[i] = 0;
    if (n == 0) { eputs("0"); return; }
    if (n < 0) { eputs("-"); n = -n; }
    while (n > 0) { i--; b[i] = '0' + n % 10; n = n / 10; }
    eputs(b + i);
}

void fatal(char *msg) {
    eputs("cc1: error: ");
    eputs(msg);
    eputs("\n");
    host_exit(1);
}

void error_at_tok(struct Token *tok, char *msg) {
    struct Token *o;
    if (tok && tok->file) {
        o = tok;
        while (o->origin) o = o->origin;
        eputs(o->file->name);
        eputs(":");
        eputn(o->line);
        eputs(": ");
    }
    eputs("error: ");
    eputs(msg);
    if (tok && tok->len > 0 && tok->len < 80) {
        eputs(" near '");
        eputsn(tok->loc, tok->len);
        eputs("'");
    }
    eputs("\n");
    host_exit(1);
}

// ------------------------------------------------------------ byte buffers

struct Buf {
    char *data;
    long len;
    long cap;
};

struct Buf *buf_new(long cap) {
    struct Buf *b;
    b = (struct Buf *)rt_alloc(sizeof(struct Buf));
    b->data = rt_alloc(cap);
    b->cap = cap;
    return b;
}

void buf_reserve(struct Buf *b, long n) {
    char *d;
    long c;
    if (b->len + n <= b->cap) return;
    c = b->cap * 2;
    while (c < b->len + n) c = c * 2;
    d = rt_alloc(c);
    memcpy0(d, b->data, b->len);
    b->data = d;
    b->cap = c;
}

void buf_put1(struct Buf *b, long v) {
    buf_reserve(b, 1);
    b->data[b->len] = v;
    b->len++;
}

void buf_put4(struct Buf *b, long v) {
    buf_reserve(b, 4);
    b->data[b->len] = v;
    b->data[b->len + 1] = v >> 8;
    b->data[b->len + 2] = v >> 16;
    b->data[b->len + 3] = v >> 24;
    b->len = b->len + 4;
}

void buf_put8(struct Buf *b, long v) {
    buf_put4(b, v);
    buf_put4(b, v >> 32);
}

long get4(char *p) {
    return (p[0] & 255) | ((p[1] & 255) << 8) | ((p[2] & 255) << 16) | ((p[3] & 255) << 24);
}

void set4(char *p, long v) {
    p[0] = v;
    p[1] = v >> 8;
    p[2] = v >> 16;
    p[3] = v >> 24;
}

long get8(char *p) {
    return get4(p) | (get4(p + 4) << 32);
}

void set8(char *p, long v) {
    set4(p, v);
    set4(p + 4, v >> 32);
}

// ------------------------------------------------------------ names

struct Name **g_names;   // 65536 hash chains

long hash_bytes(char *s, long n) {
    long h;
    long i;
    h = 5381;
    i = 0;
    while (i < n) { h = (h * 33 + (s[i] & 255)) & 16777215; i++; }
    return h;
}

struct Name *intern(char *s, long n) {
    long h;
    struct Name *nm;
    h = hash_bytes(s, n);
    nm = g_names[h & 65535];
    while (nm) {
        if (nm->hash == h && nm->len == n && memeq(nm->s, s, n)) return nm;
        nm = nm->next;
    }
    nm = (struct Name *)rt_alloc(sizeof(struct Name));
    nm->s = strndup0(s, n);
    nm->len = n;
    nm->hash = h;
    nm->next = g_names[h & 65535];
    g_names[h & 65535] = nm;
    return nm;
}

struct Name *intern0(char *s) { return intern(s, cstrlen(s)); }

// ------------------------------------------------------------ floating point
//
// Conversions between decimal text, integers and IEEE 754 bit patterns,
// done with integer arithmetic only (exactly, rounding to nearest even).
// Big integers: little endian arrays of 24-bit limbs, d[0] = limb count.

long BIG_LIMBS() { return 400; }

long *big_new() { return (long *)rt_alloc(8 * (BIG_LIMBS() + 1)); }

void big_set(long *b, long v) {
    b[0] = 0;
    while (v > 0) { b[0]++; b[b[0]] = v & 16777215; v = v >> 24; }
}

void big_copy(long *d, long *s) {
    long i;
    i = 0;
    while (i <= s[0]) { d[i] = s[i]; i++; }
}

void big_mul_add(long *b, long m, long a) {
    long i;
    long c;
    c = a;
    i = 1;
    while (i <= b[0]) {
        c = b[i] * m + c;
        b[i] = c & 16777215;
        c = c >> 24;
        i++;
    }
    while (c > 0) { b[0]++; b[b[0]] = c & 16777215; c = c >> 24; }
}

void big_shl(long *b, long k) {
    long limbs;
    long bits;
    long i;
    long c;
    long v;
    if (b[0] == 0) return;
    limbs = k / 24;
    bits = k % 24;
    if (bits) {
        c = 0;
        i = 1;
        while (i <= b[0]) {
            v = (b[i] << bits) | c;
            b[i] = v & 16777215;
            c = v >> 24;
            i++;
        }
        if (c) { b[0]++; b[b[0]] = c; }
    }
    if (limbs) {
        i = b[0];
        while (i >= 1) { b[i + limbs] = b[i]; i--; }
        i = 1;
        while (i <= limbs) { b[i] = 0; i++; }
        b[0] = b[0] + limbs;
    }
    if (b[0] > BIG_LIMBS() - 2) fatal("floating constant out of range");
}

long big_cmp(long *a, long *b) {
    long i;
    if (a[0] != b[0]) { if (a[0] < b[0]) return -1; return 1; }
    i = a[0];
    while (i >= 1) {
        if (a[i] != b[i]) { if (a[i] < b[i]) return -1; return 1; }
        i--;
    }
    return 0;
}

// a -= b (a >= b)
void big_sub(long *a, long *b) {
    long i;
    long br;
    long v;
    br = 0;
    i = 1;
    while (i <= a[0]) {
        v = a[i] - br;
        if (i <= b[0]) v = v - b[i];
        if (v < 0) { v = v + 16777216; br = 1; } else br = 0;
        a[i] = v;
        i++;
    }
    while (a[0] > 0 && a[a[0]] == 0) a[0]--;
}

long big_bitlen(long *b) {
    long n;
    long top;
    if (b[0] == 0) return 0;
    n = (b[0] - 1) * 24;
    top = b[b[0]];
    while (top) { n++; top = top >> 1; }
    return n;
}

// Round num/den * 2^0 to a binary floating point number with p mantissa
// bits, exponent bias `bias`, and return its bit pattern.
long big_to_fbits(long *num, long *den, long p, long bias) {
    long *n;
    long *t;
    long s;
    long q;
    long bit;
    long e;
    long m;
    long g;
    long sticky;
    long emin;
    long tries;
    n = big_new();
    t = big_new();
    emin = 1 - bias;
    s = p - (big_bitlen(num) - big_bitlen(den));
    tries = 0;
    while (1) {
        // q = floor(num * 2^s / den), with p + 1 bits wanted
        big_copy(n, num);
        if (s > 0) big_shl(n, s);
        q = 0;
        bit = p + 2;
        while (bit >= 0) {
            big_copy(t, den);
            if (s < 0) big_shl(t, -s);
            big_shl(t, bit);
            if (big_cmp(n, t) >= 0) { big_sub(n, t); q = q | ((long)1 << bit); }
            bit--;
        }
        tries++;
        if (tries > 8) fatal("floating constant conversion failed");
        if (q >= ((long)1 << (p + 1))) { s--; continue; }
        if (q < ((long)1 << p)) { s++; continue; }
        break;
    }
    // value = q * 2^-s,  q in [2^p, 2^(p+1)),  e = exponent of the leading bit
    e = p - s;
    if (e < emin) {
        // subnormal: redo with fewer bits
        s = s - (emin - e);
        big_copy(n, num);
        if (s > 0) big_shl(n, s);
        q = 0;
        bit = p + 2;
        while (bit >= 0) {
            big_copy(t, den);
            if (s < 0) big_shl(t, -s);
            big_shl(t, bit);
            if (big_cmp(n, t) >= 0) { big_sub(n, t); q = q | ((long)1 << bit); }
            bit--;
        }
        sticky = n[0] != 0;
        m = q >> 1;
        g = q & 1;
        if (g && (sticky || (m & 1))) m++;
        return m;     // a carry into bit p-1 gives the smallest normal number
    }
    sticky = n[0] != 0;
    m = q >> 1;
    g = q & 1;
    if (g && (sticky || (m & 1))) m++;
    if (m == ((long)1 << p)) { m = m >> 1; e++; }
    if (e + bias >= 2 * bias + 1) return (2 * bias + 1) << (p - 1);   // infinity
    return ((e + bias) << (p - 1)) | (m - ((long)1 << (p - 1)));
}

// Decimal (or hexadecimal) floating literal text -> bits; is_float: 32 bit.
long parse_fbits(char *s, long len, long is_float) {
    long *num;
    long *den;
    long i;
    long e10;
    long frac;
    long seen_dot;
    long ex;
    long exneg;
    long c;
    long p;
    long bias;
    long hex;
    num = big_new();
    den = big_new();
    big_set(num, 0);
    big_set(den, 1);
    i = 0;
    frac = 0;
    seen_dot = 0;
    hex = 0;
    if (len > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) { hex = 1; i = 2; }
    while (i < len) {
        c = s[i];
        if (c == '.') { seen_dot = 1; i++; continue; }
        if (hex) {
            if (c >= '0' && c <= '9') c = c - '0';
            else if (c >= 'a' && c <= 'f') c = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') c = c - 'A' + 10;
            else break;
            big_mul_add(num, 16, c);
            if (seen_dot) frac = frac + 4;
        } else {
            if (c < '0' || c > '9') break;
            big_mul_add(num, 10, c - '0');
            if (seen_dot) frac++;
        }
        i++;
    }
    ex = 0;
    exneg = 0;
    if (i < len && (s[i] == 'e' || s[i] == 'E' || s[i] == 'p' || s[i] == 'P')) {
        i++;
        if (s[i] == '-') { exneg = 1; i++; } else if (s[i] == '+') i++;
        while (i < len && s[i] >= '0' && s[i] <= '9') { ex = ex * 10 + s[i] - '0'; i++; }
    }
    if (exneg) ex = -ex;
    if (num[0] == 0) return 0;
    if (is_float) { p = 24; bias = 127; } else { p = 53; bias = 1023; }
    if (hex) {
        e10 = ex - frac;      // a binary exponent
        if (e10 > 0) big_shl(num, e10); else big_shl(den, -e10);
        return big_to_fbits(num, den, p, bias);
    }
    e10 = ex - frac;
    if (e10 > 400) e10 = 400;
    if (e10 < -800) return 0;
    while (e10 > 0) { big_mul_add(num, 10, 0); e10--; }
    while (e10 < 0) { big_mul_add(den, 10, 0); e10++; }
    return big_to_fbits(num, den, p, bias);
}

// 64-bit integer (unsigned if is_unsigned) -> floating bits.
long int_to_fbits(long v, long is_unsigned, long is_float) {
    long *num;
    long *den;
    long neg;
    long r;
    long p;
    long bias;
    if (v == 0) return 0;
    neg = 0;
    num = big_new();
    den = big_new();
    big_set(den, 1);
    if (!is_unsigned && v < 0) { neg = 1; v = -v; }
    if (v < 0) {    // >= 2^63
        big_set(num, lsr(v, 1));
        big_shl(num, 1);
        big_mul_add(num, 1, v & 1);
    } else {
        big_set(num, v);
    }
    if (is_float) { p = 24; bias = 127; } else { p = 53; bias = 1023; }
    r = big_to_fbits(num, den, p, bias);
    if (neg) {
        if (is_float) r = r | ((long)1 << 31);
        else r = r | g_minlong;
    }
    return r;
}

// floating bits -> 64-bit integer, truncating (C conversion).
long fbits_to_int(long bits, long is_float) {
    long e;
    long m;
    long neg;
    long p;
    long bias;
    long v;
    if (is_float) { p = 24; bias = 127; neg = (bits >> 31) & 1; e = (bits >> 23) & 255; m = bits & 8388607; }
    else { p = 53; bias = 1023; neg = bits < 0; e = (bits >> 52) & 2047; m = bits & 4503599627370495; }
    if (e == 0) return 0;
    m = m | ((long)1 << (p - 1));
    e = e - bias;                 // value = m * 2^(e - (p - 1))
    if (e < 0) return 0;
    if (e - (p - 1) >= 0) v = m << (e - (p - 1));
    else v = m >> ((p - 1) - e);
    if (neg) v = -v;
    return v;
}

// floating bits conversion between float and double.
long fbits_convert(long bits, long from_float, long to_float) {
    long *num;
    long *den;
    long e;
    long m;
    long neg;
    long r;
    if (from_float == to_float) return bits;
    num = big_new();
    den = big_new();
    big_set(den, 1);
    if (from_float) {
        neg = (bits >> 31) & 1;
        e = (bits >> 23) & 255;
        m = bits & 8388607;
        if (e == 255) { r = 2047; r = (r << 52) | (m << 29); }
        else if (e == 0 && m == 0) r = 0;
        else {
            if (e == 0) e = 1; else m = m | 8388608;
            big_set(num, m);
            e = e - 127 - 23;
            if (e > 0) big_shl(num, e); else big_shl(den, -e);
            r = big_to_fbits(num, den, 53, 1023);
        }
        if (neg) r = r | g_minlong;
        return r;
    }
    neg = bits < 0;
    e = (bits >> 52) & 2047;
    m = bits & 4503599627370495;
    if (e == 2047) r = (255 << 23) | (m >> 29) | (m != 0);
    else if (e == 0 && m == 0) r = 0;
    else {
        if (e == 0) e = 1; else m = m | 4503599627370496;
        big_set(num, m);
        e = e - 1023 - 52;
        if (e > 0) big_shl(num, e); else big_shl(den, -e);
        r = big_to_fbits(num, den, 24, 127);
    }
    if (neg) r = r | ((long)1 << 31);
    return r;
}
