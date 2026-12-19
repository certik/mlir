// ------------------------------------------------------------ driver

void usage() {
    eputs("usage: cc1 [-I DIR]... [-D NAME[=VALUE]]... -o OUT FILE.c...\n");
    host_exit(2);
}

int main(int argc, char **argv) {
    char **files;
    long nfiles;
    char **defs;
    long ndefs;
    char *out;
    long i;
    char *a;
    struct Token *t;
    util_init();
    g_names = (struct Name **)rt_alloc(8 * 65536);
    g_incdirs = (char **)rt_alloc(8 * 256);
    files = (char **)rt_alloc(8 * 1024);
    defs = (char **)rt_alloc(8 * 256);
    nfiles = 0;
    ndefs = 0;
    out = 0;
    i = 1;
    while (i < argc) {
        a = argv[i];
        if (a[0] == '-' && a[1] == 'I') {
            if (g_nincdirs >= 256) fatal("too many -I directories");
            if (a[2]) g_incdirs[g_nincdirs] = a + 2;
            else { i++; if (i >= argc) usage(); g_incdirs[g_nincdirs] = argv[i]; }
            g_nincdirs++;
        } else if (a[0] == '-' && a[1] == 'D') {
            if (ndefs >= 256) fatal("too many -D definitions");
            if (a[2]) defs[ndefs] = a + 2;
            else { i++; if (i >= argc) usage(); defs[ndefs] = argv[i]; }
            ndefs++;
        } else if (a[0] == '-' && a[1] == 'o' && a[2] == 0) {
            i++;
            if (i >= argc) usage();
            out = argv[i];
        } else if (a[0] == '-') {
            usage();
        } else {
            if (nfiles >= 1024) fatal("too many input files");
            files[nfiles] = a;
            nfiles++;
        }
        i++;
    }
    if (!out || nfiles == 0) usage();
    types_init();
    pp_init();
    parse_init();
    gen_init();
    arch_startup(global_sym(intern0("main")));
    i = 0;
    while (i < nfiles) {
        pp_reset(defs, ndefs);
        t = tokenize_file(files[i]);
        if (!t) { eputs("cc1: cannot open "); eputs(files[i]); eputs("\n"); host_exit(1); }
        t = preprocess(t);
        g_tu_index = i;
        parse_tu(t);
        i++;
    }
    link_and_write(out);
    return 0;
}
