#define COREC_STDLIB_PROVIDES_MEM 1
#define PLATFORM_SKIP_ENTRY 1
#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define main app_main
#include "collatz.c"
#undef main
#include "base/io.c"
#include "base/buddy.c"
#include "base/arena.c"
#include "base/scratch.c"
#include "base/format.c"
#include "base/math.c"
#include "base/string.c"
#include "base/strbuf.c"
#include "base/mem.c"
#include "base/numconv.c"
#include "base/assert.c"
#include "base/exit.c"
#include "stdio.c"
#include "stdlib.c"
#include "printf.c"
#include "string_impl.c"
#include "platform/platform_macos.c"

int main(int argc, char **argv, char **envp) {
    platform_init(argc, argv, envp);
    return app_main();
}
