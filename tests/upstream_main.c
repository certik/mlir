// Hosted entry shim used by upstream-LLVM builds where libc provides
// _start / __libc_start_main. Compiled together with platform_*.c built with
// -DPLATFORM_SKIP_ENTRY, so corec's bare-metal _start is not defined.

#include <platform/platform.h>

#include "app_main.h"

int main(int argc, char **argv, char **envp) {
    platform_init(argc, argv, envp);
    return app_main();
}
