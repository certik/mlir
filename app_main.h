#pragma once

// Entry point of the native programs in this repo (the tinyC driver
// examples/tinyc/driver.c, parser.c, tests/cross/driver.c). It is called by
// the hosted entry shim tests/upstream_main.c (libc-linked builds, with the
// platform compiled with -DPLATFORM_SKIP_ENTRY), or by corec's platform
// `_start` otherwise. The platform is already initialized when it runs.
int app_main(void);
