// Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
#include <cuda_runtime.h>

extern "C" __global__ void set_recovery_mode(cudaGraphConditionalHandle handle,
                                               const long long *health, int overflow_word,
                                               int underfill_word, int bad_word, int slots) {
    const bool failed = health[overflow_word] != 0 || health[underfill_word] != 0;
    const long long bad = health[bad_word];
    const unsigned int mode = failed ? (bad > 0 && bad <= slots ? 0 : 1) : 2;
    cudaGraphSetConditional(handle, mode);
}
