# `tools/fuzzer/` — Differential Fuzzer & Corpus Harness

Self-contained differential fuzzing and corpus-management suite for `valhall2spirv` + `nterp` + host Vulkan (`Lavapipe`), with vendored `spirv-tools` under `third_party/prebuilts/spirv-tools/bin/`.

## Build

`tools/fuzzer/` is built automatically by the root CMake build (`-DPANTHOR_BUILD_FUZZER=ON`, default `ON`):

```bash
cmake --build build -j2 --target panthor_fuzzer test_fuzzer_worker_isolation
```

For ASan + UBSan instrumentation (in a separate build directory):

```bash
cmake -B build-fuzz-asan -DPANTHOR_BUILD_FUZZER=ON -DPANTHOR_FUZZER_ASAN=ON
cmake --build build-fuzz-asan -j2 --target panthor_fuzzer test_fuzzer_worker_isolation
```

## Quick Start

```bash
# 1. Run worker crash/hang isolation + NVHC v2 round-trip self-test
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
    ./build/tools/fuzzer/test_fuzzer_worker_isolation

# 2. Run ISA-synthesized lockstep fuzzing (v2s + Lavapipe vs nterp)
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
    ./build/tools/fuzzer/panthor_fuzzer --mode=isa --cases=100 --workers=2 --out-dir=fuzzer_out

# 3. Convert legacy NVHC v1 corpus to indexed NVHC v2 and inspect spec coverage
./build/tools/fuzzer/panthor_fuzzer --mode=convert-v1 \
    --corpus=src/nterp/tests/fixtures/valhall_corpus_v10_v12.bin \
    --out=/tmp/corpus.nvh2
./build/tools/fuzzer/panthor_fuzzer --mode=corpus-info --corpus=/tmp/corpus.nvh2

# 4. Run translation + spirv-val robustness sweep over a corpus
./build/tools/fuzzer/panthor_fuzzer --mode=corpus \
    --corpus=src/nterp/tests/fixtures/valhall_corpus_v10_v12.bin \
    --workers=2 --out-dir=fuzzer_out
```

## Architecture Invariant

`tools/fuzzer/` links against `nterp` and `valhall2spirv`, never the reverse. Nothing in `src/vulkend/`, `src/nterp/`, or `valhall2spirv/` may include or depend on `tools/fuzzer/`.
