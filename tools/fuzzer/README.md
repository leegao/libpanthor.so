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

## Lane C: SPIR-V Differential Fuzzing & Shrinking (Milestone F3)

```bash
# 1. Run Lane C self-test (dual-ICD MATCH, SPV tap layer, V2S_BUG, spirv-reduce)
./build/tools/fuzzer/test_fuzzer_lane_c_e2e

# 2. Run 3-way E2E differential check on a single compute SPIR-V shader
./build/tools/fuzzer/panthor_fuzzer --mode=spv-e2e --spv=shader.spv --icd=both

# 3. Run mixed spirv-fuzz + spirv-opt + template campaign across PanVK & Arm DDK r54p3
python3 tools/fuzzer/py/spv_fuzz_driver.py --mode=mixed --cases=100 --icd=both --out-dir=lane_c_out

# 4. Shrink a divergent SPIR-V shader automatically with vendored spirv-reduce
python3 tools/fuzzer/py/shrink_failure.py --spv=fail.spv --out-dir=shrunk_out --verdict=V2S_BUG --icd=panvk

# 5. Harvest live Valhall shaders + validated SPIR-V donors from VK-CTS
python3 tools/fuzzer/py/harvest_vkcts_shaders.py --out-dir=/tmp/fuzz_tap --icd=both --timeout=6
python3 tools/fuzzer/py/harvest_corpus.py --tap-dir=panvk:/tmp/fuzz_tap/panvk \
    --tap-dir=ddk:/tmp/fuzz_tap/ddk_r54p3 --collect-spv-dir=/tmp/fuzz_tap/panvk/spv \
    --donor-dir=/tmp/spv_donors --fill-specs --out=/tmp/master_v2.nvh2
```

## Lane A Profiles A1–A5, Lane B Mutator, & Coverage-Guided Mode (Milestones F4 & F5)

```bash
# 1. Run pre-submit multi-lane smoke test (Lanes A+B+C + CoverageQueue)
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
    ./build/tools/fuzzer/test_panthor_fuzzer_smoke

# 2. Run all 5 ISA synthesizer profiles (A1 Int, A2 FP/FP16, A3 BDA/Atomics, A4 Subgroup/RT, A5 Graphics)
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
    ./build/tools/fuzzer/panthor_fuzzer --mode=isa --profile=all --cases=100 --workers=2

# 3. Run coverage-guided structure-aware mutation over an NVHC v2 corpus
./build/tools/fuzzer/panthor_fuzzer --mode=mutate --mutate-kind=structured --guided \
    --corpus=master_v2.nvh2 --cases=500 --workers=2 --no-exec

# 4. Run bitflip/garbage robustness fuzzing (0 crashes, 0 ErrInternal)
./build/tools/fuzzer/panthor_fuzzer --mode=mutate --mutate-kind=bitflip \
    --corpus=master_v2.nvh2 --cases=500 --workers=2 --no-exec

# 5. Run the 15 sweep-200 sample harnesses (5 compute, 5 vertex, 5 fragment) on PanVK & Arm DDK r54p3
python3 tools/fuzzer/samples/run_samples.py --icd=both --tap-dir=/tmp/samples_tap

# 6. Generate 210 parametric stress shaders & import external SPIR-V archives
python3 tools/fuzzer/py/corpus_generators/gen_glsl_templates.py --out-dir=/tmp/stress_spv
python3 tools/fuzzer/py/harvest_corpus.py --import-spv-dir=/tmp/stress_spv --archs=11 --out=/tmp/stress.nvh2
```
