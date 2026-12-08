# syntax=docker/dockerfile:1
# QEngine: one inference server image for Qwen3.8-27B, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, GLM-5.3-Flash,
# gpt-oss-120B and Inkling-2-Mini (tuned on 3x RTX 3090). The 27B, Flash-Next and GLM engines carry GPU code (SASS) for
# sm_86 (RTX 3000 series, tuned on the 3090), sm_89 (RTX 4000) and sm_120 (RTX 5000): see CUDA_ARCHS below; the DSV4,
# gpt-oss and Inkling engines sm_86.
# The model is NOT baked in: mount it and point QE_MODEL at it (default /app/models/Qwen3.8-27B-INT4; see
# docker-compose.yml and the README); the engine is picked from the model's config.json (DSV4: from the GGUF files).
#
#   docker build -t qengine .                       # with vision (torch, ~+4 GB)
#   docker build -t qengine --build-arg VISION=0 .  # text only, no torch
#   docker build -t qengine --build-arg CUDA_ARCHS=86 .  # RTX 3090 code only (faster build)
#
# Build parallelism: the three side engines (dsv4 / gpt-oss / inkling) are their OWN stages (build-dsv4,
# build-gptoss, build-inkling), each keyed on its own sources + the shared engdeps layer. BuildKit builds the
# independent stages concurrently, and an edit to one engine (or to the main src/flash tree) only rebuilds that
# stage — a flash.cu edit no longer re-runs the three engine build.sh scripts. See engdeps for the shared-dep
# contract: a new shared include must be added there or the engine stage fails loudly (missing header).

ARG CUDA_VERSION=13.1.1
ARG UBUNTU=ubuntu24.04

# ---------------------------------------------------------------- toolchain (shared base for every build stage)
# Toolchain + ccache. The engine build.sh scripts are NOT routed through ccache — see the engine stages' note.
# apt cache mounts (id=qengine-apt / qengine-apt-lists) are shared with the sysdeps stage, so the package lists
# and .deb archives survive layer invalidation across every stage — a rebuild after a source edit installs from
# the cache instead of re-downloading (fully offline once any networked build has populated them). apt-get update
# tolerates being offline (it keeps the cached lists); the mount keeps the lists out of the image layer anyway.
FROM nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS toolchain
RUN --mount=type=cache,target=/var/cache/apt/archives,id=qengine-apt \
    --mount=type=cache,target=/var/lib/apt/lists,id=qengine-apt-lists \
    apt-get update || echo "[warn] apt-get update failed (offline?); using cached lists" >&2; \
    apt-get install -y --no-install-recommends cmake ninja-build g++ ccache
ENV CCACHE_DIR=/root/.ccache CCACHE_MAXSIZE=12G CCACHE_BASEDIR=/src CCACHE_NOHASHDIR=1

# ---------------------------------------------------------------- build: libqengine.so / libqflash*.so / libqglm.so
FROM toolchain AS build
# 86 = RTX 3000 series (tuned on the 3090), 89 = RTX 4000 series (not tested by us, not tuned), 120 = RTX 5000 series
# (community-tested, not tuned). A source build without -DCMAKE_CUDA_ARCHITECTURES builds for the GPUs of its machine, plus sm_86.
ARG CUDA_ARCHS="86;89;120"
WORKDIR /src
COPY CMakeLists.txt ./
COPY src ./src
# [loop-probe] the Phase 0a bench + Phase 1 parity harness + the Phase 2 UVA read bench (the looped adapter's
# kernel measurement tools). They link loop_adapter + safetensors only; copied here so the build stage produces
# them (the rest of tests/ stays out — the CPU unit tests are not part of the image). Run after a restart with
# the GPU free; see tests/*.cu headers.
COPY tests/loop_kernels_bench.cu tests/loop_kernels_parity.cu tests/loop_qsa_uva_bench.cu tests/loop_lora_decomp_bench.cu ./tests/
# same flags as CMakeLists (Release) plus the GPU list above; g++-15 is not in Ubuntu 24.04, so the distro
# GCC 13 (supported by nvcc 13.1) is used. Keyed on the sources and CUDA_ARCHS only: a commit bump alone
# leaves this layer cached. The ccache mount makes re-edits incremental across builds instead of
# recompiling every object from scratch.
RUN --mount=type=cache,target=/root/.ccache,id=qengine-ccache,sharing=locked \
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}" \
      -DCMAKE_C_COMPILER_LAUNCHER=ccache \
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
    && cmake --build build
# Stamp the build id after compiling: the build context has no .git, so CMakeLists' git fallback
# cannot run here; reconfigure with QE_GIT_HASH (--build-arg REVISION=$(git rev-parse HEAD)) and
# rebuild — only the id translation unit changes and the libraries relink, so this step takes
# seconds and leaves the compile layer above cached across commits. It sits before the GLM copy
# so libqglm.so is stamped before it is copied out.
ARG REVISION=unknown
RUN cmake -S . -B build "-DQE_GIT_HASH=${REVISION}" \
    && cmake --build build
# GLM-5.3-Flash engine (libqglm.so): the CMake build above makes it when the source tree has src/glm (portable CPU
# lane, no -march: AVX-512 and AVX2 kernels picked at start); the library lands in /src/glmout (empty otherwise), with
# the two data files it reads from <lib root>/tools/glm (/app/build/libqglm.so -> /app/tools/glm) next to it
RUN --mount=type=bind,source=.,target=/ctx mkdir -p /src/glmout/build /src/glmout/tools/glm \
    && if [ -f /src/build/libqglm.so ]; then \
         cp /src/build/libqglm.so /src/glmout/build/ \
         && for f in draft_vocab_49k.i32 expert_prior_gen.f32; do \
              if [ -f /ctx/tools/glm/$f ]; then cp /ctx/tools/glm/$f /src/glmout/tools/glm/; \
              else echo "warning: tools/glm/$f missing (the GLM engine runs without it)" >&2; fi; \
            done; \
       fi
# its fixed expert ranking (data/dsv4/expert_profile_maya_s.txt, read by server/dsv4_engine.py) when the tree has it
RUN --mount=type=bind,source=.,target=/ctx mkdir -p /src/dsv4data \
    && if [ -d /ctx/data/dsv4 ]; then cp -r /ctx/data/dsv4 /src/dsv4data/; fi

# ---------------------------------------------------------------- engdeps: shared sources the side engines reach
# Everything the three engine build.sh scripts compile or include OUTSIDE their own directory, traced transitively:
#   dsv4  -> ../safetensors.cpp/.h, ../json.h, ../steer.h (-> env.h), ../kernels/sample.cu/.cuh (-> ../common.h -> env.h,
#            spec.cuh -> ../common.h)
#   inkling -> ../pool_order.h (via ink_capi.h)
#   gptoss -> (self-contained, but shares the same deps set for simplicity)
# CONTRACT: a new shared include used by any engine must be added HERE or that engine stage fails loudly with a
# missing header. Over-inclusion is safe (only costs a rebuild when a shared dep genuinely changes); the whole
# kernels/ dir is copied because sample.cu and its neighbours are linked by more than one engine.
# Traced closure (2026-12-08, build4 round 1): dsv4 compiles ../safetensors.cpp + ../kernels/sample.cu;
# sample.cu pulls ../idle_probe.cuh transitively, and the kernels/ headers pull ../gpu_guard.h + ../qe_log.h
# (gpu_guard.h -> env.h, already listed). The three headers added in round 2 close the traced closure.
FROM toolchain AS engdeps
WORKDIR /src
COPY src/kernels ./src/kernels
COPY src/common.h src/env.h src/json.h src/safetensors.h src/safetensors.cpp src/steer.h src/pool_order.h \
     src/idle_probe.cuh src/gpu_guard.h src/qe_log.h ./src/

# ---------------------------------------------------------------- build-dsv4 (parallel stage; own cache key)
# DeepSeek-V4.1-Flash engine (libqdsv4.so; src/dsv4/build.sh, distro GCC 13, sm_86 code).
# NOT ccache-cached on purpose: build.sh compiles the same .cu twice, once without -fPIC and once with
# -Xcompiler -O3,-fPIC (the PIC server library), and ccache 4.9's nvcc mode does not put -Xcompiler flags in
# the cache key — verified: the -fPIC compile hits the non-PIC entry and the link fails (dsv4) or would silently
# ship non-PIC objects (gptoss, inkling). Being its own stage, it rebuilds only when src/dsv4 or engdeps changes.
FROM engdeps AS build-dsv4
COPY src/dsv4 ./src/dsv4
RUN mkdir -p /src/dsv4out \
    && CXX=g++ OUT=/src/build_dsv4 bash src/dsv4/build.sh \
    && cp /src/build_dsv4/libqdsv4.so /src/dsv4out/

# ---------------------------------------------------------------- build-gptoss (parallel stage; own cache key)
# gpt-oss-120B engine (libqgptoss.so; src/gptoss/build.sh with the distro GCC 13, sm_86 code only)
FROM engdeps AS build-gptoss
COPY src/gptoss ./src/gptoss
RUN mkdir -p /src/gptossout \
    && CXX=g++ OUT=/src/build_gptoss bash src/gptoss/build.sh \
    && cp /src/build_gptoss/libqgptoss.so /src/gptossout/

# ---------------------------------------------------------------- build-inkling (parallel stage; own cache key)
# Inkling-2-Mini engine (libqinkling.so; src/inkling/build.sh with the distro GCC 13, sm_86 code only)
FROM engdeps AS build-inkling
COPY src/inkling ./src/inkling
RUN mkdir -p /src/inklingout \
    && CXX=g++ OUT=/src/build_inkling bash src/inkling/build.sh \
    && cp /src/build_inkling/libqinkling.so /src/inklingout/

# ---------------------------------------------------------------- runtime
# base = CUDA runtime (libcudart) only; libcuda comes from the host driver (nvidia-container-toolkit)
# ----------------------------------------------------------------------------- sysdeps
# Every OS-level dependency (apt, the python venv, pip packages, libcublas) lives in this stage,
# which copies NOTHING from `build`. A src/engine edit recompiles `build` and changes the runtime
# stage's library COPYs, but never invalidates these layers — they stay cached, so a rebuild needs
# no network. libcublas used to be gated on `if [ -f build_dsv4/... ]` (build output); that coupled
# the system dep to the engine compile and is why a src edit re-ran apt. It is now gated on a
# caller-declared build-arg (WITH_CUBLAS, default 1) instead.
FROM nvidia/cuda:${CUDA_VERSION}-base-${UBUNTU} AS sysdeps
ARG VISION=1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130
ARG WITH_CUBLAS=1
RUN --mount=type=cache,target=/var/cache/apt/archives,id=qengine-apt \
    --mount=type=cache,target=/var/lib/apt/lists,id=qengine-apt-lists \
    apt-get update || echo "[warn] apt-get update failed (offline?); using cached lists" >&2; \
    apt-get install -y --no-install-recommends python3 python3-venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN python3 -m venv /opt/venv
COPY requirements.txt /tmp/requirements.txt
# server deps first (small), then the vision-only packages in their own layer
# pip cache mount (id=qengine-pip): PIP_NO_CACHE_DIR is unset for these installs so pip writes its wheel/http
# cache into the mount; a rebuild reuses it instead of re-downloading torch & friends.
RUN --mount=type=cache,target=/root/.cache/pip,id=qengine-pip \
    grep -vE '^(torch|pillow|safetensors)==' /tmp/requirements.txt > /tmp/req-core.txt \
    && env -u PIP_NO_CACHE_DIR pip install -r /tmp/req-core.txt
RUN --mount=type=cache,target=/root/.cache/pip,id=qengine-pip \
    if [ "$VISION" = "1" ]; then \
      env -u PIP_NO_CACHE_DIR pip install --index-url "$TORCH_INDEX" $(grep -E '^torch==' /tmp/requirements.txt | sed 's/ *#.*//') \
      && env -u PIP_NO_CACHE_DIR pip install $(grep -E '^(pillow|safetensors)==' /tmp/requirements.txt | sed 's/ *#.*//'); \
    fi
# libcublas: the DSV4 / gpt-oss / GLM / Inkling engines link cuBLAS / cuBLASLt, which the base image
# lacks. Gated on WITH_CUBLAS (caller-declared), NOT on build output — that decoupling is the whole
# point of this stage. Pass --build-arg WITH_CUBLAS=0 for a build with no cuBLAS-linked engines.
RUN --mount=type=cache,target=/var/cache/apt/archives,id=qengine-apt \
    --mount=type=cache,target=/var/lib/apt/lists,id=qengine-apt-lists \
    if [ "$WITH_CUBLAS" = "1" ]; then \
      apt-get update || echo "[warn] apt-get update failed (offline?); using cached lists" >&2; \
      apt-get install -y --no-install-recommends \
        "libcublas-$(echo "$CUDA_VERSION" | cut -d. -f1-2 | tr . -)"; \
    fi

# ----------------------------------------------------------------------------- runtime
# FROM sysdeps: all system deps are already installed and cached. This stage only adds the compiled
# engine libraries, the server code and the entrypoint. A src/engine edit recompiles `build` and
# changes the COPY --from=build layers below, but sysdeps (apt/pip/libcublas) is untouched → cached →
# offline rebuild. `COPY server` is last: a server-only edit invalidates just that one layer.
# The three side engines come from their own parallel stages (build-dsv4 / build-gptoss / build-inkling).
FROM sysdeps AS runtime

WORKDIR /app
# NOTE: `COPY server` is deliberately NOT here. server/ is the volatile layer (edited far more often than the
# engine or deps); it is copied LAST (see below the entrypoint) so an edit invalidates only that one COPY and
# never the apt/pip/library layers above. It used to sit here, right above the libcublas apt RUN, so every
# server edit re-ran apt-get and needed the network — the bug this reorder fixes.
COPY --from=build /src/build/libqengine.so ./build/libqengine.so
# Qwen3.8-Flash-Next engine: picked by the server when QE_MODEL points to a Flash-Next directory
COPY --from=build /src/build/libqflash.so ./build/libqflash.so
# Qwen4-35B-A3B engine (the Flash-Next sources compiled with its dims): picked when QE_MODEL points to a Qwen4 directory
COPY --from=build /src/build/libqflash_q35.so ./build/libqflash_q35.so
# next-token KL against the BF16 reference set (`docker run ... qengine kl --ref /ref --work /work`, README "Quality")
COPY --from=build /src/build/flash_run ./build/flash_run
# [loop-probe] the Phase 0a bench + Phase 1 parity harness (run with the GPU free after a restart; the adapter file
# comes from the /models mount). Built from the tests/*.cu copied into the build stage above.
COPY --from=build /src/build/loop_kernels_bench ./build/loop_kernels_bench
COPY --from=build /src/build/loop_kernels_parity ./build/loop_kernels_parity
COPY --from=build /src/build/loop_qsa_uva_bench ./build/loop_qsa_uva_bench
COPY --from=build /src/build/loop_lora_decomp_bench ./build/loop_lora_decomp_bench
COPY tools/flash_kl_ref.py ./tools/flash_kl_ref.py
COPY LICENSE ./
# the release version and the engine's build hash, shown in /api/stats (qetop, web dashboard) and the start-up log
COPY VERSION ./
COPY --from=build /src/build/qe_build.txt ./build/qe_build.txt
# DeepSeek-V4.1-Flash engine (server default path build_dsv4/libqdsv4.so); it links cuBLAS / cuBLASLt
# (libcublas itself is installed in the sysdeps stage above — decoupled from this layer)
COPY --from=build-dsv4 /src/dsv4out/ ./build_dsv4/
COPY --from=build /src/dsv4data/ ./data/
# gpt-oss-120B engine (server default path build_gptoss/libqgptoss.so); it links cuBLAS too
COPY --from=build-gptoss /src/gptossout/ ./build_gptoss/
# GLM-5.3-Flash engine (server default path build/libqglm.so) and its data files (tools/glm/); it links cuBLAS too
COPY --from=build /src/glmout/ ./
# Inkling-2-Mini engine (server default path build_srv/libqinkling.so); it links cuBLAS too
COPY --from=build-inkling /src/inklingout/ ./build_srv/
# the build hash next to every engine library (server/app.py reads qe_build.txt beside the loaded library; without it
# the DSV4 / gpt-oss / Inkling start-up line and /api/stats said 'build unknown')
RUN for d in build_dsv4 build_gptoss build_srv; do [ -d "$d" ] && cp build/qe_build.txt "$d/"; done; true
# included activation-steering vectors (refusal_projection, Flash-Next only); loaded only with QE_STEERING != 0 (vectors/README.md)
COPY vectors ./vectors

# Entry point: server/run.sh with the container defaults (listen on 0.0.0.0).
# GPU ids as seen in the container (with --gpus all: the host ids): QE_DEVICES if set, else QE_GPUS, else every GPU in
# the container (run.sh's default; Inkling-2-Mini: else 0, one card; tensor parallelism needs GPU P2P, so it runs on
# several cards only when asked); run.sh sets CUDA_VISIBLE_DEVICES from it and passes --devices 0..n-1 (n != 3:
# warning, less tested).
COPY docker/qengine-entrypoint /usr/local/bin/qengine-entrypoint
RUN chmod +x /usr/local/bin/qengine-entrypoint

# server/ LAST: the volatile layer. An edit here invalidates only this COPY — every apt/pip/library layer above
# is already cached, so a server-only rebuild needs no network. (See the note at WORKDIR /app.)
COPY server ./server

# gemm tune table, KV split and stats live in ~/.cache/qengine (keep it in a volume: the
# first start without it tunes the GEMMs, which takes a while)
ENV HOME=/root
VOLUME ["/root/.cache/qengine"]
EXPOSE 8080 9393
ENTRYPOINT ["/usr/local/bin/qengine-entrypoint"]

# OCI metadata: docker build --build-arg REVISION=$(git rev-parse HEAD) --build-arg VERSION=1.1 .
ARG REVISION=unknown
ARG VERSION=dev
LABEL org.opencontainers.image.source="https://github.com/bpx03/QEngine" \
      org.opencontainers.image.description="QEngine: Qwen3.8-27B, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, GLM-5.3-Flash, gpt-oss-120B and Inkling-2-Mini inference server for RTX 3090 (sm_86; sm_89 and sm_120 built in for the Qwen and GLM engines, not tuned), OpenAI/Anthropic-compatible API; models not included" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.version="${VERSION}"