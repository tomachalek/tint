# tint — build helpers. Run "make help" for the list of targets.

SHELL  := /bin/bash
GO     ?= go
BIN    ?= tint
PKGS   := ./...
# CPU-heavy tests/benchmarks: limit threads (see runs/night-train.sh for why)
THREADS ?= 12
# extra build tags, e.g. TAGS=nogui on a headless server (no X11/Wayland libraries)
TAGS   ?=
# CUDA 12.8+ is needed for Blackwell GPUs (RTX 50xx, sm_120); H100: CUDA_ARCH=sm_90
CUDA     ?= /usr/local/cuda-12.9
NVCC     ?= $(CUDA)/bin/nvcc
CUDA_ARCH ?= sm_120
# e.g. NVCCFLAGS="-ccbin g++-14" if the default gcc is too new for nvcc
NVCCFLAGS ?=
CUDALIB  := internal/gpu/libtintcuda.a
# where cgo finds the CUDA headers and libraries
CUDA_ENV := CGO_CFLAGS="-O2 -g -I$(CUDA)/include" CGO_LDFLAGS="-O2 -g -L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64"

.PHONY: all build cuda test-cuda bench-cuda generate check-generate test test-race test-slow bench vet fmt fmt-check clean help

all: build ## default: build the binary

build: ## build ./tint and ./tint-select
	$(GO) build -tags "$(TAGS)" -o $(BIN) ./cmd/tint
	$(GO) build -o tint-select ./cmd/tint-select

cuda: $(CUDALIB) ## build ./tint with NVIDIA GPU support (CUDA in $(CUDA)), and ./tint-select
	$(CUDA_ENV) $(GO) build -tags "cuda $(TAGS)" -o $(BIN) ./cmd/tint
	$(GO) build -o tint-select ./cmd/tint-select

$(CUDALIB): internal/gpu/kernels.cu internal/gpu/kernels.h
	$(NVCC) $(NVCCFLAGS) -O3 -arch=$(CUDA_ARCH) -Xcompiler -fPIC -lib -o $@ $<

test-cuda: $(CUDALIB) ## GPU code vs the CPU reference (kernels, training, RL)
	set -o pipefail; $(CUDA_ENV) $(GO) test -tags cuda -v ./internal/gpu ./internal/gpumodel ./internal/steer 2>&1 | grep -vE '^=== RUN'

bench-cuda: $(CUDALIB) ## matrix multiply: CPU vs GPU FP32 vs GPU TF32
	$(CUDA_ENV) $(GO) test -tags cuda -run '^$$' -bench . ./internal/gpu

generate: ## regenerate the AVX2 assembly (internal/kern) with avo
	$(GO) generate ./internal/kern

GENCHK := /tmp/tint-gencheck

check-generate: ## verify internal/kern assembly is up to date with the generator
	@mkdir -p $(GENCHK)
	@cd internal/kern && $(GO) run ./asmgen -out $(GENCHK)/kern_amd64.s -stubs $(GENCHK)/stubs_amd64.go
	@for f in kern_amd64.s stubs_amd64.go; do \
		diff -q <(tail -n +2 internal/kern/$$f) <(tail -n +2 $(GENCHK)/$$f) >/dev/null || \
			{ echo "internal/kern/$$f is stale: run make generate"; exit 1; }; \
	done; echo "internal/kern: generated assembly is up to date"

test: ## run all tests
	TINT_THREADS=$(THREADS) $(GO) test $(PKGS)

test-race: ## race detector on the concurrent packages
	TINT_THREADS=$(THREADS) $(GO) test -race ./internal/kern ./internal/model ./internal/steer ./internal/gui ./internal/server

test-slow: ## include slow tests (BPE speed on a large vocabulary)
	TINT_SLOW=1 TINT_THREADS=$(THREADS) $(GO) test $(PKGS)

bench: ## GEMM GFLOPS and training throughput
	$(GO) test -run '^$$' -bench . ./internal/kern
	$(GO) test -run '^$$' -bench TrainStepSmall ./internal/model

vet: ## go vet
	$(GO) vet $(PKGS)

fmt: ## gofmt all sources in place
	gofmt -w cmd internal

fmt-check: ## fail if anything is not gofmt-ed
	@out=$$(gofmt -l cmd internal); if [ -n "$$out" ]; then echo "not formatted:"; echo "$$out"; exit 1; fi

clean: ## remove the binary, the CUDA library and the test cache
	rm -f $(BIN) tint-select $(CUDALIB)
	$(GO) clean -testcache

help: ## show this help
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  %-15s %s\n", $$1, $$2}'
