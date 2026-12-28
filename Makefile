# SPDX-License-Identifier: Apache-2.0 OR MIT
# libtpu-rs cross-platform build, WebAssembly/WebGPU, C11/C++20, Python wheel, and verification Makefile.
# Node.js / TypeScript tooling is natively handled by libscript.

CARGO_BIN_DIR := $(or $(CARGO_HOME),$(HOME)/.cargo)/bin
export PATH := $(CARGO_BIN_DIR):$(PATH):/usr/local/bin:/opt/homebrew/bin:/Library/Frameworks/Python.framework/Versions/3.9/bin
export CARGO_TARGET_DIR ?= $(CURDIR)/target

PYTHON ?= python3
PORT ?= 8080
DEPLOY_DIR ?= ../offscale.github.io/libtpu-rs

UNAME_S := $(shell uname -s 2>/dev/null || echo Unknown)
UNAME_M := $(shell uname -m 2>/dev/null || echo x86_64)
ifeq ($(UNAME_M),arm64)
  MANYLINUX_ARCH ?= aarch64
  MANYLINUX_TARGET ?= aarch64-unknown-linux-gnu
else ifeq ($(UNAME_M),aarch64)
  MANYLINUX_ARCH ?= aarch64
  MANYLINUX_TARGET ?= aarch64-unknown-linux-gnu
else
  MANYLINUX_ARCH ?= x86_64
  MANYLINUX_TARGET ?= x86_64-unknown-linux-gnu
endif
MANYLINUX_IMAGE ?= quay.io/pypa/manylinux_2_28_$(MANYLINUX_ARCH)

.DEFAULT_GOAL := help

.PHONY: help all install_deps \
	build_wasm_local build_wasi_local build_cpp_local build_local build \
	build_production build_wheel build_wheel_docker \
	build_production_docs docs \
	serve_local deploy_web_playground \
	test_rust test_python test_cpp test_cpp_asan test_local test e2e_local \
	fmt fmt_check lint typecheck abi proto_sync benchmarks benchmarks_local \
	coverage shields check check_full clean clean_all

all: help

help:
	@echo "libtpu-rs Makefile targets:"
	@echo "  install_deps           Install wasm32 rustup targets, Python editable dev deps, and git hooks"
	@echo "  build_wasm_local       Build release libtpu-web (+simd128), .wasm.br, and web_playground assets"
	@echo "  build_wasi_local       Build release wasm32-wasip1 (+simd128) smoke executable"
	@echo "  build_cpp_local        Build debug libtpu-c-api and C11/C++20 CMake SDK (cpp/build)"
	@echo "  build_local            Build full 17-crate Rust workspace, C11/C++20 SDK, and WebAssembly bundle"
	@echo "  build                  Alias for build_local"
	@echo "  build_production       Build stripped release workspace, C11/C++20 Release SDK, WASM, and wheel"
	@echo "  build_wheel            Build and budget-verify bundled drop-in Python wheel into dist/"
	@echo "  build_wheel_docker     Build and auditwheel-repair Linux manylinux_2_28 wheel in Docker"
	@echo "  docs                   Build strict Rustdoc + Doxygen docs and symlink docs/html"
	@echo "  build_production_docs  Verify 100% doc coverage, build docs, and build WebAssembly bundle"
	@echo "  serve_local            Build WebAssembly assets and serve examples/web_playground on PORT=$(PORT)"
	@echo "  deploy_web_playground  Build and copy WebGPU playground static bundle to $(DEPLOY_DIR)"
	@echo "  test_rust              Run cargo test across all 17 workspace crates and targets"
	@echo "  test_python            Run pytest across python/tests (with 100% branch coverage gate)"
	@echo "  test_cpp               Build and run C11 & C++20 CTest suites"
	@echo "  test_cpp_asan          Build and run C11 & C++20 CTest suites under ASan + UBSan"
	@echo "  test_local             Run all local Rust, Python, and C11/C++20 test suites"
	@echo "  test                   Alias for test_local"
	@echo "  e2e_local              Build WASM, run PJRT v0.119 showcase, and run SIMD ISA / bug-catcher smoke"
	@echo "  fmt                    Format Rust (cargo fmt), Python (ruff format), and C/C++ (clang-format)"
	@echo "  fmt_check              Check Rust, Python, and C/C++ formatting without modifying files"
	@echo "  lint                   Run clippy, wasm32 gates, rustdoc, ruff, mypy --strict, and doxygen"
	@echo "  typecheck              Run mypy --strict and TypeScript strict check on web_playground"
	@echo "  abi                    Verify 100% binary C ABI parity (PJRT v0.119, 18 extensions, 75 .dynsym)"
	@echo "  proto_sync             Verify 1:1 bidirectional parity across all 741 .proto schemas"
	@echo "  benchmarks             Verify BENCHMARKS.md table/JSON manifest parity and budgets"
	@echo "  benchmarks_local       Run local benchmarks and refresh BENCHMARKS.md"
	@echo "  coverage               Verify 100% Rust, Python, and C/C++ doc & test coverage and shields"
	@echo "  shields                Alias for coverage"
	@echo "  check                  Run unified 8-stage pre-commit verification pipeline (--check)"
	@echo "  check_full             Run unified 8-stage pre-commit verification pipeline cold (--no-cache)"
	@echo "  clean                  Remove CMake, wheel, doc symlink, and web playground build outputs"
	@echo "  clean_all              Run clean and cargo clean"

install_deps:
	rustup target add wasm32-unknown-unknown wasm32-wasip1 wasm32-wasip2
	$(PYTHON) -m pip install --no-build-isolation -e ".[dev]"
	@if command -v pre-commit >/dev/null 2>&1; then pre-commit install; fi

build_wasm_local:
	CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="-C target-feature=+simd128" \
		cargo build --release --target wasm32-unknown-unknown -p libtpu-web
	PYTHONPATH=python:. $(PYTHON) -c 'import os, pathlib, scripts._pre_commit_wasm as w; td = pathlib.Path(os.environ["CARGO_TARGET_DIR"]); raw, br = w.verify_wasm_brotli_budget(w.resolve_release_web_wasm_path(td)); print(f"Verified libtpu_web.wasm ({raw:,} B) -> libtpu_web.wasm.br ({br:,} B)")'
	@if command -v wasm-pack >/dev/null 2>&1; then \
		CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="-C target-feature=+simd128" \
			wasm-pack build crates/libtpu-web --target web --release --out-dir ../../examples/web_playground/pkg; \
	elif command -v wasm-bindgen >/dev/null 2>&1; then \
		wasm-bindgen --target web --out-dir examples/web_playground/pkg \
			"$(CARGO_TARGET_DIR)/wasm32-unknown-unknown/release/libtpu_web.wasm"; \
	fi
	@if command -v tsc >/dev/null 2>&1; then \
		tsc --project examples/web_playground/tsconfig.json --noEmit false; \
	fi

build_wasi_local:
	CARGO_TARGET_WASM32_WASIP1_RUSTFLAGS="-C target-feature=+simd128" \
		cargo build --release --target wasm32-wasip1 -p libtpu-core --example wasi_simd128_smoke

build_cpp_local:
	cargo build -p libtpu-c-api
	cmake -B cpp/build -S cpp -DENABLE_COVERAGE=ON
	cmake --build cpp/build

build_local:
	$(PYTHON) scripts/pre_commit.py build --check
	$(MAKE) build_wasm_local

build: build_local

build_wheel:
	cargo build --release -p libtpu-c-api -p libtpu-py
	@if [ "$(UNAME_S)" = "Darwin" ]; then \
		cp "$(CARGO_TARGET_DIR)/release/libtpu.dylib" python/libtpu/libtpu.dylib; \
	elif [ -f "$(CARGO_TARGET_DIR)/release/libtpu.so" ]; then \
		cp "$(CARGO_TARGET_DIR)/release/libtpu.so" python/libtpu/libtpu.so; \
	elif [ -f "$(CARGO_TARGET_DIR)/release/tpu.dll" ]; then \
		cp "$(CARGO_TARGET_DIR)/release/tpu.dll" python/libtpu/tpu.dll; \
	fi
	mkdir -p dist
	rm -f dist/libtpu-*.whl
	$(PYTHON) -m pip wheel . --no-deps --no-build-isolation -w dist
	PYTHONPATH=python:. $(PYTHON) -c 'import pathlib, scripts.maturin_backend as mb; whls = sorted(pathlib.Path("dist").glob("libtpu-*.whl")); assert whls, "No wheel built in dist/"; [print(w.name, mb.verify_built_wheel_release_budgets(w)) for w in whls]'

build_wheel_docker:
	docker run --rm -v "$(CURDIR):/io" -w /io "$(MANYLINUX_IMAGE)" bash -lc '\
		set -euo pipefail; \
		if ! command -v cargo >/dev/null 2>&1; then \
			curl https://sh.rustup.rs -sSf | sh -s -- -y --default-toolchain stable --profile minimal; \
			source "$$HOME/.cargo/env"; \
		fi; \
		cargo build --release --workspace --target $(MANYLINUX_TARGET); \
		cp "target/$(MANYLINUX_TARGET)/release/libtpu.so" "python/libtpu/libtpu.so"; \
		/opt/python/cp312-cp312/bin/python -m pip install --upgrade pip build wheel maturin auditwheel; \
		LIBTPU_WHEEL_COMPATIBILITY=manylinux_2_28 /opt/python/cp312-cp312/bin/python -m build --wheel --no-isolation --outdir dist/raw-wheels; \
		mkdir -p dist/artifacts; \
		for whl in dist/raw-wheels/*.whl; do \
			/opt/python/cp312-cp312/bin/auditwheel repair --plat "manylinux_2_28_$(MANYLINUX_ARCH)" -w dist/artifacts "$$whl"; \
		done; \
		for rep in dist/artifacts/*.whl; do \
			/opt/python/cp312-cp312/bin/python -c "import pathlib, scripts.maturin_backend as mb; mb.inject_dropin_binaries_into_wheel(pathlib.Path(\"$$rep\"), pathlib.Path(\".\")); print(mb.verify_built_wheel_release_budgets(pathlib.Path(\"$$rep\")))"; \
		done'

build_production:
	cargo build --release --workspace
	cmake -B cpp/build -S cpp \
		-DCMAKE_BUILD_TYPE=Release \
		-DENABLE_COVERAGE=OFF \
		-DLIBTPU_RUST_STATICLIB="$(CARGO_TARGET_DIR)/release/libtpu.a"
	cmake --build cpp/build --config Release
	$(MAKE) build_wasm_local
	$(MAKE) build_wheel

docs:
	RUSTDOCFLAGS="-D warnings -D missing_docs -D rustdoc::broken_intra_doc_links" \
		cargo doc --workspace --no-deps --document-private-items
	@if command -v doxygen >/dev/null 2>&1; then \
		mkdir -p cpp/build/doxygen; \
		doxygen cpp/Doxyfile; \
	fi
	@printf '%s\n' \
		'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=libtpu_core/index.html"><title>libtpu-rs Documentation</title></head><body><h1>libtpu-rs Workspace Documentation</h1><ul><li><a href="libtpu_core/index.html">libtpu-core</a></li><li><a href="tpu/index.html">libtpu-c-api</a></li><li><a href="libtpu_py/index.html">libtpu-py</a></li><li><a href="libtpu_wgpu/index.html">libtpu-wgpu</a></li><li><a href="libtpu_web/index.html">libtpu-web</a></li><li><a href="libtpu_compiler/index.html">libtpu-compiler</a></li><li><a href="libtpu_hal/index.html">libtpu-hal</a></li><li><a href="libtpu_distributed/index.html">libtpu-distributed</a></li><li><a href="libtpu_elf/index.html">libtpu-elf</a></li><li><a href="libtpu_proto/index.html">libtpu-proto</a></li><li><a href="libtpu_types/index.html">libtpu-types</a></li></ul></body></html>' \
		> "$(CARGO_TARGET_DIR)/doc/index.html"
	mkdir -p docs
	rm -f docs/html
	ln -sfn "$(CARGO_TARGET_DIR)/doc" docs/html

build_production_docs: docs build_wasm_local
	PYTHONPATH=python:. $(PYTHON) -c 'import pathlib, scripts.pre_commit as pc; pct = pc.calculate_doc_coverage(pathlib.Path(".").resolve()); assert pct == 100.0, f"Doc coverage below 100%: {pct:.2f}%"'

serve_local: build_wasm_local
	$(PYTHON) -m http.server $(PORT) --directory examples/web_playground

deploy_web_playground: build_wasm_local
	@echo "Deploying WebGPU playground to $(DEPLOY_DIR)..."
	mkdir -p "$(DEPLOY_DIR)"
	rm -rf "$(DEPLOY_DIR)"/*
	cp examples/web_playground/index.html "$(DEPLOY_DIR)/"
	@if [ -f examples/web_playground/app.js ]; then cp examples/web_playground/app.js "$(DEPLOY_DIR)/"; fi
	@if [ -d examples/web_playground/pkg ]; then cp -r examples/web_playground/pkg "$(DEPLOY_DIR)/pkg"; fi

test_rust:
	cargo test --workspace --all-targets

test_python:
	PYTHONPATH=python:. $(PYTHON) -c 'import pathlib, scripts.pre_commit as pc; pc._run_pytest_with_coverage(pathlib.Path(".").resolve())'

test_cpp: build_cpp_local
	ctest --test-dir cpp/build --output-on-failure

test_cpp_asan:
	cargo build -p libtpu-c-api
	cmake -B cpp/build-asan -S cpp -DENABLE_COVERAGE=OFF -DENABLE_SANITIZERS=ON
	cmake --build cpp/build-asan
	@if [ "$(UNAME_S)" = "Linux" ]; then \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
			ctest --test-dir cpp/build-asan --output-on-failure; \
	else \
		ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
			ctest --test-dir cpp/build-asan --output-on-failure; \
	fi
	rm -rf cpp/build-asan

test_local:
	$(PYTHON) scripts/pre_commit.py test --check

test: test_local

e2e_local: build_wasm_local
	cargo build --release -p libtpu-c-api
	cargo run -p libtpu-c-api --example pjrt_v0119_showcase
	PYTHONPATH=python:. $(PYTHON) -m libtpu --info
	PYTHONPATH=python:. $(PYTHON) scripts/virtual_tpu_cpu_benchmarks.py --isa-scaling --verify-bug-catchers --quick --iterations=3 --output=simd_smoke.json
	rm -f simd_smoke.json

fmt:
	$(PYTHON) scripts/pre_commit.py fmt

fmt_check:
	$(PYTHON) scripts/pre_commit.py fmt --check

lint:
	$(PYTHON) scripts/pre_commit.py clippy --check

typecheck:
	PYTHONPATH=python:. $(PYTHON) -c 'import pathlib, scripts.pre_commit as pc; pc._run_python_static_linters(pathlib.Path(".").resolve())'
	@if command -v tsc >/dev/null 2>&1; then \
		tsc --project examples/web_playground/tsconfig.json --noEmit; \
	fi

abi:
	$(PYTHON) scripts/pre_commit.py abi --check

proto_sync:
	$(PYTHON) scripts/pre_commit.py proto-sync --check

benchmarks:
	$(PYTHON) scripts/pre_commit.py benchmarks --check

benchmarks_local:
	$(PYTHON) scripts/update_benchmarks.py --run-local

coverage:
	$(PYTHON) scripts/pre_commit.py shields --check

shields: coverage

check:
	$(PYTHON) scripts/pre_commit.py all --check

check_full:
	$(PYTHON) scripts/pre_commit.py all --check --no-cache

clean:
	rm -rf cpp/build cpp/build-asan dist dist/raw-wheels dist/artifacts \
		examples/web_playground/pkg examples/web_playground/app.js \
		simd_info.json simd_smoke.json
	rm -f docs/html python/libtpu/libtpu.so python/libtpu/libtpu.dylib python/libtpu/tpu.dll

clean_all: clean
	cargo clean
