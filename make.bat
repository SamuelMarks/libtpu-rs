@echo off
REM SPDX-License-Identifier: Apache-2.0 OR MIT
REM libtpu-rs Windows Batch command runner (1:1 target parity with Makefile).
REM Node.js / TypeScript tooling is natively handled by libscript.

SETLOCAL

IF NOT "%CARGO_HOME%"=="" (
    IF EXIST "%CARGO_HOME%\bin" SET "PATH=%CARGO_HOME%\bin;%PATH%"
) ELSE IF EXIST "%USERPROFILE%\.cargo\bin" (
    SET "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
)

IF "%CARGO_TARGET_DIR%"=="" SET "CARGO_TARGET_DIR=%CD%\target"
IF "%PYTHON%"=="" SET "PYTHON=python"
IF "%PORT%"=="" SET "PORT=8080"
IF "%DEPLOY_DIR%"=="" SET "DEPLOY_DIR=..\offscale.github.io\libtpu-rs"
IF "%MANYLINUX_ARCH%"=="" SET "MANYLINUX_ARCH=x86_64"
IF "%MANYLINUX_TARGET%"=="" SET "MANYLINUX_TARGET=x86_64-unknown-linux-gnu"
IF "%MANYLINUX_IMAGE%"=="" SET "MANYLINUX_IMAGE=quay.io/pypa/manylinux_2_28_%MANYLINUX_ARCH%"

IF "%1"=="" GOTO help
IF "%1"=="help" GOTO help
IF "%1"=="all" GOTO help
IF "%1"=="install_deps" GOTO install_deps
IF "%1"=="build_wasm_local" GOTO build_wasm_local
IF "%1"=="build_wasi_local" GOTO build_wasi_local
IF "%1"=="build_cpp_local" GOTO build_cpp_local
IF "%1"=="build_local" GOTO build_local
IF "%1"=="build" GOTO build
IF "%1"=="build_production" GOTO build_production
IF "%1"=="build_wheel" GOTO build_wheel
IF "%1"=="build_wheel_docker" GOTO build_wheel_docker
IF "%1"=="build_production_docs" GOTO build_production_docs
IF "%1"=="docs" GOTO docs
IF "%1"=="serve_local" GOTO serve_local
IF "%1"=="deploy_web_playground" GOTO deploy_web_playground
IF "%1"=="test_rust" GOTO test_rust
IF "%1"=="test_python" GOTO test_python
IF "%1"=="test_cpp" GOTO test_cpp
IF "%1"=="test_cpp_asan" GOTO test_cpp_asan
IF "%1"=="test_local" GOTO test_local
IF "%1"=="test" GOTO test
IF "%1"=="e2e_local" GOTO e2e_local
IF "%1"=="fmt" GOTO fmt
IF "%1"=="fmt_check" GOTO fmt_check
IF "%1"=="lint" GOTO lint
IF "%1"=="typecheck" GOTO typecheck
IF "%1"=="abi" GOTO abi
IF "%1"=="proto_sync" GOTO proto_sync
IF "%1"=="benchmarks" GOTO benchmarks
IF "%1"=="benchmarks_local" GOTO benchmarks_local
IF "%1"=="coverage" GOTO coverage
IF "%1"=="shields" GOTO shields
IF "%1"=="check" GOTO check
IF "%1"=="check_full" GOTO check_full
IF "%1"=="clean" GOTO clean
IF "%1"=="clean_all" GOTO clean_all
echo Unknown target: %1
EXIT /B 1

:help
echo libtpu-rs make.bat targets:
echo   install_deps           Install wasm32 rustup targets, Python editable dev deps, and git hooks
echo   build_wasm_local       Build release libtpu-web (+simd128), .wasm.br, and web_playground assets
echo   build_wasi_local       Build release wasm32-wasip1 (+simd128) smoke executable
echo   build_cpp_local        Build debug libtpu-c-api and C11/C++20 CMake SDK (cpp\build)
echo   build_local            Build full 17-crate Rust workspace, C11/C++20 SDK, and WebAssembly bundle
echo   build                  Alias for build_local
echo   build_production       Build stripped release workspace, C11/C++20 Release SDK, WASM, and wheel
echo   build_wheel            Build and budget-verify bundled drop-in Python wheel into dist\
echo   build_wheel_docker     Build and auditwheel-repair Linux manylinux_2_28 wheel in Docker
echo   docs                   Build strict Rustdoc + Doxygen docs and create docs\html junction
echo   build_production_docs  Verify 100%% doc coverage, build docs, and build WebAssembly bundle
echo   serve_local            Build WebAssembly assets and serve examples\web_playground on PORT=%PORT%
echo   deploy_web_playground  Build and copy WebGPU playground static bundle to %DEPLOY_DIR%
echo   test_rust              Run cargo test across all 17 workspace crates and targets
echo   test_python            Run pytest across python\tests (with 100%% branch coverage gate)
echo   test_cpp               Build and run C11 and C++20 CTest suites
echo   test_cpp_asan          Build and run C11 and C++20 CTest suites under ASan + UBSan
echo   test_local             Run all local Rust, Python, and C11/C++20 test suites
echo   test                   Alias for test_local
echo   e2e_local              Build WASM, run PJRT v0.119 showcase, and run SIMD ISA / bug-catcher smoke
echo   fmt                    Format Rust (cargo fmt), Python (ruff format), and C/C++ (clang-format)
echo   fmt_check              Check Rust, Python, and C/C++ formatting without modifying files
echo   lint                   Run clippy, wasm32 gates, rustdoc, ruff, mypy --strict, and doxygen
echo   typecheck              Run mypy --strict and TypeScript strict check on web_playground
echo   abi                    Verify 100%% binary C ABI parity (PJRT v0.119, 18 extensions, 75 .dynsym)
echo   proto_sync             Verify 1:1 bidirectional parity across all 741 .proto schemas
echo   benchmarks             Verify BENCHMARKS.md table/JSON manifest parity and budgets
echo   benchmarks_local       Run local benchmarks and refresh BENCHMARKS.md
echo   coverage               Verify 100%% Rust, Python, and C/C++ doc and test coverage and shields
echo   shields                Alias for coverage
echo   check                  Run unified 8-stage pre-commit verification pipeline (--check)
echo   check_full             Run unified 8-stage pre-commit verification pipeline cold (--no-cache)
echo   clean                  Remove CMake, wheel, doc junction, and web playground build outputs
echo   clean_all              Run clean and cargo clean
GOTO :EOF

:install_deps
rustup target add wasm32-unknown-unknown wasm32-wasip1 wasm32-wasip2
IF ERRORLEVEL 1 EXIT /B 1
"%PYTHON%" -m pip install --no-build-isolation -e ".[dev]"
IF ERRORLEVEL 1 EXIT /B 1
where pre-commit >NUL 2>NUL
IF NOT ERRORLEVEL 1 pre-commit install
GOTO :EOF

:build_wasm_local
SET "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS=-C target-feature=+simd128"
cargo build --release --target wasm32-unknown-unknown -p libtpu-web
IF ERRORLEVEL 1 EXIT /B 1
SET "PYTHONPATH=python;."
"%PYTHON%" -c "import os, pathlib, scripts._pre_commit_wasm as w; td = pathlib.Path(os.environ['CARGO_TARGET_DIR']); raw, br = w.verify_wasm_brotli_budget(w.resolve_release_web_wasm_path(td)); print('Verified libtpu_web.wasm:', raw, 'B -> .wasm.br:', br, 'B')"
IF ERRORLEVEL 1 EXIT /B 1
where wasm-pack >NUL 2>NUL
IF NOT ERRORLEVEL 1 (
    call wasm-pack build crates/libtpu-web --target web --release --out-dir ../../examples/web_playground/pkg
    IF ERRORLEVEL 1 EXIT /B 1
) ELSE (
    where wasm-bindgen >NUL 2>NUL
    IF NOT ERRORLEVEL 1 (
        call wasm-bindgen --target web --out-dir examples/web_playground/pkg "%CARGO_TARGET_DIR%\wasm32-unknown-unknown\release\libtpu_web.wasm"
        IF ERRORLEVEL 1 EXIT /B 1
    )
)
where tsc >NUL 2>NUL
IF NOT ERRORLEVEL 1 (
    call tsc --project examples/web_playground/tsconfig.json --noEmit false
    IF ERRORLEVEL 1 EXIT /B 1
)
GOTO :EOF

:build_wasi_local
SET "CARGO_TARGET_WASM32_WASIP1_RUSTFLAGS=-C target-feature=+simd128"
cargo build --release --target wasm32-wasip1 -p libtpu-core --example wasi_simd128_smoke
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:build_cpp_local
cargo build -p libtpu-c-api
IF ERRORLEVEL 1 EXIT /B 1
cmake -B cpp/build -S cpp -DENABLE_COVERAGE=ON
IF ERRORLEVEL 1 EXIT /B 1
cmake --build cpp/build
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:build_local
"%PYTHON%" scripts\pre_commit.py build --check
IF ERRORLEVEL 1 EXIT /B 1
CALL make.bat build_wasm_local
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:build
CALL make.bat build_local
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:build_wheel
cargo build --release -p libtpu-c-api -p libtpu-py
IF ERRORLEVEL 1 EXIT /B 1
IF EXIST "%CARGO_TARGET_DIR%\release\tpu.dll" (
    copy /Y "%CARGO_TARGET_DIR%\release\tpu.dll" "python\libtpu\tpu.dll" >NUL
)
if not exist dist mkdir dist
if exist dist\libtpu-*.whl del /f /q dist\libtpu-*.whl
"%PYTHON%" -m pip wheel . --no-deps --no-build-isolation -w dist
IF ERRORLEVEL 1 EXIT /B 1
SET "PYTHONPATH=python;."
"%PYTHON%" -c "import pathlib, scripts.maturin_backend as mb; whls = sorted(pathlib.Path('dist').glob('libtpu-*.whl')); assert whls, 'No wheel built in dist/'; [print(w.name, mb.verify_built_wheel_release_budgets(w)) for w in whls]"
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:build_wheel_docker
docker run --rm -v "%CD%:/io" -w /io "%MANYLINUX_IMAGE%" bash -lc "set -euo pipefail; if ! command -v cargo >/dev/null 2>&1; then curl https://sh.rustup.rs -sSf | sh -s -- -y --default-toolchain stable --profile minimal; source $HOME/.cargo/env; fi; cargo build --release --workspace --target %MANYLINUX_TARGET%; cp target/%MANYLINUX_TARGET%/release/libtpu.so python/libtpu/libtpu.so; /opt/python/cp312-cp312/bin/python -m pip install --upgrade pip build wheel maturin auditwheel; LIBTPU_WHEEL_COMPATIBILITY=manylinux_2_28 /opt/python/cp312-cp312/bin/python -m build --wheel --no-isolation --outdir dist/raw-wheels; mkdir -p dist/artifacts; for whl in dist/raw-wheels/*.whl; do /opt/python/cp312-cp312/bin/auditwheel repair --plat manylinux_2_28_%MANYLINUX_ARCH% -w dist/artifacts $whl; done; for rep in dist/artifacts/*.whl; do /opt/python/cp312-cp312/bin/python -c 'import pathlib, sys, scripts.maturin_backend as mb; p = pathlib.Path(sys.argv[1]); mb.inject_dropin_binaries_into_wheel(p, pathlib.Path(\".\")); print(mb.verify_built_wheel_release_budgets(p))' $rep; done"
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:build_production
cargo build --release --workspace
IF ERRORLEVEL 1 EXIT /B 1
IF EXIST "%CARGO_TARGET_DIR%\release\tpu.dll.lib" (
    cmake -B cpp/build -S cpp -DCMAKE_BUILD_TYPE=Release -DENABLE_COVERAGE=OFF -DLIBTPU_RUST_STATICLIB="%CARGO_TARGET_DIR%\release\tpu.dll.lib"
    IF ERRORLEVEL 1 EXIT /B 1
    cmake --build cpp/build --config Release
    IF ERRORLEVEL 1 EXIT /B 1
) ELSE IF EXIST "%CARGO_TARGET_DIR%\release\tpu.lib" (
    cmake -B cpp/build -S cpp -DCMAKE_BUILD_TYPE=Release -DENABLE_COVERAGE=OFF -DLIBTPU_RUST_STATICLIB="%CARGO_TARGET_DIR%\release\tpu.lib"
    IF ERRORLEVEL 1 EXIT /B 1
    cmake --build cpp/build --config Release
    IF ERRORLEVEL 1 EXIT /B 1
)
CALL make.bat build_wasm_local
IF ERRORLEVEL 1 EXIT /B 1
CALL make.bat build_wheel
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:docs
SET "RUSTDOCFLAGS=-D warnings -D missing_docs -D rustdoc::broken_intra_doc_links"
cargo doc --workspace --no-deps --document-private-items
IF ERRORLEVEL 1 EXIT /B 1
where doxygen >NUL 2>NUL
IF NOT ERRORLEVEL 1 (
    if not exist "cpp\build\doxygen" mkdir "cpp\build\doxygen"
    doxygen cpp/Doxyfile
    IF ERRORLEVEL 1 EXIT /B 1
)
"%PYTHON%" -c "import os, pathlib; p = pathlib.Path(os.environ['CARGO_TARGET_DIR']) / 'doc' / 'index.html'; p.write_text('<!DOCTYPE html><html lang=\'en\'><head><meta charset=\'utf-8\'><meta http-equiv=\'refresh\' content=\'0; url=libtpu_core/index.html\'><title>libtpu-rs Documentation</title></head><body><h1>libtpu-rs Workspace Documentation</h1><ul><li><a href=\'libtpu_core/index.html\'>libtpu-core</a></li><li><a href=\'tpu/index.html\'>libtpu-c-api</a></li><li><a href=\'libtpu_py/index.html\'>libtpu-py</a></li><li><a href=\'libtpu_wgpu/index.html\'>libtpu-wgpu</a></li><li><a href=\'libtpu_web/index.html\'>libtpu-web</a></li><li><a href=\'libtpu_compiler/index.html\'>libtpu-compiler</a></li><li><a href=\'libtpu_hal/index.html\'>libtpu-hal</a></li><li><a href=\'libtpu_distributed/index.html\'>libtpu-distributed</a></li><li><a href=\'libtpu_elf/index.html\'>libtpu-elf</a></li><li><a href=\'libtpu_proto/index.html\'>libtpu-proto</a></li><li><a href=\'libtpu_types/index.html\'>libtpu-types</a></li></ul></body></html>', encoding='utf-8')"
IF ERRORLEVEL 1 EXIT /B 1
if not exist docs mkdir docs
if exist docs\html rmdir /q docs\html 2>NUL
if exist docs\html rmdir /q /s docs\html 2>NUL
mklink /J docs\html "%CARGO_TARGET_DIR%\doc"
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:build_production_docs
CALL make.bat docs
IF ERRORLEVEL 1 EXIT /B 1
CALL make.bat build_wasm_local
IF ERRORLEVEL 1 EXIT /B 1
SET "PYTHONPATH=python;."
"%PYTHON%" -c "import pathlib, scripts.pre_commit as pc; pct = pc.calculate_doc_coverage(pathlib.Path('.').resolve()); assert pct == 100.0, pct"
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:serve_local
CALL make.bat build_wasm_local
IF ERRORLEVEL 1 EXIT /B 1
"%PYTHON%" -m http.server %PORT% --directory examples\web_playground
GOTO :EOF

:deploy_web_playground
CALL make.bat build_wasm_local
IF ERRORLEVEL 1 EXIT /B 1
echo Deploying WebGPU playground to %DEPLOY_DIR%...
if exist "%DEPLOY_DIR%" rmdir /s /q "%DEPLOY_DIR%"
mkdir "%DEPLOY_DIR%"
copy /Y "examples\web_playground\index.html" "%DEPLOY_DIR%\" >NUL
IF ERRORLEVEL 1 EXIT /B 1
if exist "examples\web_playground\app.js" copy /Y "examples\web_playground\app.js" "%DEPLOY_DIR%\" >NUL
if exist "examples\web_playground\pkg" xcopy /E /I /Y "examples\web_playground\pkg" "%DEPLOY_DIR%\pkg" >NUL
GOTO :EOF

:test_rust
cargo test --workspace --all-targets
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:test_python
SET "PYTHONPATH=python;."
"%PYTHON%" -c "import pathlib, scripts.pre_commit as pc; pc._run_pytest_with_coverage(pathlib.Path('.').resolve())"
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:test_cpp
CALL make.bat build_cpp_local
IF ERRORLEVEL 1 EXIT /B 1
ctest --test-dir cpp/build --output-on-failure
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:test_cpp_asan
cargo build -p libtpu-c-api
IF ERRORLEVEL 1 EXIT /B 1
cmake -B cpp/build-asan -S cpp -DENABLE_COVERAGE=OFF -DENABLE_SANITIZERS=ON
IF ERRORLEVEL 1 EXIT /B 1
cmake --build cpp/build-asan
IF ERRORLEVEL 1 EXIT /B 1
SET "ASAN_OPTIONS=detect_leaks=0:halt_on_error=1"
SET "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1"
ctest --test-dir cpp/build-asan --output-on-failure
IF ERRORLEVEL 1 (
    if exist cpp\build-asan rmdir /s /q cpp\build-asan
    EXIT /B 1
)
if exist cpp\build-asan rmdir /s /q cpp\build-asan
GOTO :EOF

:test_local
"%PYTHON%" scripts\pre_commit.py test --check
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:test
CALL make.bat test_local
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:e2e_local
CALL make.bat build_wasm_local
IF ERRORLEVEL 1 EXIT /B 1
cargo build --release -p libtpu-c-api
IF ERRORLEVEL 1 EXIT /B 1
cargo run -p libtpu-c-api --example pjrt_v0119_showcase
IF ERRORLEVEL 1 EXIT /B 1
SET "PYTHONPATH=python;."
"%PYTHON%" -m libtpu --info
IF ERRORLEVEL 1 EXIT /B 1
"%PYTHON%" scripts\virtual_tpu_cpu_benchmarks.py --isa-scaling --verify-bug-catchers --quick --iterations=3 --output=simd_smoke.json
IF ERRORLEVEL 1 EXIT /B 1
if exist simd_smoke.json del /f /q simd_smoke.json
GOTO :EOF

:fmt
"%PYTHON%" scripts\pre_commit.py fmt
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:fmt_check
"%PYTHON%" scripts\pre_commit.py fmt --check
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:lint
"%PYTHON%" scripts\pre_commit.py clippy --check
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:typecheck
SET "PYTHONPATH=python;."
"%PYTHON%" -c "import pathlib, scripts.pre_commit as pc; pc._run_python_static_linters(pathlib.Path('.').resolve())"
IF ERRORLEVEL 1 EXIT /B 1
where tsc >NUL 2>NUL
IF NOT ERRORLEVEL 1 (
    call tsc --project examples/web_playground/tsconfig.json --noEmit
    IF ERRORLEVEL 1 EXIT /B 1
)
GOTO :EOF

:abi
"%PYTHON%" scripts\pre_commit.py abi --check
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:proto_sync
"%PYTHON%" scripts\pre_commit.py proto-sync --check
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:benchmarks
"%PYTHON%" scripts\pre_commit.py benchmarks --check
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:benchmarks_local
"%PYTHON%" scripts\update_benchmarks.py --run-local
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:coverage
"%PYTHON%" scripts\pre_commit.py shields --check
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:shields
CALL make.bat coverage
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:check
"%PYTHON%" scripts\pre_commit.py all --check
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:check_full
"%PYTHON%" scripts\pre_commit.py all --check --no-cache
IF ERRORLEVEL 1 EXIT /B 1
GOTO :EOF

:clean
if exist cpp\build rmdir /s /q cpp\build
if exist cpp\build-asan rmdir /s /q cpp\build-asan
if exist dist rmdir /s /q dist
if exist examples\web_playground\pkg rmdir /s /q examples\web_playground\pkg
if exist examples\web_playground\app.js del /f /q examples\web_playground\app.js
if exist simd_info.json del /f /q simd_info.json
if exist simd_smoke.json del /f /q simd_smoke.json
if exist docs\html rmdir /q docs\html 2>NUL
if exist docs\html rmdir /s /q docs\html 2>NUL
if exist python\libtpu\libtpu.so del /f /q python\libtpu\libtpu.so
if exist python\libtpu\libtpu.dylib del /f /q python\libtpu\libtpu.dylib
if exist python\libtpu\tpu.dll del /f /q python\libtpu\tpu.dll
GOTO :EOF

:clean_all
CALL make.bat clean
cargo clean
GOTO :EOF
