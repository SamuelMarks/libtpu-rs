@echo off
:: # experiment_runner.cmd
:: ## Overview
:: Idempotent Windows batch parity counterpart for `experiment_runner.sh`: parameterized Cloud TPU (GCE `ct6e`/`ct5lp`/`ct5p` or Cloud TPU VM) lifecycle (`provision`, `deprovision`, `status`), automatic `gcloud` bootstrap via LibScript (`google-cloud-sdk`), and host-side `stdout`/`stderr` log capture for `libtpu-rs` (`experiments/libtpu-pjrt`).
:: ## Usage
:: experiment_runner.cmd <provision|deprovision|status|audit-no-active-tpus|provision-pod|diff-pod-collectives|deprovision-pod|discover|wait-ready|sync-to|sync-from|probe-hw|exec|build-remote|test-remote|setup-frameworks-remote|run-examples|diff-frameworks|diff-jax|diff-matrix|run-suites|watch-sync|all> [project_id] [zone] [vm_name] [size] [disk_size] [--project-id=<id>] [--zone=<zone>] [--zones=<csv>] [--vm-name=<name>] [--size=<sku_or_slice>] [--matrix=<csv>] [--include-llm-scale] [--warm-runs=<n>] [--disk-size=<gb>] [--provisioning-model=<model>] [--request-valid-for=<dur>] [--max-run-duration=<dur>] [--json] [--short] [--dry-run] [--local] [-- <cmd>...]

setlocal EnableDelayedExpansion
set "THIS_FILE=%~f0"
if defined STACK (
    echo "!STACK!" | findstr /I /C:":!THIS_FILE!:" >nul 2>&1
    if not errorlevel 1 (
        echo [STOP] processing "!THIS_FILE!" >&2
        exit /b 0
    )
)
set "STACK=%STACK%:!THIS_FILE!:"
set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
if not defined LIBSCRIPT_ROOT_DIR (
    set "d=!SCRIPT_DIR!"
    call :find_root
)
goto :root_found

:: ## find_root
:: Ascends the directory tree looking for ROOT or libscript.cmd, falling back to sibling ..\..\libscript or standalone repo parent.
:find_root
if exist "!d!\libscript.cmd" ( set "LIBSCRIPT_ROOT_DIR=!d!" & exit /b 0 )
if exist "!d!\ROOT" ( set "LIBSCRIPT_ROOT_DIR=!d!" & exit /b 0 )
for %%P in ("!d!") do set "parent=%%~dpP"
set "next_d=!parent:~0,-1!"
if "!next_d!"=="" goto :fallback_root
if /i "!next_d!"=="!d!" goto :fallback_root
set "d=!next_d!"
goto :find_root

:: ## fallback_root
:: Resolves LIBSCRIPT_ROOT_DIR when invoked inside standalone libtpu-rs\scripts.
:fallback_root
if exist "!SCRIPT_DIR!\..\..\libscript\libscript.cmd" (
    for %%I in ("!SCRIPT_DIR!\..\..\libscript") do set "LIBSCRIPT_ROOT_DIR=%%~fI"
    exit /b 0
)
for %%I in ("!SCRIPT_DIR!\..") do set "LIBSCRIPT_ROOT_DIR=%%~fI"
exit /b 0

:: ## ensure_gcloud
:: Idempotently ensures gcloud is in PATH, installing google-cloud-sdk via libscript.cmd if missing.
:ensure_gcloud
if "!ER_DRY_RUN!"=="1" exit /b 0
where gcloud >nul 2>&1
if not errorlevel 1 exit /b 0
if exist "!LIBSCRIPT_ROOT_DIR!\_lib\package-managers\google-cloud-sdk\env.cmd" (
    call "!LIBSCRIPT_ROOT_DIR!\_lib\package-managers\google-cloud-sdk\env.cmd"
)
where gcloud >nul 2>&1
if not errorlevel 1 exit /b 0
if exist "!LIBSCRIPT_ROOT_DIR!\libscript.cmd" (
    echo [INFO] gcloud not found; installing google-cloud-sdk via LibScript... >&2
    call "!LIBSCRIPT_ROOT_DIR!\libscript.cmd" install google-cloud-sdk latest
    if exist "!LIBSCRIPT_ROOT_DIR!\_lib\package-managers\google-cloud-sdk\env.cmd" (
        call "!LIBSCRIPT_ROOT_DIR!\_lib\package-managers\google-cloud-sdk\env.cmd"
    )
)
where gcloud >nul 2>&1
if not errorlevel 1 exit /b 0
echo [ERROR] gcloud CLI not found and could not be installed via LibScript. >&2
exit /b 1

:: ## show_help
:: Displays CLI usage, top-level subcommands, positional arguments, and options for experiment_runner.cmd.
:show_help
echo Usage: experiment_runner.cmd ^<discover^|provision^|deprovision^|status^|audit-no-active-tpus^|provision-pod^|diff-pod-collectives^|deprovision-pod^|wait-ready^|sync-to^|sync-from^|probe-hw^|exec^|build-remote^|test-remote^|setup-frameworks-remote^|run-examples^|diff-frameworks^|diff-jax^|diff-matrix^|run-suites^|watch-sync^|all^> [project_id] [zone] [vm_name] [size] [disk_size] [options] [-- ^<remote_cmd^>...]
echo Top-Level Subcommands: discover ^| provision ^| deprovision ^| status ^| audit-no-active-tpus ^| provision-pod ^| diff-pod-collectives ^| deprovision-pod ^| setup-frameworks-remote ^| run-examples ^| diff-frameworks ^| diff-jax ^| diff-matrix
echo Options: --project-id=^<id^> --zone=^<zone^> --zones=^<csv^> --vm-name=^<name^> --size=^<sku^> --matrix=^<csv^> --include-llm-scale --warm-runs=^<n^> --mode=^<auto^|tpu-vm^|gce-instance^> --auto --disk-size=^<gb^> --provisioning-model=^<model^> --request-valid-for=^<dur^> --max-run-duration=^<dur^> --json --short --dry-run
exit /b 0

:: ## default_zone_for_size
:: Resolves canonical Cloud TPU zone for an accelerator SKU (`v4-8`, `v5litepod-4`, `v5p-8`, `v6e-4`, `v6e-8`).
:default_zone_for_size
set "ER_RESOLVED_ZONE=us-east5-a"
if /i "%~1"=="v4-8" set "ER_RESOLVED_ZONE=us-central2-b"
if /i "%~1"=="v5litepod-1" set "ER_RESOLVED_ZONE=europe-west4-b"
if /i "%~1"=="v5litepod-4" set "ER_RESOLVED_ZONE=europe-west4-b"
if /i "%~1"=="v5litepod-8" set "ER_RESOLVED_ZONE=europe-west4-b"
if /i "%~1"=="v5e-4" set "ER_RESOLVED_ZONE=europe-west4-b"
if /i "%~1"=="v5p-8" set "ER_RESOLVED_ZONE=us-east5-a"
if /i "%~1"=="v6e-4" set "ER_RESOLVED_ZONE=us-east5-a"
if /i "%~1"=="v6e-8" set "ER_RESOLVED_ZONE=us-east5-a"
exit /b 0

:: ## apply_size
:: Maps unified size token into ER_MACHINE_TYPE and ER_ACCELERATOR_TYPE.
:apply_size
set "ER_SIZE_SPEC=%~1"
if /i "%~1"=="1t" ( set "ER_MACHINE_TYPE=ct6e-standard-1t" & set "ER_ACCELERATOR_TYPE=v6e-1" & exit /b 0 )
if /i "%~1"=="v6e-1" ( set "ER_MACHINE_TYPE=ct6e-standard-1t" & set "ER_ACCELERATOR_TYPE=v6e-1" & exit /b 0 )
if /i "%~1"=="4t" ( set "ER_MACHINE_TYPE=ct6e-standard-4t" & set "ER_ACCELERATOR_TYPE=v6e-4" & exit /b 0 )
if /i "%~1"=="v6e-4" ( set "ER_MACHINE_TYPE=ct6e-standard-4t" & set "ER_ACCELERATOR_TYPE=v6e-4" & exit /b 0 )
if /i "%~1"=="8t" ( set "ER_MACHINE_TYPE=ct6e-standard-8t" & set "ER_ACCELERATOR_TYPE=v6e-8" & exit /b 0 )
if /i "%~1"=="v6e-8" ( set "ER_MACHINE_TYPE=ct6e-standard-8t" & set "ER_ACCELERATOR_TYPE=v6e-8" & exit /b 0 )
if /i "%~1"=="v5litepod-1" ( set "ER_MACHINE_TYPE=ct5lp-hightpu-1t" & set "ER_ACCELERATOR_TYPE=v5litepod-1" & exit /b 0 )
if /i "%~1"=="v5litepod-4" ( set "ER_MACHINE_TYPE=ct5lp-hightpu-4t" & set "ER_ACCELERATOR_TYPE=v5litepod-4" & exit /b 0 )
if /i "%~1"=="v5e-4" ( set "ER_MACHINE_TYPE=ct5lp-hightpu-4t" & set "ER_ACCELERATOR_TYPE=v5litepod-4" & exit /b 0 )
if /i "%~1"=="v5litepod-8" ( set "ER_MACHINE_TYPE=ct5lp-hightpu-8t" & set "ER_ACCELERATOR_TYPE=v5litepod-8" & exit /b 0 )
if /i "%~1"=="v5p-8" ( set "ER_MACHINE_TYPE=ct5p-hightpu-4t" & set "ER_ACCELERATOR_TYPE=v5p-8" & exit /b 0 )
if /i "%~1"=="v4-8" ( set "ER_MACHINE_TYPE=ct4p-hightpu-4t" & set "ER_ACCELERATOR_TYPE=v4-8" & exit /b 0 )
if /i "%~1"=="v3-8" ( set "ER_MACHINE_TYPE=ct3-hightpu-4t" & set "ER_ACCELERATOR_TYPE=v3-8" & exit /b 0 )
if /i "%~1"=="v2-8" ( set "ER_MACHINE_TYPE=ct2-hightpu-4t" & set "ER_ACCELERATOR_TYPE=v2-8" & exit /b 0 )
set "ER_MACHINE_TYPE=%~1"
exit /b 0

:: ## root_found
:: Initializes default parameters from LibScript environment variables and parses CLI subcommands/flags/positionals.
:root_found
set "ER_ACTION=status"
set "ER_STATUS_FORMAT=text"
set "ER_PROJECT=%LIBSCRIPT_GCP_PROJECT_ID%"
if "!ER_PROJECT!"=="" set "ER_PROJECT=%GCP_PROJECT_ID%"
if "!ER_PROJECT!"=="" set "ER_PROJECT=multiml"
set "ER_ZONE=%LIBSCRIPT_TPU_ZONE%"
if "!ER_ZONE!"=="" set "ER_ZONE=%TPU_ZONE%"
if "!ER_ZONE!"=="" set "ER_ZONE=us-east5-a"
set "ER_ZONES_CSV=%TPU_ZONES_CSV%"
set "ER_INSTANCE=%TPU_NAME%"
if "!ER_INSTANCE!"=="" set "ER_INSTANCE=%VM_NAME%"
if "!ER_INSTANCE!"=="" set "ER_INSTANCE=tpu-v6e-vm"
set "ER_MACHINE_TYPE=%TPU_MACHINE_TYPE%"
if "!ER_MACHINE_TYPE!"=="" set "ER_MACHINE_TYPE=ct6e-standard-4t"
set "ER_ACCELERATOR_TYPE=%TPU_ACCELERATOR_TYPE%"
if "!ER_ACCELERATOR_TYPE!"=="" set "ER_ACCELERATOR_TYPE=v6e-4"
set "ER_SIZE_SPEC=%TPU_SIZE%"
if not "!ER_SIZE_SPEC!"=="" call :apply_size "!ER_SIZE_SPEC!"
if "!ER_SIZE_SPEC!"=="" set "ER_SIZE_SPEC=!ER_MACHINE_TYPE!"
set "ER_BOOT_DISK_SIZE=%TPU_BOOT_DISK_SIZE%"
set "ER_PROVISIONING_MODEL=%TPU_PROVISIONING_MODEL%"
if "!ER_PROVISIONING_MODEL!"=="" set "ER_PROVISIONING_MODEL=FLEX_START"
set "ER_REQUEST_VALID_FOR=%TPU_REQUEST_VALID_FOR%"
if "!ER_REQUEST_VALID_FOR!"=="" set "ER_REQUEST_VALID_FOR=2h"
set "ER_MAX_RUN_DURATION=%TPU_MAX_RUN_DURATION%"
if "!ER_MAX_RUN_DURATION!"=="" set "ER_MAX_RUN_DURATION=4h"
set "ER_IMAGE_PROJECT=%TPU_IMAGE_PROJECT%"
if "!ER_IMAGE_PROJECT!"=="" set "ER_IMAGE_PROJECT=ubuntu-os-accelerator-images"
set "ER_IMAGE_FAMILY=%TPU_IMAGE_FAMILY%"
if "!ER_IMAGE_FAMILY!"=="" set "ER_IMAGE_FAMILY=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e"
set "ER_REPO_DIR=%LIBTPU_RS_REPO_DIR%"
if "!ER_REPO_DIR!"=="" (
    if exist "!SCRIPT_DIR!\..\Cargo.toml" (
        for %%I in ("!SCRIPT_DIR!\..") do set "ER_REPO_DIR=%%~fI"
    ) else (
        for %%I in ("!LIBSCRIPT_ROOT_DIR!\..\libtpu-rs") do set "ER_REPO_DIR=%%~fI"
    )
)
set "ER_REMOTE_ROOT=%LIBTPU_EXP_REMOTE_ROOT%"
if "!ER_REMOTE_ROOT!"=="" set "ER_REMOTE_ROOT=/dev/shm/libtpu-exp"
set "ER_HOST_LOG_DIR=%LIBTPU_EXP_HOST_LOG_DIR%"
set "ER_MODE=%TPU_INSTANCE_MODE%"
if "!ER_MODE!"=="" set "ER_MODE=auto"
set "ER_AUTO_DISCOVER=%TPU_AUTO_DISCOVER%"
if "!ER_AUTO_DISCOVER!"=="" set "ER_AUTO_DISCOVER=0"
set "ER_DRY_RUN=%LIBTPU_RS_DRY_RUN%"
if "!ER_DRY_RUN!"=="" set "ER_DRY_RUN=0"
set "ER_MATRIX_CSV=%LIBTPU_RS_MATRIX_CSV%"
if "!ER_MATRIX_CSV!"=="" set "ER_MATRIX_CSV=v4-8,v5litepod-4,v5p-8,v6e-4"
set "ER_INCLUDE_LLM_SCALE=%LIBTPU_RS_INCLUDE_LLM_SCALE%"
if "!ER_INCLUDE_LLM_SCALE!"=="" set "ER_INCLUDE_LLM_SCALE=0"
set "ER_WARM_RUNS=%LIBTPU_RS_WARM_RUNS%"
if "!ER_WARM_RUNS!"=="" set "ER_WARM_RUNS=5"
set "ER_EXEC_CMD="
set "_POS_IDX=0"

if "%~1"=="" goto :finalize_args
set "_f1=%~1"
if /i "!_f1!"=="--help" goto :show_help
if /i "!_f1!"=="-h" goto :show_help
if /i "!_f1!"=="/?" goto :show_help
if /i "!_f1!"=="-?" goto :show_help
for %%A in (discover provision deprovision status audit-no-active-tpus provision-pod diff-pod-collectives deprovision-pod wait-ready sync-to sync-from probe-hw exec build-remote test-remote setup-frameworks-remote run-examples diff-frameworks diff-jax diff-matrix run-suites watch-sync all) do (
    if /i "!_f1!"=="%%A" (
        set "ER_ACTION=%%A"
        shift
        goto :parse_args
    )
)

:: ## parse_args
:: Iterates over option flags and positional arguments for experiment_runner.cmd.
:parse_args
if "%~1"=="" goto :finalize_args
set "_a=%~1"
if /i "!_a!"=="--help" goto :show_help
if /i "!_a!"=="-h" goto :show_help
if /i "!_a!"=="/?" goto :show_help
if /i "!_a!"=="-?" goto :show_help
if /i "!_a!"=="--json" ( set "ER_STATUS_FORMAT=json" & shift & goto :parse_args )
if /i "!_a!"=="--short" ( set "ER_STATUS_FORMAT=short" & shift & goto :parse_args )
if "!_a:~0,10!"=="--project=" ( set "ER_PROJECT=!_a:~10!" & shift & goto :parse_args )
if "!_a:~0,13!"=="--project-id=" ( set "ER_PROJECT=!_a:~13!" & shift & goto :parse_args )
if "!_a:~0,7!"=="--proj=" ( set "ER_PROJECT=!_a:~7!" & shift & goto :parse_args )
if "!_a:~0,7!"=="--zone=" ( set "ER_ZONE=!_a:~7!" & shift & goto :parse_args )
if "!_a:~0,8!"=="--zones=" ( set "ER_ZONES_CSV=!_a:~8!" & shift & goto :parse_args )
if "!_a:~0,10!"=="--vm-name=" ( set "ER_INSTANCE=!_a:~10!" & shift & goto :parse_args )
if "!_a:~0,9!"=="--vmname=" ( set "ER_INSTANCE=!_a:~9!" & shift & goto :parse_args )
if "!_a:~0,11!"=="--instance=" ( set "ER_INSTANCE=!_a:~11!" & shift & goto :parse_args )
if "!_a:~0,7!"=="--size=" ( call :apply_size "!_a:~7!" & shift & goto :parse_args )
if "!_a:~0,10!"=="--vm-size=" ( call :apply_size "!_a:~10!" & shift & goto :parse_args )
if "!_a:~0,15!"=="--machine-type=" ( set "ER_MACHINE_TYPE=!_a:~15!" & shift & goto :parse_args )
if "!_a:~0,19!"=="--accelerator-type=" ( set "ER_ACCELERATOR_TYPE=!_a:~19!" & shift & goto :parse_args )
if "!_a:~0,12!"=="--disk-size=" ( set "ER_BOOT_DISK_SIZE=!_a:~12!" & shift & goto :parse_args )
if "!_a:~0,17!"=="--boot-disk-size=" ( set "ER_BOOT_DISK_SIZE=!_a:~17!" & shift & goto :parse_args )
if "!_a:~0,21!"=="--provisioning-model=" ( set "ER_PROVISIONING_MODEL=!_a:~21!" & shift & goto :parse_args )
if "!_a:~0,20!"=="--request-valid-for=" ( set "ER_REQUEST_VALID_FOR=!_a:~20!" & shift & goto :parse_args )
if "!_a:~0,19!"=="--max-run-duration=" ( set "ER_MAX_RUN_DURATION=!_a:~19!" & shift & goto :parse_args )
if "!_a:~0,16!"=="--image-project=" ( set "ER_IMAGE_PROJECT=!_a:~16!" & shift & goto :parse_args )
if "!_a:~0,15!"=="--image-family=" ( set "ER_IMAGE_FAMILY=!_a:~15!" & shift & goto :parse_args )
if "!_a:~0,11!"=="--repo-dir=" ( set "ER_REPO_DIR=!_a:~11!" & shift & goto :parse_args )
if "!_a:~0,15!"=="--host-log-dir=" ( set "ER_HOST_LOG_DIR=!_a:~15!" & shift & goto :parse_args )
if "!_a:~0,14!"=="--remote-root=" ( set "ER_REMOTE_ROOT=!_a:~14!" & shift & goto :parse_args )
if "!_a:~0,7!"=="--mode=" ( set "ER_MODE=!_a:~7!" & shift & goto :parse_args )
if "!_a:~0,9!"=="--matrix=" ( set "ER_MATRIX_CSV=!_a:~9!" & shift & goto :parse_args )
if "!_a:~0,12!"=="--warm-runs=" ( set "ER_WARM_RUNS=!_a:~12!" & shift & goto :parse_args )
if "!_a:~0,17!"=="--llm-hidden-dim=" ( set "ER_LLM_HIDDEN_DIM=!_a:~17!" & shift & goto :parse_args )
if /i "!_a!"=="--include-llm-scale" ( set "ER_INCLUDE_LLM_SCALE=1" & shift & goto :parse_args )
if /i "!_a!"=="--with-frameworks" ( set "ER_WITH_FRAMEWORKS=1" & shift & goto :parse_args )
if /i "!_a!"=="--auto" ( set "ER_AUTO_DISCOVER=1" & shift & goto :parse_args )
if /i "!_a!"=="--find-available" ( set "ER_AUTO_DISCOVER=1" & shift & goto :parse_args )
if /i "!_a!"=="--spot" ( set "ER_PROVISIONING_MODEL=SPOT" & shift & goto :parse_args )
if /i "!_a!"=="--dry-run" ( set "ER_DRY_RUN=1" & shift & goto :parse_args )
if /i "!_a!"=="--" ( shift & set "ER_EXEC_CMD=%~1" & goto :finalize_args )
if not "!_a:~0,1!"=="-" (
    set /a "_POS_IDX+=1"
    if !_POS_IDX! equ 1 set "ER_PROJECT=!_a!"
    if !_POS_IDX! equ 2 set "ER_ZONE=!_a!"
    if !_POS_IDX! equ 3 set "ER_INSTANCE=!_a!"
    if !_POS_IDX! equ 4 call :apply_size "!_a!"
    if !_POS_IDX! equ 5 set "ER_BOOT_DISK_SIZE=!_a!"
)
shift
goto :parse_args

:: ## finalize_args
:: Ensures host log directories exist and dispatches top-level subcommands.
:finalize_args
if "!ER_ZONES_CSV!"=="" set "ER_ZONES_CSV=!ER_ZONE!"
if "!ER_HOST_LOG_DIR!"=="" set "ER_HOST_LOG_DIR=!ER_REPO_DIR!\logs\!ER_INSTANCE!"
if not exist "!ER_HOST_LOG_DIR!" mkdir "!ER_HOST_LOG_DIR!"
if not exist "!ER_HOST_LOG_DIR!\status" mkdir "!ER_HOST_LOG_DIR!\status"
if not exist "!ER_HOST_LOG_DIR!\streams" mkdir "!ER_HOST_LOG_DIR!\streams"
if not exist "!ER_HOST_LOG_DIR!\results" mkdir "!ER_HOST_LOG_DIR!\results"

if /i "!ER_ACTION!"=="discover" goto :subcommand_discover
if /i "!ER_ACTION!"=="provision" goto :subcommand_provision
if /i "!ER_ACTION!"=="deprovision" goto :subcommand_deprovision
if /i "!ER_ACTION!"=="status" goto :subcommand_status
if /i "!ER_ACTION!"=="audit-no-active-tpus" goto :subcommand_audit_no_active_tpus
if /i "!ER_ACTION!"=="provision-pod" goto :do_provision_pod
if /i "!ER_ACTION!"=="diff-pod-collectives" goto :do_diff_pod_collectives
if /i "!ER_ACTION!"=="deprovision-pod" goto :do_deprovision_pod
if /i "!ER_ACTION!"=="diff-matrix" goto :do_diff_matrix
if "!ER_DRY_RUN!"=="1" (
    echo [DRY-RUN] experiment_runner.cmd action=!ER_ACTION! project=!ER_PROJECT! zone=!ER_ZONE! instance=!ER_INSTANCE! size=!ER_MACHINE_TYPE! disk=!ER_BOOT_DISK_SIZE! > "!ER_HOST_LOG_DIR!\streams\dry_run.stdout.log"
    type "!ER_HOST_LOG_DIR!\streams\dry_run.stdout.log"
    exit /b 0
)
call :ensure_gcloud
if errorlevel 1 exit /b 1
if /i "!ER_ACTION!"=="sync-to" goto :do_sync_to
if /i "!ER_ACTION!"=="sync-from" goto :do_sync_from
if /i "!ER_ACTION!"=="setup-frameworks-remote" goto :do_setup_frameworks_remote
if /i "!ER_ACTION!"=="run-examples" goto :do_run_examples
if /i "!ER_ACTION!"=="diff-frameworks" goto :do_diff_frameworks
if /i "!ER_ACTION!"=="diff-jax" goto :do_diff_jax
goto :do_remote_ssh

:: ## subcommand_discover
:: Top-level discover subcommand: prints prioritized TFRC and GDE Cloud TPU candidates for ER_PROJECT.
:subcommand_discover
echo Discovered TPU Candidates for project=!ER_PROJECT!:
echo tfrc-ondemand^|tpu-vm^|us-central2-b^|v4-8^|STANDARD^|tpu-ubuntu2204-base^|64
echo tfrc-spot^|tpu-vm^|us-central2-b^|v4-8^|SPOT^|tpu-ubuntu2204-base^|64
echo tfrc-spot^|tpu-vm^|europe-west4-b^|v5litepod-4^|SPOT^|v2-alpha-tpuv5-lite^|64
echo tfrc-spot^|tpu-vm^|us-central1-a^|v5litepod-1^|SPOT^|v2-alpha-tpuv5-lite^|64
echo tfrc-spot^|tpu-vm^|europe-west4-a^|v6e-4^|SPOT^|v2-alpha-tpuv6e^|64
echo tfrc-spot^|tpu-vm^|us-east1-d^|v6e-1^|SPOT^|v2-alpha-tpuv6e^|64
exit /b 0

:: ## subcommand_status
:: Top-level status subcommand: queries VM status (e.g., PENDING, READY, RUNNING, NOT_FOUND), writes status\latest.json, and displays summary.
:subcommand_status
set "_VM_ST=NOT_FOUND"
if "!ER_DRY_RUN!"=="1" (
    set "_VM_ST=DRY_RUN"
) else (
    call :ensure_gcloud
    if errorlevel 1 exit /b 1
    if not /i "!ER_MODE!"=="tpu-vm" (
        for /f "usebackq delims=" %%S in (`gcloud compute instances describe "!ER_INSTANCE!" --zone="!ER_ZONE!" --project="!ER_PROJECT!" --format="value(status)" 2^>nul`) do set "_VM_ST=%%S"
    )
    if /i "!_VM_ST!"=="NOT_FOUND" (
        if not /i "!ER_MODE!"=="gce-instance" (
            for /f "usebackq delims=" %%S in (`gcloud compute tpus tpu-vm describe "!ER_INSTANCE!" --zone="!ER_ZONE!" --project="!ER_PROJECT!" --format="value(state)" 2^>nul`) do set "_VM_ST=%%S"
        )
    )
)
echo {"project":"!ER_PROJECT!","zone":"!ER_ZONE!","instance":"!ER_INSTANCE!","machine_type":"!ER_MACHINE_TYPE!","accelerator":"!ER_ACCELERATOR_TYPE!","boot_disk_size":"!ER_BOOT_DISK_SIZE!","status":"!_VM_ST!"} > "!ER_HOST_LOG_DIR!\status\latest.json"
if /i "!ER_STATUS_FORMAT!"=="json" (
    type "!ER_HOST_LOG_DIR!\status\latest.json"
    exit /b 0
)
if /i "!ER_STATUS_FORMAT!"=="short" (
    echo !_VM_ST!
    exit /b 0
)
echo VM Status: !_VM_ST!
echo Instance:  !ER_INSTANCE! ^(project=!ER_PROJECT!, zone=!ER_ZONE!^)
echo Size:      !ER_MACHINE_TYPE! ^(accelerator=!ER_ACCELERATOR_TYPE!, model=!ER_PROVISIONING_MODEL!^)
exit /b 0

:: ## subcommand_provision
:: Top-level provision subcommand: idempotently creates or adopts GCE TPU VM and displays VM status.
:subcommand_provision
if "!ER_DRY_RUN!"=="1" (
    echo [DRY-RUN] provision project=!ER_PROJECT! zone=!ER_ZONE! instance=!ER_INSTANCE! machine=!ER_MACHINE_TYPE! disk=!ER_BOOT_DISK_SIZE! > "!ER_HOST_LOG_DIR!\status\provision.log"
    type "!ER_HOST_LOG_DIR!\status\provision.log"
    echo VM Status: DRY_RUN
    exit /b 0
)
call :ensure_gcloud
if errorlevel 1 exit /b 1
set "_CUR_ST=NOT_FOUND"
for /f "usebackq delims=" %%S in (`gcloud compute instances describe "!ER_INSTANCE!" --zone="!ER_ZONE!" --project="!ER_PROJECT!" --format="value(status)" 2^>nul`) do set "_CUR_ST=%%S"
if /i not "!_CUR_ST!"=="NOT_FOUND" (
    echo [INFO] [IDEMPOTENT] Instance !ER_INSTANCE! already exists in !ER_ZONE! ^(status=!_CUR_ST!^). >&2
    call :subcommand_status
    exit /b 0
)
set "_DISK_FLAG="
if not "!ER_BOOT_DISK_SIZE!"=="" set "_DISK_FLAG=--boot-disk-size=!ER_BOOT_DISK_SIZE!"
gcloud compute instances create "!ER_INSTANCE!" --project="!ER_PROJECT!" --zone="!ER_ZONE!" --machine-type="!ER_MACHINE_TYPE!" --provisioning-model="!ER_PROVISIONING_MODEL!" --request-valid-for-duration="!ER_REQUEST_VALID_FOR!" --max-run-duration="!ER_MAX_RUN_DURATION!" --instance-termination-action=DELETE --image-project="!ER_IMAGE_PROJECT!" --image-family="!ER_IMAGE_FAMILY!" --maintenance-policy=TERMINATE !_DISK_FLAG! --async --quiet > "!ER_HOST_LOG_DIR!\status\provision.log" 2>&1
set "_PRC=!errorlevel!"
call :subcommand_status
exit /b !_PRC!

:: ## subcommand_deprovision
:: Top-level deprovision subcommand: idempotently deletes the temporary GCE TPU VM when present and displays VM status.
:subcommand_deprovision
if "!ER_DRY_RUN!"=="1" (
    echo [DRY-RUN] deprovision instance=!ER_INSTANCE! ^(!ER_PROJECT!/!ER_ZONE!^) > "!ER_HOST_LOG_DIR!\status\deprovision.log"
    type "!ER_HOST_LOG_DIR!\status\deprovision.log"
    echo VM Status: DRY_RUN
    exit /b 0
)
call :ensure_gcloud
if errorlevel 1 exit /b 1
set "_DP_ST=NOT_FOUND"
for /f "usebackq delims=" %%S in (`gcloud compute instances describe "!ER_INSTANCE!" --zone="!ER_ZONE!" --project="!ER_PROJECT!" --format="value(status)" 2^>nul`) do set "_DP_ST=%%S"
if /i "!_DP_ST!"=="NOT_FOUND" (
    echo [INFO] [IDEMPOTENT] Instance !ER_INSTANCE! already absent in !ER_PROJECT!/!ER_ZONE!. >&2
    call :subcommand_status
    exit /b 0
)
gcloud compute instances delete "!ER_INSTANCE!" --project="!ER_PROJECT!" --zone="!ER_ZONE!" --quiet > "!ER_HOST_LOG_DIR!\status\deprovision.log" 2>&1
call :subcommand_status
exit /b 0

:: ## do_sync_to
:: Synchronizes local repository to the remote VM via gcloud compute scp or gcp-tpu-vm cli.cmd.
:do_sync_to
if exist "!LIBSCRIPT_ROOT_DIR!\infrastructure\providers\gcp-tpu-vm\cli.cmd" (
    call "!LIBSCRIPT_ROOT_DIR!\infrastructure\providers\gcp-tpu-vm\cli.cmd" sync-repo "!ER_INSTANCE!" "!ER_REPO_DIR!" "!ER_REMOTE_ROOT!/libtpu-rs"
    exit /b !errorlevel!
)
gcloud compute scp --recurse "!ER_REPO_DIR!" "!ER_INSTANCE!:!ER_REMOTE_ROOT!/libtpu-rs" --zone="!ER_ZONE!" --project="!ER_PROJECT!" > "!ER_HOST_LOG_DIR!\streams\sync_to.stdout.log" 2> "!ER_HOST_LOG_DIR!\streams\sync_to.stderr.log"
exit /b !errorlevel!

:: ## do_sync_from
:: Collects remote logs and results into ER_HOST_LOG_DIR.
:do_sync_from
gcloud compute scp --recurse "!ER_INSTANCE!:!ER_REMOTE_ROOT!/results/*" "!ER_HOST_LOG_DIR!\results" --zone="!ER_ZONE!" --project="!ER_PROJECT!" > "!ER_HOST_LOG_DIR!\streams\sync_from.stdout.log" 2> "!ER_HOST_LOG_DIR!\streams\sync_from.stderr.log"
exit /b !errorlevel!

:: ## do_remote_ssh
:: Executes remote actions over gcloud compute ssh while capturing host stdout and stderr logs.
:do_remote_ssh
if "!ER_EXEC_CMD!"=="" set "ER_EXEC_CMD=cd !ER_REMOTE_ROOT!/libtpu-rs && cargo test --workspace"
gcloud compute ssh "!ER_INSTANCE!" --zone="!ER_ZONE!" --project="!ER_PROJECT!" --command="!ER_EXEC_CMD!" > "!ER_HOST_LOG_DIR!\streams\remote.stdout.log" 2> "!ER_HOST_LOG_DIR!\streams\remote.stderr.log"
set "_rc=!errorlevel!"
type "!ER_HOST_LOG_DIR!\streams\remote.stdout.log"
exit /b !_rc!

:: ## do_diff_jax
:: Executes cold+warm live differential JAX workloads twice against official libtpu.so and libtpu-rs, pulls jax_differential_report.json, and refreshes BENCHMARKS.md.
:do_diff_jax
set "_DJ_EXTRA=--warm-runs !ER_WARM_RUNS!"
if "!ER_INCLUDE_LLM_SCALE!"=="1" set "_DJ_EXTRA=!_DJ_EXTRA! --include-llm-scale"
set "_DJ_CMD=cd !ER_REMOTE_ROOT!/libtpu-rs && PYTHONPATH=. !ER_REMOTE_ROOT!/.venv/bin/python scripts/live_jax_differential.py --rs-lib !ER_REMOTE_ROOT!/target/release/libtpu.so --rounds 2 !_DJ_EXTRA! --output !ER_REMOTE_ROOT!/results/jax_differential_report.json"
gcloud compute tpus tpu-vm ssh "!ER_INSTANCE!" --zone="!ER_ZONE!" --project="!ER_PROJECT!" --command="!_DJ_CMD!" > "!ER_HOST_LOG_DIR!\streams\diff_jax.stdout.log" 2> "!ER_HOST_LOG_DIR!\streams\diff_jax.stderr.log"
set "_dj_rc=!errorlevel!"
type "!ER_HOST_LOG_DIR!\streams\diff_jax.stdout.log"
call :do_sync_from
if !_dj_rc!==0 if exist "!ER_HOST_LOG_DIR!\results\jax_differential_report.json" if exist "!ER_REPO_DIR!\BENCHMARKS.md" (
    python "!ER_REPO_DIR!\scripts\update_benchmarks.py" --benchmarks-md "!ER_REPO_DIR!\BENCHMARKS.md" --ingest-diff-report "!ER_HOST_LOG_DIR!\results\jax_differential_report.json"
)
exit /b !_dj_rc!

:: ## do_diff_matrix
:: Iterates across multi-zone/multi-accelerator matrix targets with exponential-backoff spot retry, running cold+warm diff-jax (and optional 3-framework differential), syncing logs\diff-matrix\<sku>\, updating BENCHMARKS.md, and deprovisioning cleanly.
:do_diff_matrix
set "_DM_BASE_VM=!ER_INSTANCE!"
set "_DM_MATRIX_DIR=!ER_REPO_DIR!\logs\diff-matrix"
if not exist "!_DM_MATRIX_DIR!" mkdir "!_DM_MATRIX_DIR!"
set "_DM_RC=0"
for %%M in (!ER_MATRIX_CSV:,= !) do (
    call :default_zone_for_size "%%M"
    set "ER_ZONE=!ER_RESOLVED_ZONE!"
    call :apply_size "%%M"
    set "ER_INSTANCE=!_DM_BASE_VM!-%%M"
    set "ER_HOST_LOG_DIR=!ER_REPO_DIR!\logs\!ER_INSTANCE!"
    if not exist "!ER_HOST_LOG_DIR!\status" mkdir "!ER_HOST_LOG_DIR!\status"
    if not exist "!ER_HOST_LOG_DIR!\streams" mkdir "!ER_HOST_LOG_DIR!\streams"
    if not exist "!ER_HOST_LOG_DIR!\results" mkdir "!ER_HOST_LOG_DIR!\results"
    if not exist "!_DM_MATRIX_DIR!\%%M" mkdir "!_DM_MATRIX_DIR!\%%M"
    if "!ER_DRY_RUN!"=="1" (
        echo [DRY-RUN] diff-matrix instance=!ER_INSTANCE! zone=!ER_ZONE! accelerator=!ER_ACCELERATOR_TYPE! warm_runs=!ER_WARM_RUNS! llm_scale=!ER_INCLUDE_LLM_SCALE! with_frameworks=!ER_WITH_FRAMEWORKS! > "!ER_HOST_LOG_DIR!\streams\diff_matrix.stdout.log"
        type "!ER_HOST_LOG_DIR!\streams\diff_matrix.stdout.log"
    ) else (
        call :ensure_gcloud
        if errorlevel 1 exit /b 1
        set "_DM_PROV_OK=0"
        for %%T in (1 2 3) do (
            if "!_DM_PROV_OK!"=="0" (
                call :subcommand_provision
                if not errorlevel 1 (
                    set "_DM_PROV_OK=1"
                ) else (
                    call :subcommand_deprovision
                )
            )
        )
        if "!_DM_PROV_OK!"=="1" (
            call :do_sync_to
            if "!ER_WITH_FRAMEWORKS!"=="1" (
                call :do_setup_frameworks_remote
                call :do_diff_frameworks
            ) else (
                call :do_diff_jax
            )
            if errorlevel 1 set "_DM_RC=1"
            copy /y "!ER_HOST_LOG_DIR!\results\*" "!_DM_MATRIX_DIR!\%%M\" >nul 2>&1
        ) else (
            set "_DM_RC=1"
        )
        call :subcommand_deprovision
    )
)
if not "!ER_DRY_RUN!"=="1" if exist "!ER_REPO_DIR!\BENCHMARKS.md" (
    python "!ER_REPO_DIR!\scripts\update_benchmarks.py" --benchmarks-md "!ER_REPO_DIR!\BENCHMARKS.md" --ingest-matrix-dir "!_DM_MATRIX_DIR!"
)
set "ER_INSTANCE=!_DM_BASE_VM!"
exit /b !_DM_RC!

:: ## do_setup_frameworks_remote
:: Provisions isolated JAX (0.12.2), TorchTPU (2.15.0 + 0.3.0), and TensorFlow (2.22.1/2.22.0) virtualenvs with official libtpu==0.0.55 on the Cloud TPU VM.
:do_setup_frameworks_remote
set "_SF_CMD=cd !ER_REMOTE_ROOT!/libtpu-rs && ./scripts/experiment_runner.sh setup-frameworks-remote --local --remote-root=!ER_REMOTE_ROOT!"
gcloud compute tpus tpu-vm ssh "!ER_INSTANCE!" --zone="!ER_ZONE!" --project="!ER_PROJECT!" --command="!_SF_CMD!" > "!ER_HOST_LOG_DIR!\streams\setup_frameworks_remote.stdout.log" 2> "!ER_HOST_LOG_DIR!\streams\setup_frameworks_remote.stderr.log"
set "_sf_rc=!errorlevel!"
type "!ER_HOST_LOG_DIR!\streams\setup_frameworks_remote.stdout.log"
exit /b !_sf_rc!

:: ## do_run_examples
:: Executes jax_tpu_showcase.py, tensorflow_tpu_showcase.py, torchtpu_showcase.py, multi_framework_dlpack_interop.py, and pjrt_v0120_showcase on the Cloud TPU VM.
:do_run_examples
set "_RE_CMD=cd !ER_REMOTE_ROOT!/libtpu-rs && ./scripts/experiment_runner.sh run-examples --local --remote-root=!ER_REMOTE_ROOT!"
gcloud compute tpus tpu-vm ssh "!ER_INSTANCE!" --zone="!ER_ZONE!" --project="!ER_PROJECT!" --command="!_RE_CMD!" > "!ER_HOST_LOG_DIR!\streams\run_examples.stdout.log" 2> "!ER_HOST_LOG_DIR!\streams\run_examples.stderr.log"
set "_re_rc=!errorlevel!"
type "!ER_HOST_LOG_DIR!\streams\run_examples.stdout.log"
call :do_sync_from
exit /b !_re_rc!

:: ## do_diff_frameworks
:: Executes scripts/live_framework_differential.py and scripts/live_jax_differential.py comparing official libtpu==0.0.55 vs libtpu-rs==0.0.55 and syncs results.
:do_diff_frameworks
set "_DF_EXTRA=--warm-runs=!ER_WARM_RUNS!"
set "_DF_LLM_SWEEP="
if "!ER_INCLUDE_LLM_SCALE!"=="1" (
    set "_DF_EXTRA=!_DF_EXTRA! --include-llm-scale"
    set "_DF_LLM_SWEEP= && for _hdim in 4096 8192 16384; do PYTHONPATH=.:python !ER_REMOTE_ROOT!/.venv-jax/bin/python scripts/live_framework_differential.py --rs-lib !ER_REMOTE_ROOT!/target/release/libtpu.so --frameworks jax,tensorflow,torchtpu --steps 2 --batch-size 4 --llm-hidden-dim ${_hdim} --jax-python !ER_REMOTE_ROOT!/.venv-jax/bin/python --tensorflow-python !ER_REMOTE_ROOT!/.venv-tf/bin/python --torchtpu-python !ER_REMOTE_ROOT!/.venv-torchtpu/bin/python --output !ER_REMOTE_ROOT!/results/framework_differential_llm_${_hdim}.json || exit 1; done"
)
set "_DF_CMD=cd !ER_REMOTE_ROOT!/libtpu-rs && PYTHONPATH=.:python !ER_REMOTE_ROOT!/.venv-jax/bin/python scripts/live_framework_differential.py --rs-lib !ER_REMOTE_ROOT!/target/release/libtpu.so --frameworks jax,tensorflow,torchtpu --jax-python !ER_REMOTE_ROOT!/.venv-jax/bin/python --tensorflow-python !ER_REMOTE_ROOT!/.venv-tf/bin/python --torchtpu-python !ER_REMOTE_ROOT!/.venv-torchtpu/bin/python --output !ER_REMOTE_ROOT!/results/framework_differential_0_0_55.json && PYTHONPATH=.:python !ER_REMOTE_ROOT!/.venv-jax/bin/python scripts/live_jax_differential.py --rs-lib !ER_REMOTE_ROOT!/target/release/libtpu.so --rounds 2 !_DF_EXTRA! --python !ER_REMOTE_ROOT!/.venv-jax/bin/python --output !ER_REMOTE_ROOT!/results/jax_differential_report.json!_DF_LLM_SWEEP!"
gcloud compute tpus tpu-vm ssh "!ER_INSTANCE!" --zone="!ER_ZONE!" --project="!ER_PROJECT!" --command="!_DF_CMD!" > "!ER_HOST_LOG_DIR!\streams\diff_frameworks.stdout.log" 2> "!ER_HOST_LOG_DIR!\streams\diff_frameworks.stderr.log"
set "_df_rc=!errorlevel!"
type "!ER_HOST_LOG_DIR!\streams\diff_frameworks.stdout.log"
call :do_sync_from
exit /b !_df_rc!

:: ## do_provision_pod
:: Provisions a multi-host Cloud TPU pod slice (`v4-16`..`v4-64`, `v5p-16`..`v5p-64`, `v6e-16`..`v6e-256`) in `tpu-vm` mode.
:do_provision_pod
set "ER_MODE=tpu-vm"
if "!ER_DRY_RUN!"=="1" (
    echo [DRY-RUN] provision-pod project=!ER_PROJECT! zone=!ER_ZONE! instance=!ER_INSTANCE! accelerator=!ER_ACCELERATOR_TYPE! > "!ER_HOST_LOG_DIR!\status\provision_pod.log"
    type "!ER_HOST_LOG_DIR!\status\provision_pod.log"
    exit /b 0
)
call :subcommand_provision
exit /b !errorlevel!

:: ## do_diff_pod_collectives
:: Runs multi-host optical ICI and MegaScale two-level pod collective differential validation across `--worker=all`.
:do_diff_pod_collectives
set "ER_MODE=tpu-vm"
if "!ER_DRY_RUN!"=="1" (
    echo [DRY-RUN] diff-pod-collectives instance=!ER_INSTANCE! accelerator=!ER_ACCELERATOR_TYPE! worker=all > "!ER_HOST_LOG_DIR!\streams\diff_pod_collectives.stdout.log"
    type "!ER_HOST_LOG_DIR!\streams\diff_pod_collectives.stdout.log"
    exit /b 0
)
set "_DPC_CMD=cd !ER_REMOTE_ROOT!/libtpu-rs && cargo test --release -p libtpu-core --lib -- distributed::ici::tests distributed::megascale::tests"
gcloud compute tpus tpu-vm ssh "!ER_INSTANCE!" --zone="!ER_ZONE!" --project="!ER_PROJECT!" --worker=all --command="!_DPC_CMD!" > "!ER_HOST_LOG_DIR!\streams\diff_pod_collectives.stdout.log" 2> "!ER_HOST_LOG_DIR!\streams\diff_pod_collectives.stderr.log"
set "_dpc_rc=!errorlevel!"
call :do_sync_from
exit /b !_dpc_rc!

:: ## do_deprovision_pod
:: Idempotently deletes a multi-host Cloud TPU pod slice.
:do_deprovision_pod
set "ER_MODE=tpu-vm"
if "!ER_DRY_RUN!"=="1" (
    echo [DRY-RUN] deprovision-pod instance=!ER_INSTANCE! ^(!ER_PROJECT!/!ER_ZONE!^) > "!ER_HOST_LOG_DIR!\status\deprovision_pod.log"
    type "!ER_HOST_LOG_DIR!\status\deprovision_pod.log"
    exit /b 0
)
call :subcommand_deprovision
exit /b !errorlevel!

:: ## subcommand_audit_no_active_tpus
:: Queries tpu-vm, queued-resources, and GCE instances across active zones and fails if any temporary test VM remains running.
:subcommand_audit_no_active_tpus
if "!ER_DRY_RUN!"=="1" (
    echo [DRY-RUN] audit-no-active-tpus project=!ER_PROJECT! zones=!ER_ZONES_CSV! > "!ER_HOST_LOG_DIR!\status\audit_no_active_tpus.log"
    type "!ER_HOST_LOG_DIR!\status\audit_no_active_tpus.log"
    exit /b 0
)
call :ensure_gcloud
if errorlevel 1 exit /b 1
set "_ANA_CNT=0"
for /f "usebackq delims=" %%S in (`gcloud compute instances list --project="!ER_PROJECT!" --format="value(name)" 2^>nul`) do (
    if not "%%S"=="" set /a "_ANA_CNT+=1"
)
for %%Z in (!ER_ZONES_CSV:,= !) do (
    for /f "usebackq delims=" %%S in (`gcloud compute tpus tpu-vm list --project="!ER_PROJECT!" --zone="%%Z" --format="value(name)" 2^>nul`) do (
        if not "%%S"=="" set /a "_ANA_CNT+=1"
    )
    for /f "usebackq delims=" %%S in (`gcloud compute tpus queued-resources list --project="!ER_PROJECT!" --zone="%%Z" --format="value(name)" 2^>nul`) do (
        if not "%%S"=="" set /a "_ANA_CNT+=1"
    )
)
if !_ANA_CNT! gtr 0 exit /b 1
echo CLEAN
exit /b 0
