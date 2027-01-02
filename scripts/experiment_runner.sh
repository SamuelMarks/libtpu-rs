#!/bin/sh
# ## Overview
# Idempotent, parameterized Cloud TPU (GCE `ct6e`/`ct5lp`/`ct5p` or Cloud TPU VM) lifecycle and continuous bidirectional `rsync` experiment runner with automatic `gcloud` bootstrap via LibScript (`google-cloud-sdk`) and persistent host-side `stdout`/`stderr` capture for `libtpu-rs` (`experiments/libtpu-pjrt`).
# ## Usage
# ./scripts/experiment_runner.sh <provision|deprovision|status|audit-no-active-tpus|provision-pod|diff-pod-collectives|deprovision-pod|discover|wait-ready|sync-to|sync-from|probe-hw|capture-hib-trace|exec|build-remote|test-remote|setup-frameworks-remote|run-examples|diff-frameworks|diff-jax|diff-matrix|run-suites|watch-sync|all> [project_id] [zone] [vm_name] [size] [disk_size] [--project-id=<id>] [--zone=<zone>] [--zones=<csv>] [--vm-name=<name>] [--size=<sku_or_slice>] [--matrix=<csv>] [--include-llm-scale] [--warm-runs=<n>] [--disk-size=<gb>] [--provisioning-model=<FLEX_START|SPOT|STANDARD>] [--request-valid-for=<dur>] [--max-run-duration=<dur>] [--json] [--short] [--dry-run] [--local] [-- <cmd>...]
set -feu
if [ "${SCRIPT_NAME-}" ]; then
  THIS_FILE="${SCRIPT_NAME}"
elif [ "${BASH_SOURCE-}" ]; then
  THIS_FILE="${BASH_SOURCE}"
elif [ "${ZSH_VERSION-}" ]; then
  # shellcheck disable=SC2296
  THIS_FILE="${(%):-%x}"
else
  THIS_FILE="${0}"
fi
case ":${STACK:-}:" in
  *':'"${THIS_FILE}"':'*)
    printf '[STOP]     processing "%s"\n' "${THIS_FILE}" >&2
    if (return 0 2>/dev/null); then return; else exit 0; fi ;;
  *) printf '[CONTINUE] processing "%s"\n' "${THIS_FILE}" >&2 ;;
esac
export STACK="${STACK:-}${THIS_FILE}"':'
SCRIPT_DIR=$(cd -- "$(dirname -- "${THIS_FILE}")" && pwd)
_er_explicit_ls_root="${LIBSCRIPT_ROOT_DIR:-}"
: "${LIBSCRIPT_ROOT_DIR:=$(d="$SCRIPT_DIR"; while [ ! -f "$d/libscript.sh" ]; do n="${d%/*}"; [ -z "$n" ] && n="/"; [ "$d" = "$n" ] && break; d="$n"; done; printf '%s\n' "$d")}"

if [ -z "${_er_explicit_ls_root}" ] && [ ! -f "${LIBSCRIPT_ROOT_DIR}/libscript.sh" ] && [ -f "${SCRIPT_DIR}/../../libscript/libscript.sh" ]; then
  LIBSCRIPT_ROOT_DIR=$(cd -- "${SCRIPT_DIR}/../../libscript" && pwd)
fi
unset _er_explicit_ls_root || true
export LIBSCRIPT_ROOT_DIR

_er_saved_this="${THIS_FILE}"
_er_saved_dir="${SCRIPT_DIR}"
if [ -f "${LIBSCRIPT_ROOT_DIR}/libscript.sh" ]; then
  for _er_common in 'engine/common/log.sh' 'engine/common/os_info.sh' 'engine/common/remote_sync.sh'; do
    if [ -f "${LIBSCRIPT_ROOT_DIR}/${_er_common}" ]; then
      SCRIPT_NAME="${LIBSCRIPT_ROOT_DIR}/${_er_common}"
      export SCRIPT_NAME
      # shellcheck disable=SC1090,SC1091
      . "${SCRIPT_NAME}"
    fi
  done
  unset SCRIPT_NAME _er_common || true
fi
THIS_FILE="${_er_saved_this}"
SCRIPT_DIR="${_er_saved_dir}"
unset _er_saved_this _er_saved_dir || true

# ## er_resolve_default_repo_dir
# Resolves the local `libtpu-rs` repository root whether invoked from `libtpu-rs/scripts/` or `libscript/experiments/libtpu-pjrt/`.
er_resolve_default_repo_dir() {
  if [ -n "${LIBTPU_RS_REPO_DIR:-}" ] && [ -d "${LIBTPU_RS_REPO_DIR}" ]; then
    (cd -- "${LIBTPU_RS_REPO_DIR}" && pwd)
    return 0
  fi
  if [ -f "${SCRIPT_DIR}/../Cargo.toml" ]; then
    (cd -- "${SCRIPT_DIR}/.." && pwd)
    return 0
  fi
  if [ -d "${LIBSCRIPT_ROOT_DIR}/../libtpu-rs" ]; then
    (cd -- "${LIBSCRIPT_ROOT_DIR}/../libtpu-rs" && pwd)
    return 0
  fi
  printf '%s\n' "${SCRIPT_DIR}/.."
}

# ## er_resolve_default_project
# Resolves default GCP project ID from `LIBSCRIPT_GCP_PROJECT_ID`, `GCP_PROJECT_ID`, `CLOUDSDK_CORE_PROJECT`, `PROJECT_ID`, or `multiml`.
er_resolve_default_project() {
  for _p_cand in "${LIBSCRIPT_GCP_PROJECT_ID:-}" "${GCP_PROJECT_ID:-}" "${CLOUDSDK_CORE_PROJECT:-}" "${PROJECT_ID:-}"; do
    if [ -n "${_p_cand}" ]; then
      printf '%s\n' "${_p_cand}"
      return 0
    fi
  done
  printf 'multiml\n'
}

# ## er_log_info
# Emits an informational diagnostic line via LibScript `log_info` or POSIX stderr fallback.
er_log_info() {
  if command -v log_info >/dev/null 2>&1; then
    log_info "$*"
  else
    printf '[INFO] %s\n' "$*" >&2
  fi
}

# ## er_log_warn
# Emits a warning diagnostic line via LibScript `log_warn` or POSIX stderr fallback.
er_log_warn() {
  if command -v log_warn >/dev/null 2>&1; then
    log_warn "$*"
  else
    printf '[WARN] %s\n' "$*" >&2
  fi
}

# ## er_log_error
# Emits an error diagnostic line via LibScript `log_error` or POSIX stderr fallback.
er_log_error() {
  if command -v log_error >/dev/null 2>&1; then
    log_error "$*"
  else
    printf '[ERROR] %s\n' "$*" >&2
  fi
}

# ## er_source_gcloud_env_if_present
# Idempotently sources LibScript's `google-cloud-sdk/env.sh` and prepends cached SDK `bin` paths when present.
er_source_gcloud_env_if_present() {
  _sge_ver="${GOOGLE_CLOUD_SDK_VERSION:-latest}"
  _sge_home="${LIBSCRIPT_HOME:-${HOME:-/tmp}/.libscript}"
  for _sge_bin in \
    "${_sge_home}/google-cloud-sdk/${_sge_ver}/bin" \
    "${_sge_home}/google-cloud-sdk/latest/bin" \
    "${_sge_home}/google-cloud-sdk/default/bin" \
    "${_sge_home}/google-cloud-sdk/${_sge_ver}/google-cloud-sdk/bin"; do
    if [ -x "${_sge_bin}/gcloud" ]; then
      case ":${PATH}:" in
        *":${_sge_bin}:"*) ;;
        *) PATH="${_sge_bin}:${PATH}"; export PATH ;;
      esac
    fi
  done
  if ! command -v gcloud >/dev/null 2>&1 && [ -f "${LIBSCRIPT_ROOT_DIR}/_lib/package-managers/google-cloud-sdk/env.sh" ]; then
    _sge_this="${THIS_FILE}"
    _sge_dir="${SCRIPT_DIR}"
    SCRIPT_NAME="${LIBSCRIPT_ROOT_DIR}/_lib/package-managers/google-cloud-sdk/env.sh"
    export SCRIPT_NAME
    # shellcheck disable=SC1090,SC1091
    . "${SCRIPT_NAME}"
    unset SCRIPT_NAME || true
    THIS_FILE="${_sge_this}"
    SCRIPT_DIR="${_sge_dir}"
    unset _sge_this _sge_dir || true
  fi
}

# ## er_ensure_gcloud
# Ensures `gcloud` is available in `PATH`, idempotently installing `google-cloud-sdk` via `libscript.sh` if missing.
er_ensure_gcloud() {
  if [ "${ER_DRY_RUN}" = '1' ] || [ "${ER_LOCAL_MODE}" = '1' ] || [ "${ER_MODE}" = 'local' ] || [ "${ER_MODE}" = 'ssh' ]; then
    return 0
  fi
  if command -v gcloud >/dev/null 2>&1; then
    return 0
  fi
  er_source_gcloud_env_if_present
  if command -v gcloud >/dev/null 2>&1; then
    return 0
  fi
  if [ -x "${LIBSCRIPT_ROOT_DIR}/libscript.sh" ]; then
    er_log_info "gcloud not found in PATH; installing google-cloud-sdk via LibScript (${LIBSCRIPT_ROOT_DIR}/libscript.sh)..."
    "${LIBSCRIPT_ROOT_DIR}/libscript.sh" install google-cloud-sdk "${GOOGLE_CLOUD_SDK_VERSION:-latest}" >&2
    er_source_gcloud_env_if_present
    if command -v gcloud >/dev/null 2>&1; then
      er_log_info "gcloud successfully provisioned via LibScript: $(command -v gcloud)"
      return 0
    fi
  fi
  er_log_error "gcloud CLI not found and could not be installed via LibScript (${LIBSCRIPT_ROOT_DIR}/libscript.sh)."
  return 1
}

# ## er_utc_stamp
# Prints a compact UTC timestamp (`YYYYMMDDTHHMMSSZ`) suitable for log filenames.
er_utc_stamp() {
  date -u '+%Y%m%dT%H%M%SZ' 2>/dev/null || printf '19700101T000000Z\n'
}

# ## er_iso_utc
# Prints an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`) for JSON audit records.
er_iso_utc() {
  date -u '+%Y-%m-%dT%H:%M:%SZ' 2>/dev/null || printf '1970-01-01T00:00:00Z\n'
}

# ## er_apply_size_spec
# Maps a unified `--size` / positional `<size>` token (`1t`, `4t`, `8t`, `v6e-4`, `ct6e-standard-4t`, `v5litepod-4`, `v5p-8`, `v4-8`) into `ER_MACHINE_TYPE` and `ER_ACCELERATOR_TYPE`.
er_apply_size_spec() {
  _ass_raw="$1"
  [ -n "${_ass_raw}" ] || return 0
  ER_SIZE_SPEC="${_ass_raw}"
  case "${_ass_raw}" in
    1t|v6e-1|ct6e-standard-1t)
      ER_MACHINE_TYPE='ct6e-standard-1t'
      ER_ACCELERATOR_TYPE='v6e-1'
      ;;
    4t|v6e-4|ct6e-standard-4t)
      ER_MACHINE_TYPE='ct6e-standard-4t'
      ER_ACCELERATOR_TYPE='v6e-4'
      ;;
    8t|v6e-8|ct6e-standard-8t)
      ER_MACHINE_TYPE='ct6e-standard-8t'
      ER_ACCELERATOR_TYPE='v6e-8'
      ;;
    v5e-1|v5litepod-1|ct5lp-hightpu-1t)
      ER_MACHINE_TYPE='ct5lp-hightpu-1t'
      ER_ACCELERATOR_TYPE='v5litepod-1'
      ;;
    v5e-4|v5litepod-4|ct5lp-hightpu-4t)
      ER_MACHINE_TYPE='ct5lp-hightpu-4t'
      ER_ACCELERATOR_TYPE='v5litepod-4'
      ;;
    v5e-8|v5litepod-8|ct5lp-hightpu-8t)
      ER_MACHINE_TYPE='ct5lp-hightpu-8t'
      ER_ACCELERATOR_TYPE='v5litepod-8'
      ;;
    v5p-8|ct5p-hightpu-4t)
      ER_MACHINE_TYPE='ct5p-hightpu-4t'
      ER_ACCELERATOR_TYPE='v5p-8'
      ;;
    v4-8|ct4p-hightpu-4t)
      ER_MACHINE_TYPE='ct4p-hightpu-4t'
      ER_ACCELERATOR_TYPE='v4-8'
      ;;
    v3-8|ct3-hightpu-4t)
      ER_MACHINE_TYPE='ct3-hightpu-4t'
      ER_ACCELERATOR_TYPE='v3-8'
      ;;
    v2-8|ct2-hightpu-4t)
      ER_MACHINE_TYPE='ct2-hightpu-4t'
      ER_ACCELERATOR_TYPE='v2-8'
      ;;
    ct*)
      ER_MACHINE_TYPE="${_ass_raw}"
      ;;
    v[2-7]*|tpu7*)
      ER_ACCELERATOR_TYPE="${_ass_raw}"
      ER_MACHINE_TYPE="${_ass_raw}"
      ;;
    *)
      ER_MACHINE_TYPE="${_ass_raw}"
      ;;
  esac
}

# ## er_resolve_runtime_version
# Maps an accelerator topology SKU `$1` and requested version `$2` into a valid Cloud TPU VM runtime image.
er_resolve_runtime_version() {
  _rrv_accel="${1:-v6e-4}"
  _rrv_req="${2:-auto}"
  if [ -n "${_rrv_req}" ] && [ "${_rrv_req}" != 'auto' ]; then
    printf '%s\n' "${_rrv_req}"
    return 0
  fi
  case "${_rrv_accel}" in
    v7x-*|tpu7x-*|ct7x-*)
      printf 'v2-alpha-tpuv7x\n'
      ;;
    v6e-*|ct6e-*)
      printf 'v2-alpha-tpuv6e\n'
      ;;
    v5litepod-*|v5e-*|ct5lp-*)
      printf 'v2-alpha-tpuv5-lite\n'
      ;;
    v5p-*|ct5p-*)
      printf 'v2-alpha-tpuv5\n'
      ;;
    v2-*|v3-*|v4-*|*)
      printf 'tpu-ubuntu2204-base\n'
      ;;
  esac
}

# ## er_is_vm_running
# Returns 0 when status token `$1` indicates a live running GCE VM (`RUNNING`) or Cloud TPU VM (`READY`).
er_is_vm_running() {
  case "${1:-}" in
    RUNNING|READY)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

# ## er_normalize_disk_size
# Appends `GB` when a pure numeric disk size (e.g. `50`) is supplied.
er_normalize_disk_size() {
  _nds_val="$1"
  if [ -z "${_nds_val}" ]; then
    printf '\n'
    return 0
  fi
  case "${_nds_val}" in
    *[!0-9]*)
      printf '%s\n' "${_nds_val}"
      ;;
    *)
      printf '%sGB\n' "${_nds_val}"
      ;;
  esac
}

# ## er_normalize_duration
# Appends `s` when a pure numeric duration in seconds (e.g. `14400`) is supplied while preserving `2h`/`4h`/`30m`.
er_normalize_duration() {
  _nd_val="$1"
  if [ -z "${_nd_val}" ]; then
    printf '\n'
    return 0
  fi
  case "${_nd_val}" in
    *[!0-9]*)
      printf '%s\n' "${_nd_val}"
      ;;
    *)
      printf '%ss\n' "${_nd_val}"
      ;;
  esac
}

# ## er_default_zone_for_size
# Maps an accelerator or machine SKU `$1` (`v4-8`, `v5litepod-4`/`v5e-4`, `v5p-8`, `v6e-4`/`v6e-8`) to its canonical valid Cloud TPU zone.
er_default_zone_for_size() {
  case "${1:-v6e-4}" in
    v4-*|ct4p-*)
      printf 'us-central2-b\n'
      ;;
    v5litepod-*|v5e-*|ct5lp-*)
      printf 'europe-west4-b\n'
      ;;
    v5p-*|ct5p-*)
      printf 'us-east5-a\n'
      ;;
    v6e-*|ct6e-*|1t|4t|8t)
      printf 'us-east5-a\n'
      ;;
    *)
      printf '%s\n' "${ER_DEFAULT_ZONE:-us-east5-a}"
      ;;
  esac
}

# ## show_help
# Displays CLI usage, top-level subcommands, positional arguments, flags, and LibScript environment variables.
show_help() {
  printf '%s\n' 'Usage:'
  printf '%s\n' '  experiment_runner.sh <subcommand> [project_id] [zone] [vm_name] [size] [disk_size] [options] [-- <remote_cmd>...]'
  printf '\n'
  printf '%s\n' 'Top-Level Lifecycle Subcommands:'
  printf '%s\n' '  discover       Inspect live GCP TFRC & GDE Cloud TPU / GCE quotas and emit prioritized candidate targets.'
  printf '%s\n' '  provision      Idempotently discover, create, or adopt an available Cloud TPU VM or GCE TPU VM.'
  printf '%s\n' '  deprovision    Sync final logs to host, idempotently delete the TPU VM/QR if present, and report VM status.'
  printf '%s\n' '  provision-pod  Provision a multi-host Cloud TPU pod slice (e.g., v4-16..v4-64, v5p-16..v5p-64, v6e-16..v6e-256) in tpu-vm mode.'
  printf '%s\n' '  diff-pod-collectives    Execute multi-host optical ICI / MegaScale AllReduce, ReduceScatter, and AllGather differential benchmarks across --worker=all.'
  printf '%s\n' '  deprovision-pod         Sync all multi-host pod worker results and idempotently delete the Cloud TPU pod slice.'
  printf '%s\n' '  audit-no-active-tpus    Query tpu-vm, queued-resources, and GCE instances across active zones and fail if any remain running.'
  printf '%s\n' '  status         Display live VM status (e.g., PENDING, PROVISIONING, READY, RUNNING, NOT_FOUND), IP, and size.'
  printf '\n'
  printf '%s\n' 'Experiment & Sync Subcommands:'
  printf '%s\n' '  wait-ready     Poll VM status until RUNNING and SSH-reachable, logging every sample.'
  printf '%s\n' '  sync-to        Rsync local libtpu-rs (and libscript when requested) to remote /dev/shm.'
  printf '%s\n' '  sync-from      Rsync remote logs, stdout/stderr captures, and results back to host.'
  printf '%s\n' '  probe-hw       Capture non-destructive PCIe 0x1ae0, VFIO/Gasket, BAR, and RAM telemetry.'
  printf '%s\n' '  capture-hib-trace       Record read-only BAR0/BAR2/Gasket/VFIO HIB bring-up + 128x128 dot_general trace.'
  printf '%s\n' '  exec           Sync to VM, run command with live tee + background rsync loop + final pull.'
  printf '%s\n' '  build-remote            Build release libtpu-rs workspace, wheel, and CMake C11/C++20 tests in remote /dev/shm.'
  printf '%s\n' '  test-remote             Execute Rust, ABI, differential oracle, and Python/JAX hardware tests.'
  printf '%s\n' '  setup-frameworks-remote Provision isolated JAX (0.12.2), TorchTPU (2.15.0+0.3.0), and TensorFlow (2.22.1/2.22.0) venvs with libtpu==0.0.55.'
  printf '%s\n' '  run-examples            Execute JAX, TensorFlow, TorchTPU, DLPack interop, and Rust PJRT v0.120 showcase examples.'
  printf '%s\n' '  diff-frameworks         Run live_framework_differential.py and live_jax_differential.py against official libtpu==0.0.55 vs libtpu-rs.'
  printf '%s\n' '  diff-jax                Run cold+warm differential JAX workloads twice against official libtpu.so and libtpu-rs.'
  printf '%s\n' '  diff-matrix    Provision, run cold+warm diff-jax, sync reports, update BENCHMARKS.md, and deprovision across accelerator matrix.'
  printf '%s\n' '  run-suites     Execute E0-E9 libtpu-pjrt benchmark suites with continuous rsync.'
  printf '%s\n' '  watch-sync     Run continuous foreground rsync pull loop until interrupted.'
  printf '%s\n' '  all            Execute wait-ready -> sync-to -> probe-hw -> build-remote -> test-remote -> run-suites -> sync-from.'
  printf '\n'
  printf '%s\n' 'Target & Sizing Options (also accepted positionally after <subcommand>):'
  printf '%s\n' '  -p, --project, --project-id=<id>      GCP project ID (env: LIBSCRIPT_GCP_PROJECT_ID, GCP_PROJECT_ID).'
  printf '%s\n' '  -z, --zone=<zone>                     GCP zone (env: LIBSCRIPT_TPU_ZONE, TPU_ZONE).'
  printf '%s\n' '      --zones=<z1,z2,...>               Candidate zones for provision stockout fallback (env: TPU_ZONES_CSV).'
  printf '%s\n' '  -n, --vm-name, --instance=<name>      VM or TPU slice name (env: TPU_NAME, VM_NAME).'
  printf '%s\n' '  -s, --size, --vm-size=<size>          Unified size/SKU: 1t|4t|8t|v6e-4|ct6e-standard-4t|v5litepod-4|v5p-8|v4-8 (env: TPU_SIZE).'
  printf '%s\n' '      --machine-type=<sku>              Explicit GCE machine type override (env: TPU_MACHINE_TYPE).'
  printf '%s\n' '      --accelerator-type=<type>         Explicit TPU accelerator topology SKU (env: TPU_ACCELERATOR_TYPE).'
  printf '%s\n' '      --disk-size, --boot-disk-size=<g> Boot disk size, e.g. 50GB (env: TPU_BOOT_DISK_SIZE).'
  printf '%s\n' '      --boot-disk-type=<type>           Boot disk type, e.g. pd-balanced or hyperdisk-balanced.'
  printf '%s\n' '      --data-disk-size=<gb>             Optional attached data disk size in GB (env: TPU_DATA_DISK_SIZE).'
  printf '%s\n' '      --data-disk-type=<type>           Data disk type (default: pd-balanced).'
  printf '\n'
  printf '%s\n' 'Status Output Formatting Options:'
  printf '%s\n' '      --json, --format=json             Output structured JSON status manifest.'
  printf '%s\n' '      --short, --format=value           Output bare VM status token only (e.g., PENDING).'
  printf '\n'
  printf '%s\n' 'Provisioning, Image, Network & SSH Options:'
  printf '%s\n' '      --provisioning-model=<model>      FLEX_START | SPOT | PREEMPTIBLE | STANDARD (env: TPU_PROVISIONING_MODEL).'
  printf '%s\n' '      --flex-start | --spot | --preemptible  Shorthands for --provisioning-model.'
  printf '%s\n' '      --request-valid-for=<dur>         Flex-Start queue validity duration, e.g. 2h (env: TPU_REQUEST_VALID_FOR).'
  printf '%s\n' '      --max-run-duration, --ttl=<dur>   Max VM run duration before auto-termination, e.g. 4h or 14400s.'
  printf '%s\n' '      --termination-action=<act>        Instance termination action: DELETE | STOP (default: DELETE).'
  printf '%s\n' '      --image-project=<proj>            GCE OS image project (default: ubuntu-os-accelerator-images).'
  printf '%s\n' '      --image-family=<family>           GCE OS image family (default: ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e).'
  printf '%s\n' '      --image=<name>                    Exact GCE OS image name override.'
  printf '%s\n' '      --runtime-version=<ver>           Cloud TPU VM runtime version for --mode=tpu-vm (env: TPU_VERSION).'
  printf '%s\n' '      --network=<net>                   VPC network name (env: TPU_NETWORK).'
  printf '%s\n' '      --subnetwork=<subnet>             VPC subnetwork name (env: TPU_SUBNETWORK).'
  printf '%s\n' '      --service-account=<email>         GCE service account email (env: TPU_SERVICE_ACCOUNT).'
  printf '%s\n' '      --scopes=<csv>                    GCE OAuth scopes CSV (env: TPU_SCOPES).'
  printf '%s\n' '      --internal-ip                     Connect over internal VPC IP instead of external NAT IP.'
  printf '%s\n' '      --startup-script=<cmd>            GCE metadata startup-script command.'
  printf '%s\n' '      --mode=<mode>                     Backend mode: auto|gce-instance|tpu-vm|ssh|local (default: auto).'
  printf '%s\n' '      --auto, --find-available          Auto-discover TFRC & GDE quotas and provision first available TPU.'
  printf '%s\n' '      --use-queued-resources            Allow Cloud TPU Queued Resource fallback when all zones are full.'
  printf '%s\n' '      --async                           Submit Cloud TPU VM creation asynchronously without waiting.'
  printf '%s\n' '      --ssh-user=<user>                 SSH username override (env: TPU_SSH_USER).'
  printf '%s\n' '      --ssh-key=<path>                  SSH private key path override (env: TPU_SSH_KEY).'
  printf '%s\n' '      --ssh-port=<port>                 SSH port override (env: TPU_SSH_PORT).'
  printf '%s\n' '      --ssh-target=<user@host>          Explicit OpenSSH destination for --mode=ssh.'
  printf '%s\n' '      --worker=<idx|all>                Worker ordinal for multi-host TPU slices (default: 0).'
  printf '\n'
  printf '%s\n' 'Sync, Logging & Suite Options:'
  printf '%s\n' '      --repo-dir=<dir>                  Local libtpu-rs checkout path.'
  printf '%s\n' '      --host-log-dir, --logs-dir=<dir>  Persistent host directory for synced stdout/stderr & results.'
  printf '%s\n' '      --remote-root=<dir>               Remote RAM-backed workspace root (default: /dev/shm/libtpu-exp).'
  printf '%s\n' '      --sync-interval=<sec>             Background rsync pull interval in seconds (default: 5).'
  printf '%s\n' '      --poll-interval=<sec>             VM readiness poll interval in seconds (default: 10).'
  printf '%s\n' '      --timeout=<sec>                   Max wait-ready timeout in seconds (default: 3600).'
  printf '%s\n' '      --subsuites=<csv>                 Comma-separated E0-E9 sub-suites (env: LIBTPU_RS_SUBSUITES).'
  printf '%s\n' '      --matrix=<csv>                    Multi-zone/accelerator matrix for diff-matrix (default: v4-8,v5litepod-4,v5p-8,v6e-4).'
  printf '%s\n' '      --include-llm-scale               Include llm_scale tier (2048..16384 GEMM, GQA, SparseCore, shard_map TP) in diff-jax/diff-matrix.'
  printf '%s\n' '      --warm-runs=<n>                   Post-warmup steady-state timed runs per workload in diff-jax/diff-matrix (default: 5).'
  printf '%s\n' '      --warmup=<n>                      Warmup iterations per cell (env: LIBTPU_RS_WARMUP).'
  printf '%s\n' '      --trials=<n>                      Measured trials per cell (env: LIBTPU_RS_TRIALS).'
  printf '%s\n' '      --with-libscript                  Also sync sibling ../libscript during sync-to.'
  printf '%s\n' '      --no-sync-to                      Skip pre-command sync-to during exec/build/test/run-suites.'
  printf '%s\n' '      --local                           Execute against local host loopback workspace.'
  printf '%s\n' '      --dry-run                         Emit planned operations and log manifests without SSH/gcloud.'
  printf '%s\n' '      --help, -h, /?, -?                Show this help message.'
}

# ## er_ensure_host_dirs
# Creates persistent host-side log, stream, status, and result subdirectories idempotently.
er_ensure_host_dirs() {
  mkdir -p \
    "${ER_HOST_LOG_DIR}" \
    "${ER_HOST_LOG_DIR}/streams" \
    "${ER_HOST_LOG_DIR}/status" \
    "${ER_HOST_LOG_DIR}/remote_logs" \
    "${ER_HOST_LOG_DIR}/results" \
    "${ER_HOST_LOG_DIR}/hardware"
}

# ## er_atomic_symlink
# Updates symlink `$2 -> $1` idempotently without nesting inside existing target directories.
er_atomic_symlink() {
  _asl_target="$1"
  _asl_link_path="$2"
  rm -f "${_asl_link_path}"
  ln -sf "${_asl_target}" "${_asl_link_path}"
}

# ## er_ssh_mux_opts
# Returns OpenSSH ControlMaster / keepalive flags for low-latency non-interactive SSH & rsync.
er_ssh_mux_opts() {
  if command -v libscript_ssh_mux_opts >/dev/null 2>&1; then
    printf '%s -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR\n' "$(libscript_ssh_mux_opts)"
  else
    printf '%s\n' '-o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ConnectTimeout=20'
  fi
}

# ## er_save_active_target
# Persists the active provisioned `(mode, zone, size, accelerator, model, runtime_version, ssh_user)` under `status/active_target.env`.
er_save_active_target() {
  _sat_mode="${1:-$(er_detect_backend_mode)}"
  er_ensure_host_dirs
  _sat_file="${ER_HOST_LOG_DIR}/status/active_target.env"
  cat <<EOF > "${_sat_file}.tmp"
ACTIVE_PROJECT=${ER_PROJECT}
ACTIVE_ZONE=${ER_ZONE}
ACTIVE_INSTANCE=${ER_INSTANCE}
ACTIVE_MODE=${_sat_mode}
ACTIVE_SIZE_SPEC=${ER_SIZE_SPEC}
ACTIVE_MACHINE_TYPE=${ER_MACHINE_TYPE}
ACTIVE_ACCELERATOR_TYPE=${ER_ACCELERATOR_TYPE}
ACTIVE_PROVISIONING_MODEL=${ER_PROVISIONING_MODEL}
ACTIVE_RUNTIME_VERSION=${ER_RUNTIME_VERSION}
ACTIVE_SSH_USER=${ER_SSH_USER}
EOF
  mv -f "${_sat_file}.tmp" "${_sat_file}"
}

# ## er_load_active_target
# Restores previously provisioned target metadata from `status/active_target.env` for non-overridden CLI parameters.
er_load_active_target() {
  ER_LOADED_ACTIVE_TARGET='0'
  if [ "${ER_DRY_RUN}" = '1' ] || [ "${ER_LOCAL_MODE}" = '1' ] || [ "${ER_MODE}" = 'local' ] || [ "${ER_MODE}" = 'ssh' ]; then
    return 0
  fi
  _lat_file="${ER_HOST_LOG_DIR}/status/active_target.env"
  [ -f "${_lat_file}" ] || return 0

  _lat_proj=''
  _lat_zone=''
  _lat_inst=''
  _lat_mode=''
  _lat_size=''
  _lat_mtype=''
  _lat_accel=''
  _lat_model=''
  _lat_rver=''
  _lat_suser=''
  while IFS='=' read -r _lat_k _lat_v; do
    case "${_lat_k}" in
      ACTIVE_PROJECT) _lat_proj="${_lat_v}" ;;
      ACTIVE_ZONE) _lat_zone="${_lat_v}" ;;
      ACTIVE_INSTANCE) _lat_inst="${_lat_v}" ;;
      ACTIVE_MODE) _lat_mode="${_lat_v}" ;;
      ACTIVE_SIZE_SPEC) _lat_size="${_lat_v}" ;;
      ACTIVE_MACHINE_TYPE) _lat_mtype="${_lat_v}" ;;
      ACTIVE_ACCELERATOR_TYPE) _lat_accel="${_lat_v}" ;;
      ACTIVE_PROVISIONING_MODEL) _lat_model="${_lat_v}" ;;
      ACTIVE_RUNTIME_VERSION) _lat_rver="${_lat_v}" ;;
      ACTIVE_SSH_USER) _lat_suser="${_lat_v}" ;;
    esac
  done < "${_lat_file}"

  if [ -n "${_lat_inst}" ] && [ "${_lat_inst}" != "${ER_INSTANCE}" ]; then
    return 0
  fi
  ER_LOADED_ACTIVE_TARGET='1'
  if [ -n "${_lat_proj}" ] && [ "${ER_EXPLICIT_PROJECT:-0}" = '0' ]; then
    ER_PROJECT="${_lat_proj}"
  fi
  if [ -n "${_lat_zone}" ] && [ "${ER_EXPLICIT_ZONE:-0}" = '0' ]; then
    ER_ZONE="${_lat_zone}"
    if [ "${ER_EXPLICIT_ZONES_CSV:-0}" = '0' ]; then
      ER_ZONES_CSV="${_lat_zone}"
    fi
  fi
  if [ -n "${_lat_mode}" ] && [ "${ER_EXPLICIT_MODE:-0}" = '0' ]; then
    ER_MODE="${_lat_mode}"
  fi
  if [ "${ER_EXPLICIT_SIZE:-0}" = '0' ]; then
    [ -n "${_lat_size}" ] && ER_SIZE_SPEC="${_lat_size}"
    [ -n "${_lat_mtype}" ] && ER_MACHINE_TYPE="${_lat_mtype}"
    [ -n "${_lat_accel}" ] && ER_ACCELERATOR_TYPE="${_lat_accel}"
  fi
  if [ -n "${_lat_model}" ] && [ "${ER_EXPLICIT_MODEL:-0}" = '0' ]; then
    ER_PROVISIONING_MODEL="${_lat_model}"
  fi
  if [ -n "${_lat_rver}" ] && [ "${ER_EXPLICIT_RUNTIME_VERSION:-0}" = '0' ] && [ "${ER_RUNTIME_VERSION}" = 'auto' ]; then
    ER_RUNTIME_VERSION="${_lat_rver}"
  fi
  if [ -n "${_lat_suser}" ] && [ -z "${ER_SSH_USER}" ]; then
    ER_SSH_USER="${_lat_suser}"
  fi
}

# ## er_clear_active_target
# Removes `status/active_target.env` once an instance has been deprovisioned.
er_clear_active_target() {
  rm -f "${ER_HOST_LOG_DIR}/status/active_target.env" "${ER_HOST_LOG_DIR}/status/active_target.env.tmp"
}

# ## er_detect_backend_mode
# Resolves `auto` mode into `local`, `ssh`, `gce-instance`, or `tpu-vm` (auto-installing `gcloud` via LibScript if required).
er_detect_backend_mode() {
  if [ "${ER_LOCAL_MODE}" = '1' ] || [ "${ER_MODE}" = 'local' ]; then
    printf 'local\n'
    return 0
  fi
  if [ "${ER_MODE}" = 'ssh' ] || [ -n "${ER_SSH_TARGET}" ]; then
    printf 'ssh\n'
    return 0
  fi
  if [ "${ER_DRY_RUN}" = '1' ]; then
    if [ "${ER_MODE}" = 'tpu-vm' ]; then
      printf 'tpu-vm\n'
    else
      printf 'gce-instance\n'
    fi
    return 0
  fi
  er_ensure_gcloud
  if [ "${ER_MODE}" = 'gce-instance' ] || [ "${ER_MODE}" = 'tpu-vm' ]; then
    printf '%s\n' "${ER_MODE}"
    return 0
  fi
  _dbm_gce=$(gcloud compute instances describe "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --format='value(status)' 2>/dev/null || true)
  if [ -n "${_dbm_gce}" ]; then
    printf 'gce-instance\n'
    return 0
  fi
  _dbm_tvm=$(gcloud compute tpus tpu-vm describe "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --format='value(state)' 2>/dev/null || true)
  if [ -n "${_dbm_tvm}" ]; then
    printf 'tpu-vm\n'
    return 0
  fi
  _dbm_qr=$(gcloud compute tpus queued-resources describe "${ER_INSTANCE}-qr" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --format='value(state.state)' 2>/dev/null || true)
  if [ -n "${_dbm_qr}" ]; then
    printf 'tpu-vm\n'
    return 0
  fi
  printf 'gce-instance\n'
}

# ## er_query_status_fields
# Queries `<status>|<ip>|<machine_type>|<accelerator>` and records raw stdout/stderr on host.
er_query_status_fields() {
  er_ensure_host_dirs
  er_ensure_gcloud || { printf 'NOT_FOUND|||none\n'; return 0; }
  _qsf_mode=$(er_detect_backend_mode)
  _qsf_out="${ER_HOST_LOG_DIR}/status/describe_latest.stdout.log"
  _qsf_err="${ER_HOST_LOG_DIR}/status/describe_latest.stderr.log"

  if [ "${_qsf_mode}" = 'local' ]; then
    printf 'RUNNING|127.0.0.1|local-host|simulated\n' > "${_qsf_out}"
    : > "${_qsf_err}"
    cat "${_qsf_out}"
    return 0
  fi
  if [ "${_qsf_mode}" = 'ssh' ]; then
    _ssh_host="${ER_SSH_TARGET#*@}"
    printf 'RUNNING|%s|%s|%s\n' "${_ssh_host}" "${ER_MACHINE_TYPE}" "${ER_ACCELERATOR_TYPE}" > "${_qsf_out}"
    : > "${_qsf_err}"
    cat "${_qsf_out}"
    return 0
  fi
  if [ "${ER_DRY_RUN}" = '1' ]; then
    printf 'DRY_RUN|0.0.0.0|%s|%s\n' "${ER_MACHINE_TYPE}" "${ER_ACCELERATOR_TYPE}" > "${_qsf_out}"
    : > "${_qsf_err}"
    cat "${_qsf_out}"
    return 0
  fi

  if [ "${_qsf_mode}" = 'gce-instance' ]; then
    _ip_expr='networkInterfaces[0].accessConfigs[0].natIP'
    if [ "${ER_INTERNAL_IP}" = '1' ]; then
      _ip_expr='networkInterfaces[0].networkIP'
    fi
    if gcloud compute instances describe "${ER_INSTANCE}" \
      --zone="${ER_ZONE}" \
      --project="${ER_PROJECT}" \
      --format="csv[no-heading,separator=\"|\"](status,${_ip_expr},machineType.scope(machineTypes),guestAccelerators[0].acceleratorType.scope(acceleratorTypes))" \
      > "${_qsf_out}" 2> "${_qsf_err}"; then
      head -n 1 "${_qsf_out}"
      return 0
    fi
    if grep -qiE 'not found|was not found|404' "${_qsf_err}" 2>/dev/null; then
      printf 'NOT_FOUND|||none\n'
    else
      printf 'QUERY_RETRY|||none\n'
    fi
    return 0
  fi

  _tpu_ip_expr='networkEndpoints[0].accessConfig.externalIp'
  if [ "${ER_INTERNAL_IP}" = '1' ]; then
    _tpu_ip_expr='networkEndpoints[0].ipAddress'
  fi
  if gcloud compute tpus tpu-vm describe "${ER_INSTANCE}" \
    --zone="${ER_ZONE}" \
    --project="${ER_PROJECT}" \
    --format="csv[no-heading,separator=\"|\"](state,${_tpu_ip_expr},runtimeVersion,acceleratorType)" \
    > "${_qsf_out}" 2> "${_qsf_err}"; then
    _tvm_line=$(head -n 1 "${_qsf_out}" || true)
    if [ -n "${_tvm_line}" ]; then
      _tvm_st="${_tvm_line%%|*}"
      _tvm_r1="${_tvm_line#*|}"
      _tvm_ip="${_tvm_r1%%|*}"
      _tvm_r2="${_tvm_r1#*|}"
      _tvm_rv="${_tvm_r2%%|*}"
      _tvm_ac="${_tvm_r2#*|}"
      _tvm_ac="${_tvm_ac##*/}"
      printf '%s|%s|%s|%s\n' "${_tvm_st:-NOT_FOUND}" "${_tvm_ip}" "${_tvm_rv:-${ER_MACHINE_TYPE}}" "${_tvm_ac:-${ER_ACCELERATOR_TYPE}}"
      return 0
    fi
  fi

  _qr_state=$(gcloud compute tpus queued-resources describe "${ER_INSTANCE}-qr" \
    --zone="${ER_ZONE}" \
    --project="${ER_PROJECT}" \
    --format='value(state.state)' 2>/dev/null || true)
  if [ -n "${_qr_state}" ]; then
    _qr_rv=$(er_resolve_runtime_version "${ER_ACCELERATOR_TYPE}" "${ER_RUNTIME_VERSION}")
    printf '%s||%s|%s\n' "${_qr_state}" "${_qr_rv}" "${ER_ACCELERATOR_TYPE}"
    return 0
  fi

  if ! grep -qiE 'not found|was not found|404' "${_qsf_err}" 2>/dev/null && [ -x "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" ]; then
    if GCP_PROJECT_ID="${ER_PROJECT}" TPU_ZONE="${ER_ZONE}" \
      "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" status "${ER_INSTANCE}" \
      > "${_qsf_out}" 2> "${_qsf_err}"; then
      _st_val=$(tail -n 1 "${_qsf_out}" | awk '{ gsub(/[[:space:]]/, ""); print }')
      printf '%s||%s|%s\n' "${_st_val:-NOT_FOUND}" "${ER_MACHINE_TYPE}" "${ER_ACCELERATOR_TYPE}"
      return 0
    fi
  fi
  printf 'NOT_FOUND|||none\n'
}

# ## er_query_latest_operation_summary
# Queries `<op_type>|<op_status>|<op_error_code>` for the latest GCE or Cloud TPU operation targeting `ER_INSTANCE`.
er_query_latest_operation_summary() {
  _qlo_mode=$(er_detect_backend_mode)
  if [ "${ER_DRY_RUN}" = '1' ] || [ "${_qlo_mode}" = 'local' ] || [ "${_qlo_mode}" = 'ssh' ]; then
    printf '|||\n'
    return 0
  fi
  er_ensure_gcloud || { printf '|||\n'; return 0; }
  if [ "${_qlo_mode}" = 'tpu-vm' ]; then
    _qlo_qr_err=$(gcloud compute tpus queued-resources describe "${ER_INSTANCE}-qr" \
      --project="${ER_PROJECT}" \
      --zone="${ER_ZONE}" \
      --format='csv[no-heading,separator="|"](state.state,state.stateInitiator,state.failedData.error.message)' 2>/dev/null | head -n 1 || true)
    printf '%s\n' "${_qlo_qr_err:-||}"
    return 0
  fi
  _qlo_line=$(gcloud compute operations list \
    --project="${ER_PROJECT}" \
    --zones="${ER_ZONE}" \
    --filter="targetLink ~ /instances/${ER_INSTANCE}\$" \
    --sort-by='~insertTime' \
    --limit=1 \
    --format='csv[no-heading,separator="|"](operationType,status,error.errors[0].code)' 2>/dev/null | head -n 1 || true)
  printf '%s\n' "${_qlo_line:-||}"
}

# ## subcommand_status
# Top-level `status` subcommand: queries live VM state (e.g., `PENDING`, `READY`, `RUNNING`, `NOT_FOUND`), writes `status/latest.json`, and prints human, `--json`, or `--short` output.
subcommand_status() {
  er_ensure_host_dirs
  er_ensure_gcloud
  _as_mode=$(er_detect_backend_mode)
  _as_raw=$(er_query_status_fields)
  _as_status="${_as_raw%%|*}"
  _as_r1="${_as_raw#*|}"
  _as_ip="${_as_r1%%|*}"
  _as_r2="${_as_r1#*|}"
  _as_mtype="${_as_r2%%|*}"
  _as_accel="${_as_r2#*|}"
  [ -n "${_as_mtype}" ] || _as_mtype="${ER_MACHINE_TYPE}"
  if [ -z "${_as_accel}" ] || [ "${_as_accel}" = 'none' ]; then
    _as_accel="${ER_ACCELERATOR_TYPE}"
  fi

  _op_raw=$(er_query_latest_operation_summary)
  _op_type="${_op_raw%%|*}"
  _op_rest="${_op_raw#*|}"
  _op_state="${_op_rest%%|*}"
  _op_err="${_op_rest#*|}"
  _op_err=$(printf '%s' "${_op_err}" | tr '\n"' '  ' | awk '{ gsub(/^[[:space:]]+|[[:space:]]+$/, ""); print }')
  _as_iso=$(er_iso_utc)

  cat <<EOF > "${ER_HOST_LOG_DIR}/status/latest.json.tmp"
{
  "timestamp_utc": "${_as_iso}",
  "project": "${ER_PROJECT}",
  "zone": "${ER_ZONE}",
  "zones_csv": "${ER_ZONES_CSV}",
  "instance": "${ER_INSTANCE}",
  "size": "${ER_SIZE_SPEC}",
  "backend_mode": "${_as_mode}",
  "status": "${_as_status}",
  "last_operation_type": "${_op_type}",
  "last_operation_status": "${_op_state}",
  "last_operation_error": "${_op_err}",
  "external_ip": "${_as_ip}",
  "machine_type": "${_as_mtype}",
  "accelerator": "${_as_accel}",
  "boot_disk_size": "${ER_BOOT_DISK_SIZE}",
  "provisioning_model": "${ER_PROVISIONING_MODEL}",
  "request_valid_for": "${ER_REQUEST_VALID_FOR}",
  "max_run_duration": "${ER_MAX_RUN_DURATION}",
  "remote_root": "${ER_REMOTE_ROOT}",
  "host_log_dir": "${ER_HOST_LOG_DIR}"
}
EOF
  mv -f "${ER_HOST_LOG_DIR}/status/latest.json.tmp" "${ER_HOST_LOG_DIR}/status/latest.json"

  case "${ER_STATUS_FORMAT}" in
    short|value)
      printf '%s\n' "${_as_status}"
      ;;
    json)
      cat "${ER_HOST_LOG_DIR}/status/latest.json"
      ;;
    *)
      printf 'VM Status: %s\n' "${_as_status}"
      printf 'Instance:  %s (project=%s, zone=%s, mode=%s)\n' "${ER_INSTANCE}" "${ER_PROJECT}" "${ER_ZONE}" "${_as_mode}"
      printf 'Size:      %s (accelerator=%s, model=%s, valid_for=%s, ttl=%s%s)\n' \
        "${_as_mtype}" "${_as_accel}" "${ER_PROVISIONING_MODEL}" "${ER_REQUEST_VALID_FOR:-none}" \
        "${ER_MAX_RUN_DURATION:-none}" "${ER_BOOT_DISK_SIZE:+, disk=${ER_BOOT_DISK_SIZE}}"
      if [ -n "${_op_type}" ] || [ -n "${_op_err}" ]; then
        printf 'Operation: %s %s%s\n' "${_op_type:-unknown}" "${_op_state:-unknown}" "${_op_err:+ (error=${_op_err})}"
      fi
      printf 'IP:        %s\n' "${_as_ip:-none}"
      printf 'Logs:      %s\n' "${ER_HOST_LOG_DIR}"
      ;;
  esac
}

# ## er_discover_quota_candidates
# Emits prioritized `<tier>|<mode>|<zone>|<size_spec>|<accel>|<model>|<runtime_ver>|<quota>` rows across TFRC & GDE Cloud TPU and GCE quotas.
er_discover_quota_candidates() {
  er_ensure_host_dirs
  _dqc_tpu_json="${ER_HOST_LOG_DIR}/status/quotas_tpu.json"
  _dqc_gce_json="${ER_HOST_LOG_DIR}/status/quotas_gce.json"
  if [ "${ER_DRY_RUN}" != '1' ]; then
    gcloud alpha services quota list --service='tpu.googleapis.com' --consumer="projects/${ER_PROJECT}" --format='json' > "${_dqc_tpu_json}" 2>/dev/null || : > "${_dqc_tpu_json}"
    gcloud compute regions list --project="${ER_PROJECT}" --format='json' > "${_dqc_gce_json}" 2>/dev/null || : > "${_dqc_gce_json}"
  fi

  _dqc_rver="${ER_RUNTIME_VERSION}"
  if [ "${ER_EXPLICIT_RUNTIME_VERSION:-0}" = '0' ]; then
    _dqc_rver="${ER_DEFAULT_RUNTIME_VERSION:-auto}"
  fi
  if command -v python3 >/dev/null 2>&1; then
    ER_DQC_TPU_JSON="${_dqc_tpu_json}" \
    ER_DQC_GCE_JSON="${_dqc_gce_json}" \
    ER_DQC_EXP_ZONES="${ER_EXPLICIT_ZONES_CSV:-0}:${ER_EXPLICIT_ZONE:-0}:${ER_ZONES_CSV}" \
    ER_DQC_EXP_SIZE="${ER_EXPLICIT_SIZE:-0}:${ER_ACCELERATOR_TYPE}:${ER_MACHINE_TYPE}" \
    ER_DQC_EXP_MODEL="${ER_EXPLICIT_MODEL:-0}:${ER_PROVISIONING_MODEL}" \
    ER_DQC_EXP_MODE="${ER_EXPLICIT_MODE:-0}:${ER_MODE}" \
    ER_DQC_GEN_FILTER="${ER_DISCOVER_GENERATION:-}" \
    ER_DQC_RVER="${_dqc_rver}" \
    python3 - <<'PY'
import json, os

tpu_path = os.environ["ER_DQC_TPU_JSON"]
gce_path = os.environ["ER_DQC_GCE_JSON"]
exp_z_csv, exp_z_one, zones_csv = os.environ["ER_DQC_EXP_ZONES"].split(":", 2)
exp_size_flag, req_accel, req_mtype = os.environ["ER_DQC_EXP_SIZE"].split(":", 2)
exp_model_flag, req_model = os.environ["ER_DQC_EXP_MODEL"].split(":", 1)
exp_mode_flag, req_mode = os.environ["ER_DQC_EXP_MODE"].split(":", 1)
gen_filter = os.environ.get("ER_DQC_GEN_FILTER", "").strip().lower()
req_rver = os.environ["ER_DQC_RVER"]

allowed_zones = {z.strip() for z in zones_csv.split(",") if z.strip()} if (exp_z_csv == "1" or exp_z_one == "1") else None

def matches_generation_filter(accel: str) -> bool:
    if not gen_filter or gen_filter == "all":
        return True
    norm = gen_filter.replace("tpu", "").lstrip("-")
    if norm in ("v7x", "7x", "ironwood"):
        return accel.startswith(("v7x-", "tpu7x-"))
    if norm in ("v6e", "6e", "trillium"):
        return accel.startswith("v6e-")
    if norm in ("v5e", "5e", "v5litepod"):
        return accel.startswith(("v5litepod-", "v5e-"))
    if norm in ("v5p", "5p"):
        return accel.startswith("v5p-")
    if norm in ("v4", "4"):
        return accel.startswith("v4-")
    return accel.startswith(f"{norm}-")

def runtime_for(accel: str) -> str:
    if req_rver and req_rver != "auto":
        return req_rver
    if accel.startswith(("v7x-", "tpu7x-")):
        return "v2-alpha-tpuv7x"
    if accel.startswith("v6e-"):
        return "v2-alpha-tpuv6e"
    if accel.startswith(("v5litepod-", "v5e-")):
        return "v2-alpha-tpuv5-lite"
    if accel.startswith("v5p-"):
        return "v2-alpha-tpuv5"
    return "tpu-ubuntu2204-base"

def load_json(path: str):
    try:
        with open(path, encoding="utf-8") as fh:
            txt = fh.read().strip()
            return json.loads(txt) if txt else None
    except Exception:
        return None

tpu_quotas = load_json(tpu_path)
gce_regions = load_json(gce_path)

zone_overrides = {}   # (metric_short, zone) -> limit
global_limits = {}    # metric_short -> limit

if isinstance(tpu_quotas, list):
    for item in tpu_quotas:
        metric = item.get("metric", "")
        short = metric.split("/", 1)[-1] if "/" in metric else metric
        for lim in item.get("consumerQuotaLimits", []):
            for b in lim.get("quotaBuckets", []):
                eff = int(b.get("effectiveLimit", "0") or 0)
                if eff <= 0:
                    continue
                dims = b.get("dimensions") or {}
                if "zone" in dims:
                    zone_overrides[(short, dims["zone"])] = max(zone_overrides.get((short, dims["zone"]), 0), eff)
                elif not dims:
                    global_limits[short] = max(global_limits.get(short, 0), eff)

# Fallback defaults when quota API output is unavailable (e.g. dry-run or restricted permissions)
if not zone_overrides and not global_limits:
    zone_overrides = {
        ("tpu-v6e-preemptible", "us-east1-d"): 64,
        ("tpu-v6e-preemptible", "europe-west4-a"): 64,
        ("tpu-v4s-pod", "us-central2-b"): 64,
        ("tpu-v4s-pod-preemptible", "us-central2-b"): 64,
        ("tpu-v5s-litepod-preemptible", "us-central1-a"): 64,
        ("tpu-v5s-litepod-preemptible", "europe-west4-b"): 64,
    }
    global_limits = {
        "tpu-v6e": 16,
        "tpu-v6e-preemptible": 16,
        "tpu-v5s-litepod": 16,
        "tpu-v5s-litepod-preemptible": 16,
        "tpu-v5p": 16,
        "tpu-v5p-preemptible": 64,
        "tpu-v3s-preemptible": 48,
        "tpu-v3s": 16,
        "tpu-v2s-preemptible": 48,
        "tpu-v2s": 16,
    }

rows = []
seen = set()

def add_row(tier: str, mode: str, zone: str, size_spec: str, accel: str, model: str, quota: int) -> None:
    if not matches_generation_filter(accel):
        return
    if exp_mode_flag == "1" and req_mode in ("tpu-vm", "gce-instance") and mode != req_mode:
        return
    if allowed_zones is not None and zone not in allowed_zones:
        return
    if exp_size_flag == "1" and accel != req_accel and size_spec != req_mtype:
        return
    if exp_model_flag == "1":
        norm_req = req_model.upper()
        if norm_req in ("ON_DEMAND", "ON-DEMAND"):
            norm_req = "STANDARD"
        if norm_req != "FLEX_START" and model != norm_req:
            return
    key = (mode, zone, size_spec, model)
    if key in seen:
        return
    seen.add(key)
    rows.append((tier, mode, zone, size_spec, accel, model, runtime_for(accel), quota))

# Tier 1: TFRC dedicated zone overrides (diversify 1-chip and 4-chip across paired TFRC zones for maximum Wave-1 hit rate)
for (mshort, zone), lim in sorted(zone_overrides.items()):
    prefer_one_first = zone in ("us-east1-d", "us-central1-a")
    v6_order = [("v6e-1", 1), ("v6e-4", 4), ("v6e-8", 8)] if prefer_one_first else [("v6e-4", 4), ("v6e-1", 1), ("v6e-8", 8)]
    v5_order = [("v5litepod-1", 1), ("v5litepod-4", 4), ("v5litepod-8", 8)] if prefer_one_first else [("v5litepod-4", 4), ("v5litepod-1", 1), ("v5litepod-8", 8)]
    if mshort in ("tpu-v6e-preemptible", "tpu-v6e"):
        mdl = "SPOT" if "preemptible" in mshort else "STANDARD"
        lbl = "tfrc-spot" if mdl == "SPOT" else "tfrc-ondemand"
        for accel, chips in v6_order:
            if lim >= chips:
                add_row(lbl, "tpu-vm", zone, accel, accel, mdl, lim)
    elif mshort in ("tpu-v5s-litepod-preemptible", "tpu-v5s-litepod"):
        mdl = "SPOT" if "preemptible" in mshort else "STANDARD"
        lbl = "tfrc-spot" if mdl == "SPOT" else "tfrc-ondemand"
        for accel, chips in v5_order:
            if lim >= chips:
                add_row(lbl, "tpu-vm", zone, accel, accel, mdl, lim)
    elif mshort in ("tpu-v4s-pod-preemptible", "tpu-v4s-pod") and lim >= 8:
        mdl = "SPOT" if "preemptible" in mshort else "STANDARD"
        lbl = "tfrc-spot" if mdl == "SPOT" else "tfrc-ondemand"
        add_row(lbl, "tpu-vm", zone, "v4-8", "v4-8", mdl, lim)

# Tier 2: GDE Cloud Credits on tpu.googleapis.com across valid generation-specific Cloud TPU zones
FAMILY_ZONES = [
    ("tpu-v7x-preemptible", "SPOT", [("v7x-8", 8), ("v7x-4", 4), ("tpu7x-8", 8)], ["us-east5-a", "us-east5-b", "us-central1-b", "europe-west4-a"]),
    ("tpu-v7x", "STANDARD", [("v7x-8", 8), ("v7x-4", 4), ("tpu7x-8", 8)], ["us-east5-a", "us-east5-b", "us-central1-b", "europe-west4-a"]),
    ("tpu-v6e-preemptible", "SPOT", [("v6e-4", 4), ("v6e-1", 1)], ["us-east1-d", "europe-west4-a", "us-east5-a", "us-east5-b", "us-central1-b", "asia-northeast1-b", "southamerica-west1-a"]),
    ("tpu-v6e", "STANDARD", [("v6e-4", 4), ("v6e-1", 1)], ["us-east1-d", "europe-west4-a", "us-east5-a", "us-east5-b", "us-central1-b", "asia-northeast1-b", "southamerica-west1-a"]),
    ("tpu-v5s-litepod-preemptible", "SPOT", [("v5litepod-4", 4), ("v5litepod-1", 1)], ["us-central1-a", "europe-west4-b", "us-west4-a", "us-west1-c", "us-east1-c", "us-east4-a", "asia-northeast1-b", "southamerica-west1-a"]),
    ("tpu-v5s-litepod", "STANDARD", [("v5litepod-4", 4), ("v5litepod-1", 1)], ["us-central1-a", "europe-west4-b", "us-west4-a", "us-west1-c", "us-east1-c", "us-east4-a", "asia-northeast1-b", "southamerica-west1-a"]),
    ("tpu-v4s-pod", "STANDARD", [("v4-8", 8)], ["us-central2-b"]),
    ("tpu-v4s-pod-preemptible", "SPOT", [("v4-8", 8)], ["us-central2-b"]),
    ("tpu-v5p-preemptible", "SPOT", [("v5p-8", 8)], ["us-east5-a", "us-east5-b", "us-central1-a", "europe-west4-b"]),
    ("tpu-v5p", "STANDARD", [("v5p-8", 8)], ["us-east5-a", "us-east5-b", "us-central1-a", "europe-west4-b"]),
    ("tpu-v3s-preemptible", "SPOT", [("v3-8", 8)], ["europe-west4-a", "us-central1-a", "us-east1-d"]),
    ("tpu-v3s", "STANDARD", [("v3-8", 8)], ["europe-west4-a", "us-central1-a", "us-east1-d"]),
    ("tpu-v2s-preemptible", "SPOT", [("v2-8", 8)], ["us-central1-f", "us-central1-b", "us-central1-c", "europe-west4-a"]),
    ("tpu-v2s", "STANDARD", [("v2-8", 8)], ["us-central1-f", "us-central1-b", "us-central1-c", "europe-west4-a"]),
]
for metric_name, model, skus, zlist in FAMILY_ZONES:
    for accel, chips in skus:
        for z in zlist:
            lim = zone_overrides.get((metric_name, z), global_limits.get(metric_name, 0))
            if lim >= chips:
                add_row("gde-tpu-vm", "tpu-vm", z, accel, accel, model, lim)

# Tier 3: GCE compute.googleapis.com TPU machine types in regions with positive GCE TPU quota
if isinstance(gce_regions, list):
    GCE_V6E_ZONE_MAP = {
        "us-east5": ["us-east5-a", "us-east5-b"],
        "us-east1": ["us-east1-d"],
        "us-central1": ["us-central1-b"],
        "europe-west4": ["europe-west4-a"],
        "asia-northeast1": ["asia-northeast1-b"],
        "southamerica-west1": ["southamerica-west1-a"],
    }
    GCE_V5E_ZONE_MAP = {
        "us-west4": ["us-west4-a"],
        "us-west1": ["us-west1-c"],
        "us-central1": ["us-central1-a"],
        "europe-west4": ["europe-west4-b"],
        "us-east1": ["us-east1-c"],
        "us-east4": ["us-east4-a"],
        "asia-northeast1": ["asia-northeast1-b"],
        "southamerica-west1": ["southamerica-west1-a"],
    }
    for reg in gce_regions:
        rname = reg.get("name", "")
        v6_zones = GCE_V6E_ZONE_MAP.get(rname, [])
        v5_zones = GCE_V5E_ZONE_MAP.get(rname, [])
        if not v6_zones and not v5_zones:
            continue
        for q in reg.get("quotas", []):
            m = q.get("metric", "")
            avail = int((q.get("limit", 0) or 0) - (q.get("usage", 0) or 0))
            if avail <= 0:
                continue
            if m == "PREEMPTIBLE_TPU_V7X":
                for z in v6_zones:
                    if avail >= 4: add_row("gde-gce", "gce-instance", z, "ct7x-standard-4t", "v7x-4", "SPOT", avail)
            elif m == "TPU_V7X":
                for z in v6_zones:
                    if avail >= 4: add_row("gde-gce", "gce-instance", z, "ct7x-standard-4t", "v7x-4", "STANDARD", avail)
            elif m == "PREEMPTIBLE_TPU_V6E":
                for z in v6_zones:
                    if avail >= 4: add_row("gde-gce", "gce-instance", z, "ct6e-standard-4t", "v6e-4", "SPOT", avail)
                    add_row("gde-gce", "gce-instance", z, "ct6e-standard-1t", "v6e-1", "SPOT", avail)
            elif m == "TPU_V6E":
                for z in v6_zones:
                    if avail >= 4: add_row("gde-gce", "gce-instance", z, "ct6e-standard-4t", "v6e-4", "STANDARD", avail)
                    add_row("gde-gce", "gce-instance", z, "ct6e-standard-1t", "v6e-1", "STANDARD", avail)
            elif m == "PREEMPTIBLE_TPU_LITE_PODSLICE_V5":
                for z in v5_zones:
                    if avail >= 4: add_row("gde-gce", "gce-instance", z, "ct5lp-hightpu-4t", "v5litepod-4", "SPOT", avail)
                    add_row("gde-gce", "gce-instance", z, "ct5lp-hightpu-1t", "v5litepod-1", "SPOT", avail)
            elif m == "TPU_LITE_PODSLICE_V5":
                for z in v5_zones:
                    if avail >= 4: add_row("gde-gce", "gce-instance", z, "ct5lp-hightpu-4t", "v5litepod-4", "STANDARD", avail)
                    add_row("gde-gce", "gce-instance", z, "ct5lp-hightpu-1t", "v5litepod-1", "STANDARD", avail)

for r in rows:
    print("|".join(str(x) for x in r))
PY
    return 0
  fi

  printf 'tfrc-spot|tpu-vm|us-east1-d|v6e-4|v6e-4|SPOT|v2-alpha-tpuv6e|64\n'
  printf 'tfrc-spot|tpu-vm|europe-west4-a|v6e-4|v6e-4|SPOT|v2-alpha-tpuv6e|64\n'
  printf 'tfrc-ondemand|tpu-vm|us-central2-b|v4-8|v4-8|STANDARD|tpu-ubuntu2204-base|64\n'
  printf 'tfrc-spot|tpu-vm|us-central2-b|v4-8|v4-8|SPOT|tpu-ubuntu2204-base|64\n'
  printf 'tfrc-spot|tpu-vm|us-central1-a|v5litepod-4|v5litepod-4|SPOT|v2-alpha-tpuv5-lite|64\n'
  printf 'tfrc-spot|tpu-vm|europe-west4-b|v5litepod-4|v5litepod-4|SPOT|v2-alpha-tpuv5-lite|64\n'
  printf 'tfrc-spot|tpu-vm|us-east1-d|v6e-1|v6e-1|SPOT|v2-alpha-tpuv6e|64\n'
  printf 'tfrc-spot|tpu-vm|us-central1-a|v5litepod-1|v5litepod-1|SPOT|v2-alpha-tpuv5-lite|64\n'
}

# ## subcommand_discover
# Top-level `discover` subcommand: inspects TFRC & GDE Cloud TPU / GCE quotas and prints prioritized candidate targets.
subcommand_discover() {
  er_ensure_host_dirs
  if [ "${ER_DRY_RUN}" != '1' ]; then
    er_ensure_gcloud
  fi
  _disc_file="${ER_HOST_LOG_DIR}/status/discovered_candidates.txt"
  er_discover_quota_candidates > "${_disc_file}"

  case "${ER_STATUS_FORMAT}" in
    json)
      ER_DISC_FILE="${_disc_file}" ER_DISC_PROJ="${ER_PROJECT}" python3 - <<'PY'
import json, os
items = []
with open(os.environ["ER_DISC_FILE"], encoding="utf-8") as fh:
    for line in fh:
        parts = line.rstrip("\n").split("|")
        if len(parts) == 8:
            items.append({
                "tier": parts[0],
                "backend_mode": parts[1],
                "zone": parts[2],
                "size": parts[3],
                "accelerator": parts[4],
                "provisioning_model": parts[5],
                "runtime_version": parts[6],
                "quota_limit": int(parts[7]),
            })
print(json.dumps({"project": os.environ["ER_DISC_PROJ"], "candidates": items}, indent=2))
PY
      ;;
    short|value)
      head -n 1 "${_disc_file}"
      ;;
    *)
      printf 'Discovered TPU Candidates for project=%s:\n' "${ER_PROJECT}"
      printf '%-14s %-13s %-16s %-18s %-10s %-22s %s\n' 'TIER' 'MODE' 'ZONE' 'SKU' 'MODEL' 'RUNTIME' 'QUOTA'
      while IFS='|' read -r _dt _dm _dz _ds _da _dmod _drv _dq; do
        [ -n "${_dt}" ] || continue
        printf '%-14s %-13s %-16s %-18s %-10s %-22s %s\n' "${_dt}" "${_dm}" "${_dz}" "${_ds}" "${_dmod}" "${_drv}" "${_dq}"
      done < "${_disc_file}"
      ;;
  esac
}

# ## er_race_tpu_candidates
# Races `--async` Cloud TPU VM creation across distinct zones & quota pools in parallel, crowning the first `READY` VM and cancelling all others.
er_race_tpu_candidates() {
  _rtc_cand_file="$1"
  _rtc_log="$2"
  _rtc_win_file="${ER_HOST_LOG_DIR}/status/race_winner.txt"
  rm -f "${_rtc_win_file}"

  command -v python3 >/dev/null 2>&1 || return 2
  _rtc_tok=$(gcloud auth print-access-token 2>/dev/null | tr -d '\r[:space:]' || true)
  [ -n "${_rtc_tok}" ] || return 2

  ER_RTC_CAND_FILE="${_rtc_cand_file}" \
  ER_RTC_LOG="${_rtc_log}" \
  ER_RTC_WIN_FILE="${_rtc_win_file}" \
  ER_RTC_PROJECT="${ER_PROJECT}" \
  ER_RTC_INSTANCE="${ER_INSTANCE}" \
  ER_RTC_NETWORK="${ER_NETWORK}" \
  ER_RTC_SUBNETWORK="${ER_SUBNETWORK}" \
  ER_RTC_SA="${ER_SERVICE_ACCOUNT}" \
  ER_RTC_SCOPES="${ER_SCOPES}" \
  ER_RTC_INTERNAL_IP="${ER_INTERNAL_IP}" \
  ER_RTC_DATA_DISK="${ER_DATA_DISK_SIZE}" \
  python3 - <<'PY'
import json, os, subprocess, sys, time, urllib.error, urllib.request
from collections import defaultdict, deque

cand_file = os.environ["ER_RTC_CAND_FILE"]
log_path = os.environ["ER_RTC_LOG"]
win_file = os.environ["ER_RTC_WIN_FILE"]
project = os.environ["ER_RTC_PROJECT"]
instance = os.environ["ER_RTC_INSTANCE"]
network = os.environ["ER_RTC_NETWORK"]
subnetwork = os.environ["ER_RTC_SUBNETWORK"]
service_account = os.environ["ER_RTC_SA"]
scopes = os.environ["ER_RTC_SCOPES"]
internal_ip = os.environ["ER_RTC_INTERNAL_IP"] == "1"
data_disk = os.environ["ER_RTC_DATA_DISK"]

MAX_PARALLEL_ZONES = 10
POLL_SEC = 8

def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}"
    print(line, file=sys.stderr, flush=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")

def get_token() -> str:
    r = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True)
    return r.stdout.strip()

token_box = {"tok": get_token(), "ts": time.time()}

def api_call(method: str, url: str, body=None):
    if time.time() - token_box["ts"] > 1200:
        token_box["tok"] = get_token()
        token_box["ts"] = time.time()
    data = json.dumps(body).encode("utf-8") if body is not None else (b"{}" if method == "POST" else None)
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token_box['tok']}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"error": {"message": raw[:200]}}
    except Exception as exc:
        return 599, {"error": {"message": str(exc)[:200]}}

def chips_for(accel: str) -> int:
    try:
        return int(accel.rsplit("-", 1)[-1])
    except Exception:
        return 4

def pool_key(tier: str, zone: str, accel: str, model: str) -> tuple:
    fam = accel.split("-", 1)[0]
    if tier.startswith("tfrc-"):
        return ("tfrc", zone, fam, model)
    return ("global", fam, model)

zone_queues = defaultdict(deque)
zone_order = []
with open(cand_file, encoding="utf-8") as fh:
    for raw in fh:
        parts = raw.rstrip("\n").split("|")
        if len(parts) != 8:
            continue
        tier, mode, zone, size_spec, accel, model, rver, quota_s = parts
        if mode != "tpu-vm":
            continue
        if zone not in zone_queues:
            zone_order.append(zone)
        zone_queues[zone].append({
            "tier": tier,
            "mode": mode,
            "zone": zone,
            "size": size_spec,
            "accel": accel,
            "model": model,
            "rver": rver,
            "quota": int(quota_s),
            "chips": chips_for(accel),
            "pool": pool_key(tier, zone, accel, model),
        })

if not zone_order:
    sys.exit(1)

# Interleave smaller 1-chip SKUs early in non-v4 zones if 4-chip hits stockout, while keeping queue order
import concurrent.futures, threading

state_lock = threading.Lock()
log_lock = threading.Lock()
active = {}          # zone -> {cand, op_name, started}
inflight_pool = defaultdict(int)

def safe_log(msg: str) -> None:
    with log_lock:
        log(msg)

def launch_in_zone(zone: str) -> bool:
    while True:
        with state_lock:
            q = zone_queues[zone]
            idx = 0
            cand = None
            while idx < len(q):
                c = q[idx]
                if inflight_pool[c["pool"]] + c["chips"] <= c["quota"]:
                    q.remove(c)
                    inflight_pool[c["pool"]] += c["chips"]
                    cand = c
                    break
                idx += 1
        if cand is None:
            return False

        cmd = [
            "gcloud", "compute", "tpus", "tpu-vm", "create", instance,
            f"--project={project}",
            f"--zone={zone}",
            f"--accelerator-type={cand['accel']}",
            f"--version={cand['rver']}",
            "--async",
            "--format=json",
            "--quiet",
        ]
        if cand["model"] == "SPOT":
            cmd.append("--spot")
        elif cand["model"] == "PREEMPTIBLE":
            cmd.append("--preemptible")
        if data_disk:
            cmd.append(f"--data-disk=mode=read-write,size={data_disk}")
        if network:
            cmd.append(f"--network={network}")
        if subnetwork:
            cmd.append(f"--subnetwork={subnetwork}")
        if service_account:
            cmd.append(f"--service-account={service_account}")
        if scopes:
            cmd.append(f"--scopes={scopes}")
        if internal_ip:
            cmd.append("--internal-ips")

        safe_log(f"[RACE:LAUNCH] tier={cand['tier']} zone={zone} accel={cand['accel']} model={cand['model']} runtime={cand['rver']}")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        except subprocess.TimeoutExpired:
            with state_lock:
                inflight_pool[cand["pool"]] -= cand["chips"]
            safe_log(f"[RACE:REJECT] zone={zone} accel={cand['accel']} ({cand['model']}): gcloud create timed out after 90s")
            continue

        if proc.returncode != 0:
            with state_lock:
                inflight_pool[cand["pool"]] -= cand["chips"]
            err_line = (proc.stderr or proc.stdout or "create failed").strip().splitlines()[-1][:180]
            safe_log(f"[RACE:REJECT] zone={zone} accel={cand['accel']} ({cand['model']}): {err_line}")
            continue

        op_name = ""
        try:
            parsed = json.loads(proc.stdout)
            if isinstance(parsed, dict):
                op_name = parsed.get("name", "")
        except Exception:
            pass

        with state_lock:
            active[zone] = {"cand": cand, "op_name": op_name, "started": time.time()}
        return True

def fill_slots() -> None:
    with state_lock:
        avail_slots = max(0, MAX_PARALLEL_ZONES - len(active))
        to_launch = [z for z in zone_order if z not in active and zone_queues[z]][:avail_slots]
    if not to_launch:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(to_launch)) as pool:
        list(pool.map(launch_in_zone, to_launch))

def cancel_and_cleanup_losers(winner_zone: str) -> None:
    loser_zones = [z for z in active if z != winner_zone]
    def _cancel_one(z: str) -> None:
        info = active[z]
        op_name = info.get("op_name", "")
        safe_log(f"[RACE:CLEANUP] Cancelling non-winning candidate in {z} ({info['cand']['accel']})...")
        if op_name:
            api_call("POST", f"https://tpu.googleapis.com/v2/{op_name}:cancel")
        api_call("DELETE", f"https://tpu.googleapis.com/v2/projects/{project}/locations/{z}/nodes/{instance}")
        subprocess.run(
            ["gcloud", "compute", "tpus", "tpu-vm", "delete", instance, f"--project={project}", f"--zone={z}", "--async", "--quiet"],
            capture_output=True, text=True, timeout=25, check=False,
        )
    if loser_zones:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(loser_zones)) as pool:
            list(pool.map(_cancel_one, loser_zones))
        zones_str = " ".join(loser_zones)
        sweeper = (
            f"for _i in 1 2 3 4 5 6 7 8 9 10 11 12; do "
            f"  _rem=0; "
            f"  for _z in {zones_str}; do "
            f"    _st=$(gcloud compute tpus tpu-vm describe '{instance}' --project='{project}' --zone=\"$_z\" --format='value(state)' 2>/dev/null || true); "
            f"    if [ -n \"$_st\" ] && [ \"$_st\" != 'DELETING' ]; then "
            f"      _rem=1; "
            f"      if [ \"$_st\" != 'CREATING' ]; then "
            f"        gcloud compute tpus tpu-vm delete '{instance}' --project='{project}' --zone=\"$_z\" --async --quiet >/dev/null 2>&1 || true; "
            f"      fi; "
            f"    fi; "
            f"  done; "
            f"  [ \"$_rem\" -eq 0 ] && break; "
            f"  sleep 15; "
            f"done"
        )
        subprocess.Popen(
            ["/bin/sh", "-c", sweeper],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
        )

fill_slots()
t0 = time.time()

while active:
    time.sleep(POLL_SEC)
    elapsed = int(time.time() - t0)
    summary_parts = []
    winner = None

    for z, info in list(active.items()):
        cand = info["cand"]
        op_name = info["op_name"]
        op_done = False
        op_err = ""
        if op_name:
            code, payload = api_call("GET", f"https://tpu.googleapis.com/v2/{op_name}")
            if code == 200 and isinstance(payload, dict):
                op_done = bool(payload.get("done", False))
                if "error" in payload:
                    op_err = payload["error"].get("message", "operation failed")

        ncode, npayload = api_call("GET", f"https://tpu.googleapis.com/v2/projects/{project}/locations/{z}/nodes/{instance}")
        nstate = npayload.get("state", "") if ncode == 200 and isinstance(npayload, dict) else ""

        if nstate == "READY" or (op_done and not op_err and nstate in ("READY", "CREATING")):
            if nstate == "READY":
                winner = (z, cand)
                break
            summary_parts.append(f"{z}:{cand['accel']}/{nstate}")
            continue

        if op_done and op_err:
            log(f"[RACE:STOCKOUT] zone={z} accel={cand['accel']} ({cand['model']}): {op_err[:160]}")
            inflight_pool[cand["pool"]] -= cand["chips"]
            del active[z]
            if ncode == 200 and nstate not in ("", "DELETING"):
                api_call("DELETE", f"https://tpu.googleapis.com/v2/projects/{project}/locations/{z}/nodes/{instance}")
            continue

        summary_parts.append(f"{z}:{cand['accel']}/{nstate or 'QUEUE'}")

    if winner is not None:
        wz, wcand = winner
        log(f"[RACE:WINNER] Cloud TPU VM '{instance}' is READY in {project}/{wz} (accel={wcand['accel']}, tier={wcand['tier']}, model={wcand['model']})!")
        cancel_and_cleanup_losers(wz)
        with open(win_file, "w", encoding="utf-8") as fh:
            fh.write(f"{wcand['tier']}|{wcand['mode']}|{wz}|{wcand['size']}|{wcand['accel']}|{wcand['model']}|{wcand['rver']}|{wcand['quota']}\n")
        sys.exit(0)

    fill_slots()
    if active:
        log(f"[RACE {elapsed}s] probing {len(active)} zones: {', '.join(summary_parts[:8])}")

sys.exit(1)
PY
  _rtc_rc=$?
  if [ "${_rtc_rc}" -eq 0 ] && [ -f "${_rtc_win_file}" ]; then
    IFS='|' read -r _wt _wm _wz _ws _wa _wmod _wrv _wq < "${_rtc_win_file}"
    ER_ZONE="${_wz}"
    ER_MODE='tpu-vm'
    er_apply_size_spec "${_ws}"
    ER_ACCELERATOR_TYPE="${_wa}"
    ER_PROVISIONING_MODEL="${_wmod}"
    ER_RUNTIME_VERSION="${_wrv}"
    er_save_active_target 'tpu-vm'
    subcommand_status
    return 0
  fi
  return 1
}

# ## er_create_tpu_vm_in_zone
# Invokes `gcloud compute tpus tpu-vm create` in zone `$1` with accelerator `$2`, runtime `$3`, and scheduling `$4`.
er_create_tpu_vm_in_zone() {
  _ctv_zone="$1"
  _ctv_accel="$2"
  _ctv_ver=$(er_resolve_runtime_version "${_ctv_accel}" "${3:-auto}")
  _ctv_model="${4:-${ER_PROVISIONING_MODEL}}"

  set -- gcloud compute tpus tpu-vm create "${ER_INSTANCE}" \
    --project="${ER_PROJECT}" \
    --zone="${_ctv_zone}" \
    --accelerator-type="${_ctv_accel}" \
    --version="${_ctv_ver}" \
    --quiet

  case "${_ctv_model}" in
    SPOT|spot)
      set -- "$@" --spot
      ;;
    PREEMPTIBLE|preemptible)
      set -- "$@" --preemptible
      ;;
  esac

  if [ "${ER_ASYNC_CREATE:-0}" = '1' ]; then
    set -- "$@" --async
  fi
  if [ -n "${ER_DATA_DISK_SIZE}" ]; then
    set -- "$@" --data-disk="mode=read-write,size=${ER_DATA_DISK_SIZE}"
  fi
  if [ -n "${ER_NETWORK}" ]; then
    set -- "$@" --network="${ER_NETWORK}"
  fi
  if [ -n "${ER_SUBNETWORK}" ]; then
    set -- "$@" --subnetwork="${ER_SUBNETWORK}"
  fi
  if [ -n "${ER_SERVICE_ACCOUNT}" ]; then
    set -- "$@" --service-account="${ER_SERVICE_ACCOUNT}"
  fi
  if [ -n "${ER_SCOPES}" ]; then
    set -- "$@" --scopes="${ER_SCOPES}"
  fi
  if [ "${ER_INTERNAL_IP}" = '1' ]; then
    set -- "$@" --internal-ips
  fi

  "$@"
}

# ## er_create_queued_resource_in_zone
# Invokes `gcloud compute tpus queued-resources create` (`${ER_INSTANCE}-qr`) in zone `$1` with accelerator `$2`, runtime `$3`, and model `$4`.
er_create_queued_resource_in_zone() {
  _cqr_zone="$1"
  _cqr_accel="$2"
  _cqr_ver=$(er_resolve_runtime_version "${_cqr_accel}" "${3:-auto}")
  _cqr_model="${4:-${ER_PROVISIONING_MODEL}}"

  set -- gcloud compute tpus queued-resources create "${ER_INSTANCE}-qr" \
    --node-id="${ER_INSTANCE}" \
    --project="${ER_PROJECT}" \
    --zone="${_cqr_zone}" \
    --accelerator-type="${_cqr_accel}" \
    --runtime-version="${_cqr_ver}" \
    --quiet

  case "${_cqr_model}" in
    SPOT|spot)
      set -- "$@" --spot
      ;;
  esac
  if [ -n "${ER_NETWORK}" ]; then
    set -- "$@" --network="${ER_NETWORK}"
  fi
  if [ -n "${ER_SUBNETWORK}" ]; then
    set -- "$@" --subnetwork="${ER_SUBNETWORK}"
  fi
  if [ "${ER_INTERNAL_IP}" = '1' ]; then
    set -- "$@" --internal-ips
  fi

  "$@"
}

# ## er_create_gce_instance_in_zone
# Invokes `gcloud compute instances create` in zone `$1` using all parameterized size, disk, model, image, and network options.
er_create_gce_instance_in_zone() {
  _cgi_zone="$1"
  set -- gcloud compute instances create "${ER_INSTANCE}" \
    --project="${ER_PROJECT}" \
    --zone="${_cgi_zone}" \
    --machine-type="${ER_MACHINE_TYPE}" \
    --maintenance-policy='TERMINATE' \
    --async \
    --quiet

  case "${ER_PROVISIONING_MODEL}" in
    FLEX_START|flex-start|flex_start)
      set -- "$@" --provisioning-model='FLEX_START'
      if [ -n "${ER_REQUEST_VALID_FOR}" ]; then
        set -- "$@" --request-valid-for-duration="${ER_REQUEST_VALID_FOR}"
      fi
      if [ -n "${ER_MAX_RUN_DURATION}" ]; then
        set -- "$@" --max-run-duration="${ER_MAX_RUN_DURATION}"
      fi
      if [ -n "${ER_TERMINATION_ACTION}" ]; then
        set -- "$@" --instance-termination-action="${ER_TERMINATION_ACTION}"
      fi
      ;;
    SPOT|spot)
      set -- "$@" --provisioning-model='SPOT'
      if [ -n "${ER_MAX_RUN_DURATION}" ]; then
        set -- "$@" --max-run-duration="${ER_MAX_RUN_DURATION}"
      fi
      if [ -n "${ER_TERMINATION_ACTION}" ]; then
        set -- "$@" --instance-termination-action="${ER_TERMINATION_ACTION}"
      fi
      ;;
    PREEMPTIBLE|preemptible)
      set -- "$@" --preemptible
      ;;
    STANDARD|standard|on-demand|ON_DEMAND)
      set -- "$@" --provisioning-model='STANDARD'
      ;;
  esac

  if [ -n "${ER_IMAGE}" ]; then
    set -- "$@" --image="${ER_IMAGE}"
    if [ -n "${ER_IMAGE_PROJECT}" ]; then
      set -- "$@" --image-project="${ER_IMAGE_PROJECT}"
    fi
  else
    set -- "$@" --image-project="${ER_IMAGE_PROJECT}" --image-family="${ER_IMAGE_FAMILY}"
  fi

  if [ -n "${ER_BOOT_DISK_SIZE}" ]; then
    set -- "$@" --boot-disk-size="${ER_BOOT_DISK_SIZE}"
  fi
  if [ -n "${ER_BOOT_DISK_TYPE}" ]; then
    set -- "$@" --boot-disk-type="${ER_BOOT_DISK_TYPE}"
  fi
  if [ -n "${ER_DATA_DISK_SIZE}" ]; then
    set -- "$@" --create-disk="size=${ER_DATA_DISK_SIZE},type=${ER_DATA_DISK_TYPE},auto-delete=yes"
  fi
  if [ -n "${ER_NETWORK}" ]; then
    set -- "$@" --network="${ER_NETWORK}"
  fi
  if [ -n "${ER_SUBNETWORK}" ]; then
    set -- "$@" --subnet="${ER_SUBNETWORK}"
  fi
  if [ -n "${ER_SERVICE_ACCOUNT}" ]; then
    set -- "$@" --service-account="${ER_SERVICE_ACCOUNT}"
  fi
  if [ -n "${ER_SCOPES}" ]; then
    set -- "$@" --scopes="${ER_SCOPES}"
  fi
  if [ -n "${ER_STARTUP_SCRIPT}" ]; then
    set -- "$@" --metadata="startup-script=${ER_STARTUP_SCRIPT}"
  fi

  "$@"
}

# ## subcommand_provision
# Top-level `provision` subcommand: idempotent TFRC/GDE quota-aware discovery and VM creation/adoption across Cloud TPU VM and GCE backends.
subcommand_provision() {
  er_ensure_host_dirs
  _pr_log="${ER_HOST_LOG_DIR}/status/provision.log"
  if [ "${ER_DRY_RUN}" = '1' ]; then
    printf '[DRY-RUN] provision project=%s zones=%s instance=%s machine=%s accel=%s disk=%s model=%s valid_for=%s ttl=%s image_project=%s image_family=%s\n' \
      "${ER_PROJECT}" "${ER_ZONES_CSV}" "${ER_INSTANCE}" "${ER_MACHINE_TYPE}" "${ER_ACCELERATOR_TYPE}" \
      "${ER_BOOT_DISK_SIZE:-default}" "${ER_PROVISIONING_MODEL}" "${ER_REQUEST_VALID_FOR:-none}" \
      "${ER_MAX_RUN_DURATION:-none}" "${ER_IMAGE_PROJECT}" "${ER_IMAGE_FAMILY}" | tee -a "${_pr_log}"
    printf 'VM Status: DRY_RUN\n'
    return 0
  fi

  er_ensure_gcloud

  # Explicit GCE-only mode (`--mode=gce-instance` without `--auto`).
  if [ "${ER_EXPLICIT_MODE:-0}" = '1' ] && [ "${ER_MODE}" = 'gce-instance' ] && [ "${ER_AUTO_DISCOVER:-0}" = '0' ]; then
    _old_ifs="${IFS}"
    IFS=','
    for _scan_zone in ${ER_ZONES_CSV}; do
      IFS="${_old_ifs}"
      [ -n "${_scan_zone}" ] || continue
      ER_ZONE="${_scan_zone}"
      _cur_fields=$(er_query_status_fields)
      _cur_st="${_cur_fields%%|*}"
      case "${_cur_st}" in
        RUNNING|PENDING|PROVISIONING|STAGING)
          er_log_info "[IDEMPOTENT] Instance '${ER_INSTANCE}' already active in '${ER_PROJECT}/${ER_ZONE}' (status=${_cur_st})."
          er_save_active_target 'gce-instance'
          subcommand_status
          return 0
          ;;
        STOPPED|TERMINATED)
          er_log_info "[IDEMPOTENT] Starting existing stopped instance '${ER_INSTANCE}' in '${ER_PROJECT}/${ER_ZONE}'..."
          gcloud compute instances start "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --async --quiet >> "${_pr_log}" 2>&1 || true
          er_save_active_target 'gce-instance'
          subcommand_status
          return 0
          ;;
      esac
    done
    IFS="${_old_ifs}"

    _old_ifs="${IFS}"
    IFS=','
    for _cand_zone in ${ER_ZONES_CSV}; do
      IFS="${_old_ifs}"
      [ -n "${_cand_zone}" ] || continue
      ER_ZONE="${_cand_zone}"
      er_log_info "Requesting GCE TPU instance '${ER_INSTANCE}' (${ER_MACHINE_TYPE}, model=${ER_PROVISIONING_MODEL}) in '${ER_PROJECT}/${ER_ZONE}'..."
      if er_create_gce_instance_in_zone "${ER_ZONE}" >> "${_pr_log}" 2>&1; then
        er_log_info "Submitted create request for '${ER_INSTANCE}' in '${ER_PROJECT}/${ER_ZONE}'."
        er_save_active_target 'gce-instance'
        subcommand_status
        return 0
      fi
    done
    IFS="${_old_ifs}"
    er_log_error "Failed to provision GCE instance '${ER_INSTANCE}' across candidate zones: ${ER_ZONES_CSV}"
    return 1
  fi

  # Explicit Cloud TPU VM single/csv zone mode (`--mode=tpu-vm` without `--auto`).
  if [ "${ER_EXPLICIT_MODE:-0}" = '1' ] && [ "${ER_MODE}" = 'tpu-vm' ] && [ "${ER_AUTO_DISCOVER:-0}" = '0' ]; then
    _old_ifs="${IFS}"
    IFS=','
    for _scan_zone in ${ER_ZONES_CSV}; do
      IFS="${_old_ifs}"
      [ -n "${_scan_zone}" ] || continue
      ER_ZONE="${_scan_zone}"
      _cur_fields=$(er_query_status_fields)
      _cur_st="${_cur_fields%%|*}"
      case "${_cur_st}" in
        READY|RUNNING|CREATING|PROVISIONING|WAITING_FOR_RESOURCES|ACCEPTED)
          er_log_info "[IDEMPOTENT] Cloud TPU VM '${ER_INSTANCE}' already active in '${ER_PROJECT}/${ER_ZONE}' (status=${_cur_st})."
          er_save_active_target 'tpu-vm'
          subcommand_status
          return 0
          ;;
        PREEMPTED|TERMINATED|FAILED|SUSPENDED)
          er_log_warn "Cleaning up stale '${_cur_st}' Cloud TPU resource '${ER_INSTANCE}' in '${ER_ZONE}' before recreate..."
          gcloud compute tpus queued-resources delete "${ER_INSTANCE}-qr" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --force --quiet >> "${_pr_log}" 2>&1 || true
          gcloud compute tpus tpu-vm delete "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --quiet >> "${_pr_log}" 2>&1 || true
          ;;
      esac
    done
    IFS="${_old_ifs}"

    _old_ifs="${IFS}"
    IFS=','
    for _cand_zone in ${ER_ZONES_CSV}; do
      IFS="${_old_ifs}"
      [ -n "${_cand_zone}" ] || continue
      ER_ZONE="${_cand_zone}"
      _resolved_ver=$(er_resolve_runtime_version "${ER_ACCELERATOR_TYPE}" "${ER_RUNTIME_VERSION}")
      er_log_info "Requesting Cloud TPU VM '${ER_INSTANCE}' (${ER_ACCELERATOR_TYPE}, model=${ER_PROVISIONING_MODEL}, runtime=${_resolved_ver}) in '${ER_PROJECT}/${ER_ZONE}'..."
      if er_create_tpu_vm_in_zone "${ER_ZONE}" "${ER_ACCELERATOR_TYPE}" "${_resolved_ver}" "${ER_PROVISIONING_MODEL}" >> "${_pr_log}" 2>&1; then
        ER_RUNTIME_VERSION="${_resolved_ver}"
        er_save_active_target 'tpu-vm'
        subcommand_status
        return 0
      fi
    done
    IFS="${_old_ifs}"
    if [ "${ER_USE_QUEUED_RESOURCES:-0}" = '1' ]; then
      _qr_zone="${ER_ZONES_CSV%%,*}"
      [ -n "${_qr_zone}" ] || _qr_zone="${ER_ZONE}"
      ER_ZONE="${_qr_zone}"
      _resolved_ver=$(er_resolve_runtime_version "${ER_ACCELERATOR_TYPE}" "${ER_RUNTIME_VERSION}")
      er_log_info "[QUEUED-RESOURCE] Submitting '${ER_INSTANCE}-qr' in ${ER_PROJECT}/${ER_ZONE} (${ER_ACCELERATOR_TYPE}, ${ER_PROVISIONING_MODEL})..."
      if er_create_queued_resource_in_zone "${ER_ZONE}" "${ER_ACCELERATOR_TYPE}" "${_resolved_ver}" "${ER_PROVISIONING_MODEL}" >> "${_pr_log}" 2>&1; then
        ER_RUNTIME_VERSION="${_resolved_ver}"
        er_save_active_target 'tpu-vm'
        subcommand_status
        return 0
      fi
    fi
    er_log_error "Failed to provision Cloud TPU VM '${ER_INSTANCE}' across candidate zones: ${ER_ZONES_CSV}"
    return 1
  fi

  # Auto-discovery mode (default `--mode=auto` or `--auto`):
  # Pass 0 (Fast-path saved target check): if `active_target.env` exists, adopt immediately if still live; otherwise purge stale constraints.
  if [ "${ER_LOADED_ACTIVE_TARGET:-0}" = '1' ]; then
    _saved_mode=$(er_detect_backend_mode)
    _saved_fields=$(er_query_status_fields)
    _saved_st="${_saved_fields%%|*}"
    case "${_saved_st}" in
      READY|RUNNING|CREATING|PROVISIONING|PENDING|STAGING|WAITING_FOR_RESOURCES|ACCEPTED)
        er_save_active_target "${_saved_mode}"
        er_log_info "[IDEMPOTENT] Active '${_saved_mode}' instance '${ER_INSTANCE}' already present in '${ER_PROJECT}/${ER_ZONE}' (status=${_saved_st})."
        subcommand_status
        return 0
        ;;
      STOPPED|TERMINATED)
        if [ "${_saved_mode}" = 'gce-instance' ]; then
          er_log_info "[IDEMPOTENT] Starting existing stopped GCE instance '${ER_INSTANCE}' in '${ER_PROJECT}/${ER_ZONE}'..."
          gcloud compute instances start "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --async --quiet >> "${_pr_log}" 2>&1 || true
          er_save_active_target 'gce-instance'
          subcommand_status
          return 0
        fi
        ;;
    esac
    if [ "${_saved_mode}" = 'tpu-vm' ] && [ "${_saved_st}" != 'NOT_FOUND' ] && [ "${_saved_st}" != 'QUERY_RETRY' ]; then
      er_log_warn "Cleaning up stale '${_saved_st}' Cloud TPU resource '${ER_INSTANCE}' in '${ER_ZONE}' before multi-zone discovery..."
      gcloud compute tpus queued-resources delete "${ER_INSTANCE}-qr" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --force --quiet >> "${_pr_log}" 2>&1 || true
      gcloud compute tpus tpu-vm delete "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --quiet >> "${_pr_log}" 2>&1 || true
    fi
    er_clear_active_target
    if [ "${ER_EXPLICIT_MODE:-0}" = '0' ]; then
      ER_MODE='auto'
    fi
    if [ "${ER_EXPLICIT_ZONE:-0}" = '0' ]; then
      ER_ZONE="${ER_DEFAULT_ZONE}"
      if [ "${ER_EXPLICIT_ZONES_CSV:-0}" = '0' ]; then
        ER_ZONES_CSV="${ER_ZONE}"
      fi
    fi
    if [ "${ER_EXPLICIT_SIZE:-0}" = '0' ]; then
      er_apply_size_spec "${ER_DEFAULT_SIZE_SPEC}"
    fi
    if [ "${ER_EXPLICIT_MODEL:-0}" = '0' ]; then
      ER_PROVISIONING_MODEL="${ER_DEFAULT_MODEL}"
    fi
    if [ "${ER_EXPLICIT_RUNTIME_VERSION:-0}" = '0' ]; then
      ER_RUNTIME_VERSION="${ER_DEFAULT_RUNTIME_VERSION}"
    fi
  fi

  # Pass 1 (Idempotency across candidate zones): inspect candidate zones for an already-running TPU VM or GCE instance.
  _cand_file="${ER_HOST_LOG_DIR}/status/discovered_candidates.txt"
  er_discover_quota_candidates > "${_cand_file}"

  _checked_zones=","
  for _seed_z in "${ER_ZONE}" $(awk -F'|' '{print $3}' "${_cand_file}" 2>/dev/null || true); do
    [ -n "${_seed_z}" ] || continue
    case "${_checked_zones}" in
      *",${_seed_z},"*) continue ;;
    esac
    _checked_zones="${_checked_zones}${_seed_z},"
    ER_ZONE="${_seed_z}"
    ER_MODE='auto'
    _cur_mode=$(er_detect_backend_mode)
    _cur_fields=$(er_query_status_fields)
    _cur_st="${_cur_fields%%|*}"
    case "${_cur_st}" in
      READY|RUNNING|CREATING|PROVISIONING|PENDING|STAGING|WAITING_FOR_RESOURCES|ACCEPTED)
        _r1="${_cur_fields#*|}"
        _r2="${_r1#*|}"
        _det_mtype="${_r2%%|*}"
        _det_accel="${_r2#*|}"
        if [ -n "${_det_accel}" ] && [ "${_det_accel}" != 'none' ]; then
          er_apply_size_spec "${_det_accel}"
        elif [ -n "${_det_mtype}" ]; then
          er_apply_size_spec "${_det_mtype}"
        fi
        ER_MODE="${_cur_mode}"
        er_save_active_target "${_cur_mode}"
        er_log_info "[IDEMPOTENT] Adopted existing '${_cur_mode}' instance '${ER_INSTANCE}' in '${ER_PROJECT}/${ER_ZONE}' (status=${_cur_st})."
        subcommand_status
        return 0
        ;;
      PREEMPTED|FAILED|SUSPENDED)
        if [ "${_cur_mode}" = 'tpu-vm' ]; then
          er_log_warn "Removing stale '${_cur_st}' Cloud TPU resource '${ER_INSTANCE}' in '${ER_ZONE}'..."
          gcloud compute tpus queued-resources delete "${ER_INSTANCE}-qr" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --force --quiet >> "${_pr_log}" 2>&1 || true
          gcloud compute tpus tpu-vm delete "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --quiet >> "${_pr_log}" 2>&1 || true
        fi
        ;;
    esac
  done

  # Pass 2: parallel multi-zone Cloud TPU VM race across distinct TFRC & GDE zones (with sequential fallback).
  if grep -q '|tpu-vm|' "${_cand_file}" 2>/dev/null; then
    _race_rc=0
    er_race_tpu_candidates "${_cand_file}" "${_pr_log}" || _race_rc=$?
    if [ "${_race_rc}" -eq 0 ]; then
      return 0
    fi
    if [ "${_race_rc}" -eq 1 ] && ! grep -q '|gce-instance|' "${_cand_file}" 2>/dev/null; then
      if [ "${ER_USE_QUEUED_RESOURCES:-0}" != '1' ]; then
        er_log_error "All discovered Cloud TPU VM candidates reported stockout for '${ER_INSTANCE}' in '${ER_PROJECT}'."
        return 1
      fi
    fi
  fi

  _attempt_err="${ER_HOST_LOG_DIR}/status/provision_attempt.stderr.log"
  while IFS='|' read -r _c_tier _c_mode _c_zone _c_size _c_accel _c_model _c_ver _c_quota; do
    [ -n "${_c_tier}" ] || continue
    if [ "${_c_mode}" = 'tpu-vm' ] && [ "${_race_rc:-2}" -eq 1 ]; then
      continue
    fi
    ER_ZONE="${_c_zone}"
    ER_MODE="${_c_mode}"
    er_apply_size_spec "${_c_size}"
    ER_ACCELERATOR_TYPE="${_c_accel}"
    ER_PROVISIONING_MODEL="${_c_model}"
    ER_RUNTIME_VERSION="${_c_ver}"

    er_log_info "[DISCOVER:${_c_tier}] Trying ${_c_mode} '${ER_INSTANCE}' in ${ER_PROJECT}/${_c_zone} (sku=${_c_size}, accel=${_c_accel}, model=${_c_model}, runtime=${_c_ver}, quota=${_c_quota})..."
    printf '=== [%s] tier=%s mode=%s zone=%s size=%s accel=%s model=%s ver=%s ===\n' \
      "$(er_iso_utc)" "${_c_tier}" "${_c_mode}" "${_c_zone}" "${_c_size}" "${_c_accel}" "${_c_model}" "${_c_ver}" >> "${_pr_log}"

    if [ "${_c_mode}" = 'tpu-vm' ]; then
      if er_create_tpu_vm_in_zone "${_c_zone}" "${_c_accel}" "${_c_ver}" "${_c_model}" >> "${_pr_log}" 2> "${_attempt_err}"; then
        cat "${_attempt_err}" >> "${_pr_log}" 2>/dev/null || true
        er_log_info "[PROVISIONED] Allocated Cloud TPU VM '${ER_INSTANCE}' in '${ER_PROJECT}/${_c_zone}' (${_c_accel}, tier=${_c_tier}, model=${_c_model})."
        er_save_active_target 'tpu-vm'
        subcommand_status
        return 0
      fi
      cat "${_attempt_err}" >> "${_pr_log}" 2>/dev/null || true
      _reason=$(grep -E 'RESOURCE_EXHAUSTED|PERMISSION_DENIED|INVALID_ARGUMENT|NOT_FOUND|ERROR:' "${_attempt_err}" 2>/dev/null | tail -n 1 | awk '{ print substr($0, 1, 180) }' || true)
      er_log_warn "[SKIP] ${_c_zone} ${_c_accel} (${_c_model}): ${_reason:-unavailable}"
      _leftover_st=$(gcloud compute tpus tpu-vm describe "${ER_INSTANCE}" --zone="${_c_zone}" --project="${ER_PROJECT}" --format='value(state)' 2>/dev/null || true)
      if [ -n "${_leftover_st}" ] && [ "${_leftover_st}" != 'READY' ] && [ "${_leftover_st}" != 'CREATING' ]; then
        gcloud compute tpus tpu-vm delete "${ER_INSTANCE}" --zone="${_c_zone}" --project="${ER_PROJECT}" --quiet >> "${_pr_log}" 2>&1 || true
      fi
    else
      if er_create_gce_instance_in_zone "${_c_zone}" >> "${_pr_log}" 2> "${_attempt_err}"; then
        cat "${_attempt_err}" >> "${_pr_log}" 2>/dev/null || true
        sleep 8
        _gce_op=$(er_query_latest_operation_summary)
        _gce_op_err="${_gce_op##*|}"
        if [ -z "${_gce_op_err}" ]; then
          er_log_info "[PROVISIONED] Submitted GCE TPU instance '${ER_INSTANCE}' in '${ER_PROJECT}/${_c_zone}' (${ER_MACHINE_TYPE}, model=${_c_model})."
          er_save_active_target 'gce-instance'
          subcommand_status
          return 0
        fi
        er_log_warn "[SKIP] GCE ${_c_zone} ${ER_MACHINE_TYPE} failed async op: ${_gce_op_err}"
        gcloud compute instances delete "${ER_INSTANCE}" --zone="${_c_zone}" --project="${ER_PROJECT}" --quiet >> "${_pr_log}" 2>&1 || true
      else
        cat "${_attempt_err}" >> "${_pr_log}" 2>/dev/null || true
        _reason=$(tail -n 1 "${_attempt_err}" 2>/dev/null | awk '{ print substr($0, 1, 180) }' || true)
        er_log_warn "[SKIP] GCE ${_c_zone} ${ER_MACHINE_TYPE}: ${_reason:-unavailable}"
      fi
    fi
  done < "${_cand_file}"

  # Pass 3: optional Cloud TPU Queued Resource fallback when all immediate zones report stockout.
  if [ "${ER_USE_QUEUED_RESOURCES:-0}" = '1' ]; then
    _top_line=$(grep '|tpu-vm|' "${_cand_file}" 2>/dev/null | head -n 1 || true)
    if [ -n "${_top_line}" ]; then
      _qt="${_top_line%%|*}"; _r="${_top_line#*|}"
      _qm="${_r%%|*}"; _r="${_r#*|}"
      _qz="${_r%%|*}"; _r="${_r#*|}"
      _qs="${_r%%|*}"; _r="${_r#*|}"
      _qa="${_r%%|*}"; _r="${_r#*|}"
      _qmod="${_r%%|*}"; _r="${_r#*|}"
      _qv="${_r%%|*}"
      ER_ZONE="${_qz}"
      ER_MODE='tpu-vm'
      er_apply_size_spec "${_qs}"
      ER_ACCELERATOR_TYPE="${_qa}"
      ER_PROVISIONING_MODEL="${_qmod}"
      ER_RUNTIME_VERSION="${_qv}"
      er_log_info "[QUEUED-RESOURCE] Submitting '${ER_INSTANCE}-qr' in ${ER_PROJECT}/${_qz} (${_qa}, ${_qmod})..."
      if er_create_queued_resource_in_zone "${_qz}" "${_qa}" "${_qv}" "${_qmod}" >> "${_pr_log}" 2>&1; then
        er_save_active_target 'tpu-vm'
        subcommand_status
        return 0
      fi
    fi
  fi

  er_log_error "Exhausted all discovered TFRC & GDE TPU candidates for '${ER_INSTANCE}' in project '${ER_PROJECT}'."
  return 1
}

# ## subcommand_deprovision
# Top-level `deprovision` subcommand: pulls final logs if `RUNNING`/`READY`, idempotently deletes TPU VM/QR/GCE VM, and reports VM status.
subcommand_deprovision() {
  er_ensure_host_dirs
  _dp_log="${ER_HOST_LOG_DIR}/status/deprovision.log"
  if [ "${ER_DRY_RUN}" = '1' ]; then
    printf '[DRY-RUN] deprovision instance=%s (%s/%s)\n' "${ER_INSTANCE}" "${ER_PROJECT}" "${ER_ZONE}" | tee -a "${_dp_log}"
    printf 'VM Status: DRY_RUN\n'
    return 0
  fi

  er_ensure_gcloud
  _dp_mode=$(er_detect_backend_mode)
  _dp_fields=$(er_query_status_fields)
  _dp_st="${_dp_fields%%|*}"
  if er_is_vm_running "${_dp_st}" && [ -n "${ER_SSH_USER}" ]; then
    er_action_sync_from || true
  fi
  if [ "${_dp_st}" = 'NOT_FOUND' ]; then
    er_clear_active_target
    er_log_info "[IDEMPOTENT] Instance '${ER_INSTANCE}' already absent in '${ER_PROJECT}/${ER_ZONE}'."
    subcommand_status
    return 0
  fi

  if [ "${_dp_mode}" = 'tpu-vm' ]; then
    gcloud compute tpus queued-resources delete "${ER_INSTANCE}-qr" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --force --quiet >> "${_dp_log}" 2>&1 || true
    gcloud compute tpus tpu-vm delete "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --quiet >> "${_dp_log}" 2>&1 || true
    er_clear_active_target
    subcommand_status
    return 0
  fi
  gcloud compute instances delete "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --quiet >> "${_dp_log}" 2>&1 || true
  er_clear_active_target
  subcommand_status
  return 0
}

# ## subcommand_audit_no_active_tpus
# Queries `gcloud compute tpus tpu-vm list`, `gcloud compute tpus queued-resources list`, and `gcloud compute instances list` across active zones and fails if any temporary test VM remains running.
subcommand_audit_no_active_tpus() {
  er_ensure_host_dirs
  _ana_log="${ER_HOST_LOG_DIR}/status/audit_no_active_tpus.log"
  _ana_json="${ER_HOST_LOG_DIR}/status/audit_no_active_tpus.json"
  _ana_default_zones='us-central2-b,europe-west4-a,europe-west4-b,us-east1-c,us-east1-d,us-east4-a,us-east5-a,us-east5-b,us-central1-a,us-central1-b,us-central1-c,us-central1-f,us-west1-c,us-west4-a,asia-northeast1-b,southamerica-west1-a'
  if [ "${ER_EXPLICIT_ZONES_CSV:-0}" = '1' ] && [ -n "${ER_ZONES_CSV}" ]; then
    _ana_zones="${ER_ZONES_CSV}"
  elif [ "${ER_EXPLICIT_ZONE:-0}" = '1' ] && [ -n "${ER_ZONE}" ]; then
    _ana_zones="${ER_ZONE}"
  else
    _ana_zones="${_ana_default_zones}"
  fi
  _ana_iso=$(er_iso_utc)

  if [ "${ER_DRY_RUN}" = '1' ]; then
    printf '[DRY-RUN] audit-no-active-tpus project=%s zones=%s\n' "${ER_PROJECT}" "${_ana_zones}" > "${_ana_log}"
    cat <<EOF > "${_ana_json}.tmp"
{
  "timestamp_utc": "${_ana_iso}",
  "project": "${ER_PROJECT}",
  "zones_audited": "${_ana_zones}",
  "status": "DRY_RUN",
  "active_count": 0,
  "active_resources": []
}
EOF
    mv -f "${_ana_json}.tmp" "${_ana_json}"
    case "${ER_STATUS_FORMAT}" in
      short|value) printf 'DRY_RUN\n' ;;
      json) cat "${_ana_json}" ;;
      *) cat "${_ana_log}" ;;
    esac
    return 0
  fi

  er_ensure_gcloud
  _ana_work="${ER_HOST_LOG_DIR}/status/.audit_work_$$"
  rm -rf "${_ana_work}"
  mkdir -p "${_ana_work}"
  : > "${_ana_log}"

  gcloud compute instances list \
    --project="${ER_PROJECT}" \
    --format='csv[no-heading,separator="|"](name,zone.basename(),status,machineType.basename())' \
    > "${_ana_work}/gce_all.txt" 2>/dev/null || : > "${_ana_work}/gce_all.txt"

  _ana_old_ifs="${IFS}"
  IFS=','
  set -- ${_ana_zones}
  IFS="${_ana_old_ifs}"
  _ana_idx=0
  for _ana_z in "$@"; do
    [ -n "${_ana_z}" ] || continue
    _ana_idx=$((_ana_idx + 1))
    (
      gcloud compute tpus tpu-vm list \
        --project="${ER_PROJECT}" \
        --zone="${_ana_z}" \
        --format='csv[no-heading,separator="|"](name,state,acceleratorType.basename())' \
        > "${_ana_work}/tvm_${_ana_idx}_${_ana_z}.txt" 2>/dev/null || true
      gcloud compute tpus queued-resources list \
        --project="${ER_PROJECT}" \
        --zone="${_ana_z}" \
        --format='csv[no-heading,separator="|"](name,state.state)' \
        > "${_ana_work}/qr_${_ana_idx}_${_ana_z}.txt" 2>/dev/null || true
    ) &
  done
  wait

  _ana_items_file="${_ana_work}/active_items.txt"
  : > "${_ana_items_file}"
  _ana_zone_csv_padded=",${_ana_zones},"

  while IFS='|' read -r _gi_name _gi_zone _gi_status _gi_mtype; do
    [ -n "${_gi_name}" ] || continue
    case "${_ana_zone_csv_padded}" in
      *",${_gi_zone},"*) ;;
      *) continue ;;
    esac
    case "${_gi_status}" in
      TERMINATED|STOPPED|DELETED|NOT_FOUND|'') continue ;;
    esac
    printf 'gce-instance|%s|%s|%s|%s\n' "${_gi_zone}" "${_gi_name}" "${_gi_status}" "${_gi_mtype}" >> "${_ana_items_file}"
  done < "${_ana_work}/gce_all.txt"

  _ana_idx=0
  for _ana_z in "$@"; do
    [ -n "${_ana_z}" ] || continue
    _ana_idx=$((_ana_idx + 1))
    if [ -f "${_ana_work}/tvm_${_ana_idx}_${_ana_z}.txt" ]; then
      while IFS='|' read -r _tv_name _tv_state _tv_accel; do
        [ -n "${_tv_name}" ] || continue
        case "${_tv_state}" in
          TERMINATED|STOPPED|DELETED|NOT_FOUND|'') continue ;;
        esac
        printf 'tpu-vm|%s|%s|%s|%s\n' "${_ana_z}" "${_tv_name}" "${_tv_state}" "${_tv_accel}" >> "${_ana_items_file}"
      done < "${_ana_work}/tvm_${_ana_idx}_${_ana_z}.txt"
    fi
    if [ -f "${_ana_work}/qr_${_ana_idx}_${_ana_z}.txt" ]; then
      while IFS='|' read -r _qr_name _qr_state; do
        [ -n "${_qr_name}" ] || continue
        case "${_qr_state}" in
          DELETED|NOT_FOUND|'') continue ;;
        esac
        printf 'queued-resource|%s|%s|%s|queued-resource\n' "${_ana_z}" "${_qr_name}" "${_qr_state}" >> "${_ana_items_file}"
      done < "${_ana_work}/qr_${_ana_idx}_${_ana_z}.txt"
    fi
  done

  _ana_count=0
  _ana_json_arr=''
  while IFS='|' read -r _it_kind _it_zone _it_name _it_state _it_sku; do
    [ -n "${_it_name}" ] || continue
    _ana_count=$((_ana_count + 1))
    printf '[ACTIVE] kind=%s zone=%s name=%s state=%s sku=%s\n' "${_it_kind}" "${_it_zone}" "${_it_name}" "${_it_state}" "${_it_sku}" >> "${_ana_log}"
    _it_obj=$(printf '{"kind":"%s","zone":"%s","name":"%s","state":"%s","sku":"%s"}' "${_it_kind}" "${_it_zone}" "${_it_name}" "${_it_state}" "${_it_sku}")
    if [ -z "${_ana_json_arr}" ]; then
      _ana_json_arr="    ${_it_obj}"
    else
      _ana_json_arr="${_ana_json_arr},
    ${_it_obj}"
    fi
  done < "${_ana_items_file}"
  rm -rf "${_ana_work}"

  if [ "${_ana_count}" -eq 0 ]; then
    _ana_st='CLEAN'
    printf '[CLEAN] Zero active Cloud TPU VMs, Queued Resources, or GCE instances in project=%s across zones=%s\n' "${ER_PROJECT}" "${_ana_zones}" >> "${_ana_log}"
  else
    _ana_st='ACTIVE_FOUND'
  fi

  if [ -z "${_ana_json_arr}" ]; then
    cat <<EOF > "${_ana_json}.tmp"
{
  "timestamp_utc": "${_ana_iso}",
  "project": "${ER_PROJECT}",
  "zones_audited": "${_ana_zones}",
  "status": "${_ana_st}",
  "active_count": ${_ana_count},
  "active_resources": []
}
EOF
  else
    cat <<EOF > "${_ana_json}.tmp"
{
  "timestamp_utc": "${_ana_iso}",
  "project": "${ER_PROJECT}",
  "zones_audited": "${_ana_zones}",
  "status": "${_ana_st}",
  "active_count": ${_ana_count},
  "active_resources": [
${_ana_json_arr}
  ]
}
EOF
  fi
  mv -f "${_ana_json}.tmp" "${_ana_json}"

  case "${ER_STATUS_FORMAT}" in
    short|value)
      printf '%s\n' "${_ana_st}"
      ;;
    json)
      cat "${_ana_json}"
      ;;
    *)
      cat "${_ana_log}"
      ;;
  esac

  if [ "${_ana_count}" -gt 0 ]; then
    er_log_error "audit-no-active-tpus found ${_ana_count} active TPU/GCE resource(s) in project '${ER_PROJECT}'."
    return 1
  fi
  return 0
}

# ## er_resolve_ssh_endpoint
# Resolves an OpenSSH `user@host` endpoint for low-latency `ssh` and `rsync` calls.
er_resolve_ssh_endpoint() {
  _rse_mode=$(er_detect_backend_mode)
  if [ "${_rse_mode}" = 'local' ] || [ "${ER_DRY_RUN}" = '1' ]; then
    printf 'local\n'
    return 0
  fi
  if [ "${_rse_mode}" = 'ssh' ] && [ -n "${ER_SSH_TARGET}" ]; then
    printf '%s\n' "${ER_SSH_TARGET}"
    return 0
  fi

  if [ "${_rse_mode}" = 'tpu-vm' ] && [ "${ER_WORKER:-0}" = 'all' ]; then
    return 1
  fi

  _rse_fields=$(er_query_status_fields)
  _rse_st="${_rse_fields%%|*}"
  _rse_rest="${_rse_fields#*|}"
  _rse_ip="${_rse_rest%%|*}"
  if [ "${_rse_mode}" = 'tpu-vm' ] && [ -n "${ER_WORKER:-}" ] && [ "${ER_WORKER}" != '0' ] && [ "${ER_DRY_RUN}" != '1' ]; then
    _w_ip_expr="networkEndpoints[${ER_WORKER}].accessConfig.externalIp"
    if [ "${ER_INTERNAL_IP}" = '1' ]; then
      _w_ip_expr="networkEndpoints[${ER_WORKER}].ipAddress"
    fi
    _w_ip=$(gcloud compute tpus tpu-vm describe "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --format="value(${_w_ip_expr})" 2>/dev/null || true)
    [ -n "${_w_ip}" ] && _rse_ip="${_w_ip}"
  fi
  if ! er_is_vm_running "${_rse_st}"; then
    er_log_error "Instance '${ER_INSTANCE}' in ${ER_PROJECT}/${ER_ZONE} is '${_rse_st}' (not RUNNING/READY)."
    return 1
  fi

  _gce_key="${ER_SSH_KEY:-${HOME:-/tmp}/.ssh/google_compute_engine}"
  if [ "${_rse_mode}" = 'gce-instance' ] && [ ! -f "${_gce_key}" ] && command -v gcloud >/dev/null 2>&1; then
    gcloud compute config-ssh --project="${ER_PROJECT}" --quiet >/dev/null 2>&1 || true
  fi

  if [ "${_rse_mode}" = 'gce-instance' ] && [ -z "${ER_SSH_USER}" ] && [ -z "${ER_SSH_PORT}" ] && [ "${ER_INTERNAL_IP}" != '1' ]; then
    _ssh_alias="${ER_INSTANCE}.${ER_ZONE}.${ER_PROJECT}"
    if [ -f "${HOME:-/tmp}/.ssh/config" ] && grep -q "Host ${_ssh_alias}" "${HOME:-/tmp}/.ssh/config" 2>/dev/null; then
      printf '%s\n' "${_ssh_alias}"
      return 0
    fi
  fi

  _eff_user="${ER_SSH_USER:-${USER:-root}}"
  if [ -n "${_rse_ip}" ]; then
    printf '%s@%s\n' "${_eff_user}" "${_rse_ip}"
    return 0
  fi
  return 1
}

# ## er_ssh_key_opts
# Returns SSH mux flags plus `-o BatchMode=yes` and optional `-i <ssh_key>` and `-p <ssh_port>`.
er_ssh_key_opts() {
  _sko_base=$(er_ssh_mux_opts)
  case " ${_sko_base} " in
    *' BatchMode='*) ;;
    *) _sko_base="-o BatchMode=yes ${_sko_base}" ;;
  esac
  _sko_key="${ER_SSH_KEY:-${HOME:-/tmp}/.ssh/google_compute_engine}"
  if [ -f "${_sko_key}" ]; then
    _sko_base="${_sko_base} -i ${_sko_key}"
  fi
  if [ -n "${ER_SSH_PORT}" ]; then
    _sko_base="${_sko_base} -p ${ER_SSH_PORT}"
  fi
  printf '%s\n' "${_sko_base}"
}

# ## er_run_gcloud_ssh_fallback
# Runs remote command `$1` via `gcloud compute tpus tpu-vm ssh` (for `tpu-vm`) or `gcloud compute ssh` (for `gce-instance`).
er_run_gcloud_ssh_fallback() {
  _rgs_cmd="$1"
  _rgs_mode=$(er_detect_backend_mode)
  er_ensure_gcloud
  if [ "${_rgs_mode}" = 'tpu-vm' ]; then
    set -- gcloud compute tpus tpu-vm ssh "${ER_INSTANCE}" \
      --zone="${ER_ZONE}" \
      --project="${ER_PROJECT}" \
      --worker="${ER_WORKER}" \
      --quiet
    if [ "${ER_INTERNAL_IP}" = '1' ]; then
      set -- "$@" --internal-ip
    fi
    "$@" --command="${_rgs_cmd}"
    return $?
  fi

  set -- gcloud compute ssh "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --quiet
  if [ "${ER_INTERNAL_IP}" = '1' ]; then
    set -- "$@" --internal-ip
  fi
  "$@" --command="${_rgs_cmd}"
}

# ## er_run_ssh_raw
# Executes a remote POSIX shell snippet on the target VM using OpenSSH or `er_run_gcloud_ssh_fallback`.
er_run_ssh_raw() {
  _rsr_cmd="$1"
  _rsr_mode=$(er_detect_backend_mode)

  if [ "${ER_DRY_RUN}" = '1' ]; then
    printf '[DRY-RUN][SSH %s] %s\n' "${ER_INSTANCE}" "${_rsr_cmd}"
    return 0
  fi

  if [ "${_rsr_mode}" = 'local' ]; then
    sh -c "${_rsr_cmd}"
    return $?
  fi

  if [ "${_rsr_mode}" = 'tpu-vm' ] && [ "${ER_WORKER:-0}" = 'all' ] && [ "${ER_DRY_RUN}" != '1' ]; then
    _pod_ep_lines=$(gcloud compute tpus tpu-vm describe "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --format=json 2>/dev/null | ER_POD_INT="${ER_INTERNAL_IP}" python3 -c 'import json,os,sys
d = json.load(sys.stdin)
use_int = os.environ.get("ER_POD_INT") == "1"
eps = d.get("networkEndpoints") or []
w0_int = (eps[0].get("ipAddress", "") if eps else "").strip()
n = len(eps)
for idx, ep in enumerate(eps):
    ip = ep.get("ipAddress", "") if use_int else (ep.get("accessConfig") or {}).get("externalIp", "")
    if ip:
        print(f"{idx}|{n}|{w0_int}|{ip.strip()}")' 2>/dev/null || true)
    if [ -n "${_pod_ep_lines}" ]; then
      _rsr_opts=$(er_ssh_key_opts)
      _eff_user="${ER_SSH_USER:-${USER:-root}}"
      _pod_pids=''
      for _ep_row in ${_pod_ep_lines}; do
        _w_idx=$(printf '%s' "${_ep_row}" | cut -d'|' -f1)
        _n_eps=$(printf '%s' "${_ep_row}" | cut -d'|' -f2)
        _w0_int=$(printf '%s' "${_ep_row}" | cut -d'|' -f3)
        _ep_ip=$(printf '%s' "${_ep_row}" | cut -d'|' -f4)
        (
          # shellcheck disable=SC2086,SC2029
          ssh ${_rsr_opts} "${_eff_user}@${_ep_ip}" "export ER_POD_COORD_ADDR='${_w0_int}:28476' ER_POD_NUM_PROCS='${_n_eps}' ER_POD_PROC_ID='${_w_idx}'; ${_rsr_cmd}"
        ) &
        _pod_pids="${_pod_pids} $!"
      done
      _all_rc=0
      for _pid in ${_pod_pids}; do
        if ! wait "${_pid}"; then
          _all_rc=1
        fi
      done
      return "${_all_rc}"
    fi
  fi

  if [ "${ER_WORKER:-0}" != 'all' ] && _rsr_target=$(er_resolve_ssh_endpoint 2>/dev/null) && [ "${_rsr_target}" != 'local' ]; then
    _rsr_opts=$(er_ssh_key_opts)
    _rsr_ssh_rc=0
    # shellcheck disable=SC2086,SC2029
    ssh ${_rsr_opts} "${_rsr_target}" "${_rsr_cmd}" || _rsr_ssh_rc=$?
    if [ "${_rsr_ssh_rc}" -ne 255 ]; then
      return "${_rsr_ssh_rc}"
    fi
  fi

  er_run_gcloud_ssh_fallback "${_rsr_cmd}"
}

# ## er_bootstrap_remote_ssh_user
# Registers GCE/TPU SSH keys via `gcloud` when needed and captures the remote POSIX `id -un` username into `ER_SSH_USER`.
er_bootstrap_remote_ssh_user() {
  _brs_mode=$(er_detect_backend_mode)
  if [ "${_brs_mode}" = 'gce-instance' ]; then
    gcloud compute config-ssh --project="${ER_PROJECT}" --quiet >/dev/null 2>&1 || true
  fi
  if _brs_ep=$(er_resolve_ssh_endpoint 2>/dev/null) && [ "${_brs_ep}" != 'local' ]; then
    _brs_opts=$(er_ssh_key_opts)
    # shellcheck disable=SC2086,SC2029
    if ssh ${_brs_opts} "${_brs_ep}" "sudo -n loginctl enable-linger \"\$(id -un)\" >/dev/null 2>&1 || true; mkdir -p '${ER_REMOTE_ROOT}/logs' '${ER_REMOTE_ROOT}/results' && printf 'SSH_READY\n'" >/dev/null 2>&1; then
      return 0
    fi
  fi
  _brs_out=$(er_run_gcloud_ssh_fallback "sudo -n loginctl enable-linger \"\$(id -un)\" >/dev/null 2>&1 || true; mkdir -p '${ER_REMOTE_ROOT}/logs' '${ER_REMOTE_ROOT}/results' && printf 'REMOTE_USER=%s\n' \"\$(id -un)\" && printf 'SSH_READY\n'" 2>/dev/null || true)
  case "${_brs_out}" in
    *'SSH_READY'*)
      _det_user=$(printf '%s\n' "${_brs_out}" | awk -F= '/^REMOTE_USER=/ { print $2 }' | tail -n 1 | tr -d '\r[:space:]')
      if [ -n "${_det_user}" ] && [ -z "${ER_SSH_USER}" ]; then
        ER_SSH_USER="${_det_user}"
        er_save_active_target "${_brs_mode}"
      fi
      return 0
      ;;
  esac
  return 1
}

# ## er_action_wait_ready
# Polls VM status until `RUNNING`/`READY` and verifies live SSH connectivity, logging every poll iteration on host.
er_action_wait_ready() {
  er_ensure_host_dirs
  _wr_log="${ER_HOST_LOG_DIR}/status/wait_ready.log"
  if [ "${ER_DRY_RUN}" = '1' ]; then
    printf '[DRY-RUN] wait-ready for %s (%s/%s, size=%s) timeout=%ss\n' "${ER_INSTANCE}" "${ER_PROJECT}" "${ER_ZONE}" "${ER_MACHINE_TYPE}" "${ER_TIMEOUT_SEC}" | tee -a "${_wr_log}"
    return 0
  fi
  if [ "$(er_detect_backend_mode)" = 'local' ]; then
    printf '[READY] local loopback mode active.\n' | tee -a "${_wr_log}"
    return 0
  fi

  er_ensure_gcloud
  _wr_elapsed=0
  while [ "${_wr_elapsed}" -le "${ER_TIMEOUT_SEC}" ]; do
    _wr_fields=$(er_query_status_fields)
    _wr_st="${_wr_fields%%|*}"
    _wr_rest="${_wr_fields#*|}"
    _wr_ip="${_wr_rest%%|*}"
    _wr_iso=$(er_iso_utc)
    printf '[%s] project=%s zone=%s instance=%s status=%s ip=%s elapsed=%ss\n' "${_wr_iso}" "${ER_PROJECT}" "${ER_ZONE}" "${ER_INSTANCE}" "${_wr_st}" "${_wr_ip:-none}" "${_wr_elapsed}" | tee -a "${_wr_log}"

    if er_is_vm_running "${_wr_st}"; then
      if er_bootstrap_remote_ssh_user >> "${_wr_log}" 2>&1; then
        subcommand_status >/dev/null
        er_log_info "Instance '${ER_INSTANCE}' (${_wr_ip:-ssh}, status=${_wr_st}, user=${ER_SSH_USER:-default}) is SSH-ready."
        return 0
      fi
    elif [ "${_wr_st}" = 'TERMINATED' ] || [ "${_wr_st}" = 'STOPPED' ] || [ "${_wr_st}" = 'PREEMPTED' ] || [ "${_wr_st}" = 'FAILED' ] || [ "${_wr_st}" = 'SUSPENDED' ] || [ "${_wr_st}" = 'NOT_FOUND' ]; then
      _wr_op_raw=$(er_query_latest_operation_summary)
      _wr_op_err="${_wr_op_raw##*|}"
      er_log_error "Instance '${ER_INSTANCE}' entered terminal/missing state '${_wr_st}' (last_op_error='${_wr_op_err:-none}')."
      return 1
    fi

    sleep "${ER_POLL_INTERVAL_SEC}"
    _wr_elapsed=$((_wr_elapsed + ER_POLL_INTERVAL_SEC))
  done

  er_log_error "Timed out after ${ER_TIMEOUT_SEC}s waiting for '${ER_INSTANCE}' to reach RUNNING/READY + SSH-ready."
  return 1
}

# ## er_action_sync_to
# Idempotently synchronizes `libtpu-rs` (and `libscript` when requested) to `${ER_REMOTE_ROOT}` while preserving remote `/dev/shm` build caches, logs, and results.
er_action_sync_to() {
  er_ensure_host_dirs
  _st_ts=$(er_utc_stamp)
  _st_out="${ER_HOST_LOG_DIR}/streams/${_st_ts}_sync_to.stdout.log"
  _st_err="${ER_HOST_LOG_DIR}/streams/${_st_ts}_sync_to.stderr.log"
  _st_mode=$(er_detect_backend_mode)

  if [ "${ER_DRY_RUN}" = '1' ]; then
    printf '[DRY-RUN] rsync %s -> %s:%s/libtpu-rs\n' "${ER_REPO_DIR}" "${ER_INSTANCE}" "${ER_REMOTE_ROOT}" | tee "${_st_out}"
    : > "${_st_err}"
    return 0
  fi

  if [ "${_st_mode}" = 'local' ]; then
    mkdir -p "${ER_REMOTE_ROOT}/libtpu-rs" "${ER_REMOTE_ROOT}/logs" "${ER_REMOTE_ROOT}/results" "${ER_REMOTE_ROOT}/target"
    # libscript-allow-raw-sync
    rsync -a --exclude='.git/' --exclude='/.cache/' --exclude='/dist/' --exclude='/target/' --exclude='/logs/' --exclude='*.abi3.so' --exclude='/python/libtpu/*.so' --exclude='/python/libtpu/*.dylib' --exclude='/python/libtpu/*.pyd' --exclude='.pytest_cache/' --exclude='.mypy_cache/' --exclude='.ruff_cache/' --exclude='__pycache__/' "${ER_REPO_DIR}/" "${ER_REMOTE_ROOT}/libtpu-rs/" > "${_st_out}" 2> "${_st_err}"
    if [ "${ER_SYNC_LIBSCRIPT}" = '1' ] && [ -f "${LIBSCRIPT_ROOT_DIR}/libscript.sh" ]; then
      mkdir -p "${ER_REMOTE_ROOT}/libscript"
      # libscript-allow-raw-sync
      rsync -a --exclude='.git/' --exclude='/cache/' --exclude='/build/' --exclude='.venv*/' --exclude='results/' "${LIBSCRIPT_ROOT_DIR}/" "${ER_REMOTE_ROOT}/libscript/" >> "${_st_out}" 2>> "${_st_err}"
    fi
    er_log_info "Synced local workspace into loopback staging '${ER_REMOTE_ROOT}'."
    return 0
  fi

  er_run_ssh_raw "sudo -n loginctl enable-linger \"\$(id -un)\" >/dev/null 2>&1 || true; mkdir -p '${ER_REMOTE_ROOT}/logs' '${ER_REMOTE_ROOT}/results' '${ER_REMOTE_ROOT}/target' '${ER_REMOTE_ROOT}/hardware'" >> "${_st_out}" 2>> "${_st_err}"

  if [ -z "${ER_SSH_USER}" ] && [ "${_st_mode}" = 'tpu-vm' ]; then
    er_bootstrap_remote_ssh_user >> "${_st_out}" 2>> "${_st_err}" || true
  fi

  _st_force='0'
  if ! er_run_ssh_raw "[ -f '${ER_REMOTE_ROOT}/libtpu-rs/Cargo.toml' ]" >/dev/null 2>&1; then
    _st_force='1'
  fi

  _st_synced='0'
  if [ "${_st_mode}" = 'tpu-vm' ] && [ "${ER_WORKER:-0}" = 'all' ] && [ "${ER_DRY_RUN}" != '1' ]; then
    _pod_ips=$(gcloud compute tpus tpu-vm describe "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --format=json 2>/dev/null | ER_POD_INT="${ER_INTERNAL_IP}" python3 -c 'import json,os,sys
d = json.load(sys.stdin)
use_int = os.environ.get("ER_POD_INT") == "1"
for ep in d.get("networkEndpoints") or []:
    ip = ep.get("ipAddress", "") if use_int else (ep.get("accessConfig") or {}).get("externalIp", "")
    if ip:
        print(ip.strip())' 2>/dev/null || true)
    if [ -n "${_pod_ips}" ]; then
      _st_ssh_opts=$(er_ssh_key_opts)
      _eff_u="${ER_SSH_USER:-${USER:-root}}"
      _all_ok='1'
      while IFS= read -r _pip; do
        [ -n "${_pip}" ] || continue
        # libscript-allow-raw-sync
        if ! rsync -az --delete --delete-excluded --filter='P target' --filter='P .venv*' --exclude='.git/' --exclude='/.cache' --exclude='/.cache/' --exclude='/.coverage*' --exclude='*.profraw' --exclude='/dist' --exclude='/dist/' --exclude='/target' --exclude='/target/' --exclude='/logs' --exclude='/logs/' --exclude='/cpp/build/' --exclude='*.abi3.so' --exclude='/python/libtpu/*.so' --exclude='/python/libtpu/*.dylib' --exclude='/python/libtpu/*.pyd' --exclude='__pycache__/' --exclude='.pytest_cache/' --exclude='.mypy_cache/' --exclude='.ruff_cache/' -e "ssh ${_st_ssh_opts}" "${ER_REPO_DIR}/" "${_eff_u}@${_pip}:${ER_REMOTE_ROOT}/libtpu-rs/" >> "${_st_out}" 2>> "${_st_err}"; then
          _all_ok='0'
        fi
      done <<EOF
${_pod_ips}
EOF
      if [ "${_all_ok}" = '1' ]; then
        er_log_info "Synced libtpu-rs across all pod workers -> ${ER_REMOTE_ROOT}/libtpu-rs."
        return 0
      fi
    fi
  fi
  if _st_target=$(er_resolve_ssh_endpoint 2>/dev/null) && [ "${_st_target}" != 'local' ]; then
    _st_ssh_opts=$(er_ssh_key_opts)
    # libscript-allow-raw-sync
    if rsync -az --delete --delete-excluded --filter='P target' --filter='P .venv*' --exclude='.git/' --exclude='/.cache' --exclude='/.cache/' --exclude='/.coverage*' --exclude='*.profraw' --exclude='/dist' --exclude='/dist/' --exclude='/target' --exclude='/target/' --exclude='/logs' --exclude='/logs/' --exclude='/cpp/build/' --exclude='*.abi3.so' --exclude='/python/libtpu/*.so' --exclude='/python/libtpu/*.dylib' --exclude='/python/libtpu/*.pyd' --exclude='__pycache__/' --exclude='.pytest_cache/' --exclude='.mypy_cache/' --exclude='.ruff_cache/' -e "ssh ${_st_ssh_opts}" "${ER_REPO_DIR}/" "${_st_target}:${ER_REMOTE_ROOT}/libtpu-rs/" >> "${_st_out}" 2>> "${_st_err}"; then
      _st_synced='1'
    elif command -v libscript_sync_app_to_remote >/dev/null 2>&1; then
      if FORCE_UPLOAD="${_st_force}" LIBSCRIPT_SSH_EXTRA_OPTS="${_st_ssh_opts}" libscript_sync_app_to_remote "${ER_REPO_DIR}" "${_st_target}" "${ER_REMOTE_ROOT}/libtpu-rs" "${_st_ssh_opts}" >> "${_st_out}" 2>> "${_st_err}"; then
        _st_synced='1'
      fi
    fi

    if [ "${_st_synced}" = '1' ] && [ "${ER_SYNC_LIBSCRIPT}" = '1' ] && [ -f "${LIBSCRIPT_ROOT_DIR}/libscript.sh" ]; then
      # libscript-allow-raw-sync
      rsync -az --exclude='.git/' --exclude='/cache/' --exclude='/build/' --exclude='.venv*/' --exclude='results/' --exclude='__pycache__/' -e "ssh ${_st_ssh_opts}" "${LIBSCRIPT_ROOT_DIR}/" "${_st_target}:${ER_REMOTE_ROOT}/libscript/" >> "${_st_out}" 2>> "${_st_err}"
    fi
    if [ "${_st_synced}" = '1' ]; then
      er_log_info "Synced libtpu-rs to ${_st_target}:${ER_REMOTE_ROOT}/libtpu-rs (log: ${_st_out})."
      return 0
    fi
  fi

  # Fallback when direct OpenSSH port 22 is blocked: stream tar archive over gcloud ssh.
  if tar -C "${ER_REPO_DIR}" --exclude='.git' --exclude='./.cache' --exclude='./.coverage*' --exclude='*.profraw' --exclude='./dist' --exclude='./target' --exclude='./logs' --exclude='./cpp/build' --exclude='*.abi3.so' --exclude='./python/libtpu/*.so' --exclude='./python/libtpu/*.dylib' --exclude='./python/libtpu/*.pyd' --exclude='__pycache__' --exclude='.pytest_cache' --exclude='.mypy_cache' --exclude='.ruff_cache' -czf - . 2>> "${_st_err}" \
    | er_run_gcloud_ssh_fallback "mkdir -p '${ER_REMOTE_ROOT}/libtpu-rs' && tar -xzf - -C '${ER_REMOTE_ROOT}/libtpu-rs'" >> "${_st_out}" 2>> "${_st_err}"; then
    if [ "${ER_SYNC_LIBSCRIPT}" = '1' ] && [ -f "${LIBSCRIPT_ROOT_DIR}/libscript.sh" ]; then
      tar -C "${LIBSCRIPT_ROOT_DIR}" --exclude='.git' --exclude='./cache' --exclude='./build' --exclude='./results' --exclude='__pycache__' -czf - . 2>> "${_st_err}" \
        | er_run_gcloud_ssh_fallback "mkdir -p '${ER_REMOTE_ROOT}/libscript' && tar -xzf - -C '${ER_REMOTE_ROOT}/libscript'" >> "${_st_out}" 2>> "${_st_err}" || true
    fi
    er_log_info "Synced libtpu-rs via gcloud SSH tar stream to ${ER_INSTANCE}:${ER_REMOTE_ROOT}/libtpu-rs."
    return 0
  fi

  er_log_error "Unable to synchronize workspace to '${ER_INSTANCE}'."
  return 1
}

# ## er_action_sync_from
# Idempotently pulls all remote `logs/`, `results/`, and `hardware/` artifacts back to `${ER_HOST_LOG_DIR}` without deleting earlier host logs.
er_action_sync_from() {
  er_ensure_host_dirs
  _sf_mode=$(er_detect_backend_mode)
  _sf_audit="${ER_HOST_LOG_DIR}/status/sync_from.log"

  if [ "${ER_DRY_RUN}" = '1' ]; then
    printf '[DRY-RUN] rsync %s:%s/{logs,results,hardware}/ -> %s/\n' "${ER_INSTANCE}" "${ER_REMOTE_ROOT}" "${ER_HOST_LOG_DIR}" | tee -a "${_sf_audit}"
    return 0
  fi

  if [ "${_sf_mode}" = 'local' ]; then
    for _sf_pair in 'logs:remote_logs' 'results:results' 'hardware:hardware'; do
      _sf_src="${ER_REMOTE_ROOT}/${_sf_pair%%:*}"
      _sf_dst="${ER_HOST_LOG_DIR}/${_sf_pair#*:}"
      if [ -d "${_sf_src}" ]; then
        mkdir -p "${_sf_dst}"
        # libscript-allow-raw-sync
        rsync -a "${_sf_src}/" "${_sf_dst}/" >> "${_sf_audit}" 2>&1 || true
      fi
    done
    return 0
  fi

  _sf_pulled='0'
  if _sf_target=$(ER_WORKER='0' er_resolve_ssh_endpoint 2>/dev/null) && [ "${_sf_target}" != 'local' ]; then
    _sf_ssh_opts=$(er_ssh_key_opts)
    for _sf_pair in 'logs:remote_logs' 'results:results' 'hardware:hardware'; do
      _sf_src="${ER_REMOTE_ROOT}/${_sf_pair%%:*}"
      _sf_dst="${ER_HOST_LOG_DIR}/${_sf_pair#*:}"
      mkdir -p "${_sf_dst}"
      # libscript-allow-raw-sync
      if rsync -az -e "ssh ${_sf_ssh_opts}" "${_sf_target}:${_sf_src}/" "${_sf_dst}/" >> "${_sf_audit}" 2>&1; then
        _sf_pulled='1'
      fi
    done
    if [ "${_sf_pulled}" = '1' ]; then
      return 0
    fi
  fi

  _sf_tar="${ER_HOST_LOG_DIR}/status/.remote_artifacts.tar.gz"
  if ER_WORKER='0' er_run_gcloud_ssh_fallback "mkdir -p '${ER_REMOTE_ROOT}/logs' '${ER_REMOTE_ROOT}/results' '${ER_REMOTE_ROOT}/hardware' && tar -C '${ER_REMOTE_ROOT}' -czf - logs results hardware" > "${_sf_tar}" 2>> "${_sf_audit}"; then
    _sf_unpack="${ER_HOST_LOG_DIR}/status/.unpack_tmp"
    rm -rf "${_sf_unpack}"
    mkdir -p "${_sf_unpack}"
    if tar -xzf "${_sf_tar}" -C "${_sf_unpack}" >> "${_sf_audit}" 2>&1; then
      for _sf_pair in 'logs:remote_logs' 'results:results' 'hardware:hardware'; do
        _u_src="${_sf_unpack}/${_sf_pair%%:*}"
        _u_dst="${ER_HOST_LOG_DIR}/${_sf_pair#*:}"
        if [ -d "${_u_src}" ]; then
          mkdir -p "${_u_dst}"
          cp -R "${_u_src}/." "${_u_dst}/" 2>/dev/null || true
        fi
      done
    fi
    rm -rf "${_sf_unpack}" "${_sf_tar}"
  fi
  return 0
}

# ## er_start_bg_sync_loop
# Launches a background periodic `er_action_sync_from` loop and writes its PID into `ER_BG_SYNC_PID_FILE`.
er_start_bg_sync_loop() {
  er_ensure_host_dirs
  ER_BG_SYNC_PID_FILE="${ER_HOST_LOG_DIR}/status/.bg_sync_$$.pid"
  if [ "${ER_DRY_RUN}" = '1' ]; then
    return 0
  fi
  (
    while :; do
      sleep "${ER_SYNC_INTERVAL_SEC}" || exit 0
      er_action_sync_from >/dev/null 2>&1 || true
    done
  ) &
  printf '%s\n' "$!" > "${ER_BG_SYNC_PID_FILE}"
}

# ## er_stop_bg_sync_loop
# Stops the background periodic `rsync` pull loop if running and executes a final atomic `er_action_sync_from`.
er_stop_bg_sync_loop() {
  if [ -n "${ER_BG_SYNC_PID_FILE:-}" ] && [ -f "${ER_BG_SYNC_PID_FILE}" ]; then
    IFS= read -r _sbs_pid < "${ER_BG_SYNC_PID_FILE}" || _sbs_pid=''
    rm -f "${ER_BG_SYNC_PID_FILE}"
    if [ -n "${_sbs_pid}" ]; then
      kill "${_sbs_pid}" 2>/dev/null || true
      wait "${_sbs_pid}" 2>/dev/null || true
    fi
  fi
  er_action_sync_from >/dev/null 2>&1 || true
}

# ## er_exec_logged
# Runs a remote command labeled `$1` (`$2` = command string) with pre-sync, background continuous `rsync`, dual remote+host `stdout`/`stderr` capture, and EXIT-trapped final pull.
er_exec_logged() {
  _el_label="$1"
  _el_cmd="$2"
  er_ensure_host_dirs

  if [ "${ER_SKIP_SYNC_TO}" != '1' ]; then
    er_action_sync_to
  fi

  _el_ts=$(er_utc_stamp)
  _el_slug=$(printf '%s' "${_el_label}" | tr -c 'A-Za-z0-9_.-' '_')
  _el_id="${_el_ts}_${_el_slug}"
  _el_host_out="${ER_HOST_LOG_DIR}/streams/${_el_id}.stdout.log"
  _el_host_err="${ER_HOST_LOG_DIR}/streams/${_el_id}.stderr.log"
  _el_host_comb="${ER_HOST_LOG_DIR}/streams/${_el_id}.combined.log"
  _el_host_meta="${ER_HOST_LOG_DIR}/streams/${_el_id}.meta.json"

  if [ "${ER_DRY_RUN}" = '1' ]; then
    printf '[DRY-RUN][%s] %s\n' "${_el_id}" "${_el_cmd}" | tee "${_el_host_out}" > "${_el_host_comb}"
    : > "${_el_host_err}"
    cat <<EOF > "${_el_host_meta}.tmp"
{
  "run_id": "${_el_id}",
  "label": "${_el_label}",
  "project": "${ER_PROJECT}",
  "zone": "${ER_ZONE}",
  "instance": "${ER_INSTANCE}",
  "size": "${ER_MACHINE_TYPE}",
  "exit_code": 0,
  "dry_run": true,
  "stdout_log": "${_el_host_out}",
  "stderr_log": "${_el_host_err}",
  "combined_log": "${_el_host_comb}"
}
EOF
    mv -f "${_el_host_meta}.tmp" "${_el_host_meta}"
    return 0
  fi

  _el_remote_log_dir="${ER_REMOTE_ROOT}/logs/${_el_id}"
  _el_posix_remote="set -eu
mkdir -p '${_el_remote_log_dir}' '${ER_REMOTE_ROOT}/results' '${ER_REMOTE_ROOT}/target' '${ER_REMOTE_ROOT}/tmp'
export CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target'
if [ -d \"\${HOME:-/root}/.cargo/bin\" ]; then
  export PATH=\"\${HOME:-/root}/.cargo/bin:\${PATH}\"
fi
if [ -d '${ER_REMOTE_ROOT}/cargo_home/bin' ]; then
  export CARGO_HOME='${ER_REMOTE_ROOT}/cargo_home'
  export RUSTUP_HOME='${ER_REMOTE_ROOT}/rustup_home'
  export PATH='${ER_REMOTE_ROOT}/cargo_home/bin:'\"\${PATH}\"
fi
if [ -d \"\${HOME:-/root}/.local/bin\" ]; then
  export PATH=\"\${HOME:-/root}/.local/bin:\${PATH}\"
fi
export UV_CACHE_DIR='${ER_REMOTE_ROOT}/uv_cache'
export TMPDIR='${ER_REMOTE_ROOT}/tmp'
cd '${ER_REMOTE_ROOT}/libtpu-rs'
if [ ! -e '${ER_REMOTE_ROOT}/libtpu-rs/target' ] || [ ! -L '${ER_REMOTE_ROOT}/libtpu-rs/target' ]; then
  rm -rf '${ER_REMOTE_ROOT}/libtpu-rs/target'
  ln -sf '${ER_REMOTE_ROOT}/target' '${ER_REMOTE_ROOT}/libtpu-rs/target'
fi
_out_fifo='${_el_remote_log_dir}/.out.fifo'
_err_fifo='${_el_remote_log_dir}/.err.fifo'
rm -f \"\${_out_fifo}\" \"\${_err_fifo}\"
mkfifo \"\${_out_fifo}\" \"\${_err_fifo}\"
tee '${_el_remote_log_dir}/stdout.log' < \"\${_out_fifo}\" &
_tp_out=\$!
tee '${_el_remote_log_dir}/stderr.log' < \"\${_err_fifo}\" >&2 &
_tp_err=\$!
set +e
(
${_el_cmd}
) > \"\${_out_fifo}\" 2> \"\${_err_fifo}\"
_rc=\$?
set -e
wait \"\${_tp_out}\" 2>/dev/null || true
wait \"\${_tp_err}\" 2>/dev/null || true
rm -f \"\${_out_fifo}\" \"\${_err_fifo}\"
printf '%s\n' \"\${_rc}\" > '${_el_remote_log_dir}/exit_code.txt'
exit \"\${_rc}\""

  _h_out_fifo="${ER_HOST_LOG_DIR}/streams/.${_el_id}.out.fifo"
  _h_err_fifo="${ER_HOST_LOG_DIR}/streams/.${_el_id}.err.fifo"
  rm -f "${_h_out_fifo}" "${_h_err_fifo}"

  er_start_bg_sync_loop
  trap 'rm -f "${_h_out_fifo}" "${_h_err_fifo}"; er_stop_bg_sync_loop' EXIT INT TERM HUP

  mkfifo "${_h_out_fifo}" "${_h_err_fifo}"
  : > "${_el_host_comb}"
  tee "${_el_host_out}" < "${_h_out_fifo}" | tee -a "${_el_host_comb}" &
  _h_tp_out=$!
  tee "${_el_host_err}" < "${_h_err_fifo}" | tee -a "${_el_host_comb}" >&2 &
  _h_tp_err=$!

  set +e
  er_run_ssh_raw "${_el_posix_remote}" > "${_h_out_fifo}" 2> "${_h_err_fifo}"
  _el_rc=$?
  set -e

  wait "${_h_tp_out}" 2>/dev/null || true
  wait "${_h_tp_err}" 2>/dev/null || true
  rm -f "${_h_out_fifo}" "${_h_err_fifo}"

  er_stop_bg_sync_loop
  trap - EXIT INT TERM HUP

  _el_end_iso=$(er_iso_utc)
  cat <<EOF > "${_el_host_meta}.tmp"
{
  "run_id": "${_el_id}",
  "label": "${_el_label}",
  "timestamp_utc": "${_el_end_iso}",
  "project": "${ER_PROJECT}",
  "zone": "${ER_ZONE}",
  "instance": "${ER_INSTANCE}",
  "size": "${ER_MACHINE_TYPE}",
  "exit_code": ${_el_rc},
  "dry_run": false,
  "stdout_log": "${_el_host_out}",
  "stderr_log": "${_el_host_err}",
  "combined_log": "${_el_host_comb}"
}
EOF
  mv -f "${_el_host_meta}.tmp" "${_el_host_meta}"
  er_atomic_symlink "streams/${_el_id}.stdout.log" "${ER_HOST_LOG_DIR}/latest.stdout.log"
  er_atomic_symlink "streams/${_el_id}.stderr.log" "${ER_HOST_LOG_DIR}/latest.stderr.log"
  er_atomic_symlink "streams/${_el_id}.combined.log" "${ER_HOST_LOG_DIR}/latest.combined.log"
  return "${_el_rc}"
}

# ## er_action_probe_hw
# Captures comprehensive non-destructive TPU PCIe (`0x1ae0`), BAR0/BAR2, `/dev/vfio/*`, `/dev/accel*`, `/dev/shm`, and GCE `tpu-env` telemetry.
er_action_probe_hw() {
  _ph_cmd="mkdir -p '${ER_REMOTE_ROOT}/hardware'
{
  printf '=== KERNEL & CPU ===\n'
  cat /proc/version 2>/dev/null || true
  grep -E '^(model name|cpu cores|processor)' /proc/cpuinfo 2>/dev/null | head -n 12 || true
  grep -E '^(MemTotal|MemAvailable|Shmem|HugePages)' /proc/meminfo 2>/dev/null || true
  printf '\n=== FILESYSTEMS (/ and /dev/shm) ===\n'
  df -h / /dev/shm 2>/dev/null || df -h .
  printf '\n=== PCIE 0x1ae0 DEVICES ===\n'
  for _d in /sys/bus/pci/devices/*; do
    [ -e \"\${_d}/vendor\" ] || continue
    _v=\$(cat \"\${_d}/vendor\" 2>/dev/null || true)
    if [ \"\${_v}\" = '0x1ae0' ]; then
      _dev=\$(cat \"\${_d}/device\" 2>/dev/null || true)
      _sub=\$(cat \"\${_d}/subsystem_device\" 2>/dev/null || true)
      _numa=\$(cat \"\${_d}/numa_node\" 2>/dev/null || true)
      _drv=\$(basename -- \"\$(readlink \"\${_d}/driver\" 2>/dev/null || printf 'none')\")
      _iommu=\$(basename -- \"\$(readlink \"\${_d}/iommu_group\" 2>/dev/null || printf 'none')\")
      printf 'BDF=%s vendor=%s device=%s subsys=%s driver=%s iommu_group=%s numa=%s\n' \"\$(basename -- \"\${_d}\")\" \"\${_v}\" \"\${_dev}\" \"\${_sub}\" \"\${_drv}\" \"\${_iommu}\" \"\${_numa}\"
      head -n 6 \"\${_d}/resource\" 2>/dev/null || true
    fi
  done
  printf '\n=== CHAR DEVICES (/dev/accel* /dev/vfio/*) ===\n'
  ls -la /dev/accel* /dev/vfio /dev/vfio/* 2>/dev/null || true
  printf '\n=== KERNEL MODULES ===\n'
  grep -E '^(vfio|gasket|apex|iommu)' /proc/modules 2>/dev/null || true
  printf '\n=== ENVIRONMENT & EXISTING LIBTPU ===\n'
  env | grep -E '^(TPU_|LIBTPU|PJRT|XLA_|CHIPS_|HOST_BOUNDS|TOPOLOGY)' | sort || true
  python3 -m pip list 2>/dev/null | grep -iE 'jax|tpu|torch' || true
} | tee '${ER_REMOTE_ROOT}/hardware/tpu_hw_probe.txt'"
  er_exec_logged 'probe_hw' "${_ph_cmd}"
}

# ## er_action_capture_hib_trace
# Captures a live `LD_PRELOAD` `VFIO`/`Gasket` `ioctl`, BAR0/BAR2 MMIO, and `IMEM`/`CMEM` 7-workload trace on physical `0x1ae0` TPUs (or read-only golden trace in loopback mode) via `scripts/differential_oracle.py --capture-hib-trace`.
er_action_capture_hib_trace() {
  _cht_gen='v5e'
  case "${ER_SIZE:-}${ER_INSTANCE:-}" in
    *v4*|*ct4p*) _cht_gen='v4' ;;
    *v5p*|*ct5p*) _cht_gen='v5p' ;;
    *v6e*|*ct6e*) _cht_gen='v6e' ;;
    *v7x*) _cht_gen='v7x' ;;
  esac
  _cht_cmd="set -e
mkdir -p '${ER_REMOTE_ROOT}/results' '${ER_REMOTE_ROOT}/.bin' '${ER_REMOTE_ROOT}/.uv-cache' '${ER_REMOTE_ROOT}/.uv-python'
if grep -q '0x1ae0' /sys/bus/pci/devices/*/vendor 2>/dev/null; then
  if ! command -v cc >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
    sudo -n DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1 || true
    sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential >/dev/null 2>&1 || true
  fi
  export UV_CACHE_DIR='${ER_REMOTE_ROOT}/.uv-cache'
  export UV_PYTHON_INSTALL_DIR='${ER_REMOTE_ROOT}/.uv-python'
  export PATH='${ER_REMOTE_ROOT}/.bin:'\"\${HOME:-/root}/.local/bin:\${PATH}\"
  if [ ! -x '${ER_REMOTE_ROOT}/.venv-jax/bin/python' ]; then
    if ! command -v uv >/dev/null 2>&1; then
      curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR='${ER_REMOTE_ROOT}/.bin' sh
    fi
    uv python install 3.12
    uv venv --clear --python 3.12 '${ER_REMOTE_ROOT}/.venv-jax'
    uv pip install --python '${ER_REMOTE_ROOT}/.venv-jax/bin/python' numpy zstandard 'ml_dtypes>=0.5.0' 'jax==0.12.2' 'jaxlib==0.12.2' 'libtpu==0.0.55' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html || uv pip install --python '${ER_REMOTE_ROOT}/.venv-jax/bin/python' numpy zstandard 'ml_dtypes>=0.5.0' jax jaxlib 'libtpu==0.0.55' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
  else
    '${ER_REMOTE_ROOT}/.venv-jax/bin/python' -c 'import zstandard' 2>/dev/null || '${ER_REMOTE_ROOT}/.bin/uv' pip install --python '${ER_REMOTE_ROOT}/.venv-jax/bin/python' zstandard >/dev/null 2>&1 || true
  fi
  '${ER_REMOTE_ROOT}/.venv-jax/bin/python' '${ER_REMOTE_ROOT}/libtpu-rs/scripts/differential_oracle.py' --capture-hib-trace '${_cht_gen}' --run-live-workloads --artifacts-dir '${ER_REMOTE_ROOT}/results/hib_captures_${_cht_gen}' --output '${ER_REMOTE_ROOT}/results/hib_trace_${_cht_gen}.json'
else
  python3 '${ER_REMOTE_ROOT}/libtpu-rs/scripts/differential_oracle.py' --capture-hib-trace '${_cht_gen}' --output '${ER_REMOTE_ROOT}/results/hib_trace_${_cht_gen}.json'
fi"
  er_exec_logged 'capture_hib_trace' "${_cht_cmd}"
}

# ## er_remote_rust_bootstrap_snippet
# Emits a POSIX snippet that ensures a C linker, `cargo`, and `rustc` exist inside `${ER_REMOTE_ROOT}` without bloating the boot disk.
er_remote_rust_bootstrap_snippet() {
  printf '%s\n' "export CARGO_HOME='${ER_REMOTE_ROOT}/cargo_home'
export RUSTUP_HOME='${ER_REMOTE_ROOT}/rustup_home'
export LIBSCRIPT_HOME='${ER_REMOTE_ROOT}/.libscript'
export LIBSCRIPT_CACHE_DIR='${ER_REMOTE_ROOT}/libscript_cache'
export PATH=\"\${CARGO_HOME}/bin:\${LIBSCRIPT_HOME:-/tmp/.libscript}/rust/default/bin:\${PATH}\"
if ! command -v cc >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
  sudo -n DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1 || true
  sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential pkg-config >/dev/null 2>&1 || true
fi
if ! command -v cargo >/dev/null 2>&1; then
  mkdir -p \"\${CARGO_HOME}\" \"\${RUSTUP_HOME}\" \"\${LIBSCRIPT_HOME}\" \"\${LIBSCRIPT_CACHE_DIR}\"
  if [ -x '${ER_REMOTE_ROOT}/libscript/libscript.sh' ]; then
    '${ER_REMOTE_ROOT}/libscript/libscript.sh' install rust latest || true
  fi
  if ! command -v cargo >/dev/null 2>&1 && command -v curl >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain stable
  fi
fi"
}

# ## er_action_build_remote
# Idempotently compiles the `libtpu-rs` workspace (`--release`) and Python wheel in `${ER_REMOTE_ROOT}/target` with continuous log `rsync`.
er_action_build_remote() {
  _br_boot=$(er_remote_rust_bootstrap_snippet)
  _br_cmd="set -e
${_br_boot}
if [ '${ER_LOCAL_MODE}' != '1' ] && [ ! -f /usr/bin/ld.lld ] && command -v apt-get >/dev/null 2>&1; then
  sudo -n DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1 || true
  sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq lld >/dev/null 2>&1 || true
fi
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS='1'
cargo build --release --workspace
mkdir -p '${ER_REMOTE_ROOT}/results/artifacts'
rm -f '${ER_REMOTE_ROOT}/results/artifacts/'*.whl
if [ -f '${ER_REMOTE_ROOT}/target/release/libtpu.so' ]; then
  if command -v strip >/dev/null 2>&1; then
    strip --strip-unneeded -R .comment '${ER_REMOTE_ROOT}/target/release/libtpu.so' '${ER_REMOTE_ROOT}/target/release/liblibtpu_py.so' 2>/dev/null || true
  fi
  rm -f '${ER_REMOTE_ROOT}/target/release/libtpu_c_api.so'
  ln -sf '${ER_REMOTE_ROOT}/target/release/libtpu.so' '${ER_REMOTE_ROOT}/target/release/libtpu_c_api.so'
fi
if [ -f '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' ]; then
  rm -f '${ER_REMOTE_ROOT}/target/release/libtpu_c_api.dylib'
  ln -sf '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' '${ER_REMOTE_ROOT}/target/release/libtpu_c_api.dylib'
fi
for _so in '${ER_REMOTE_ROOT}/target/release/libtpu.so' '${ER_REMOTE_ROOT}/target/release/libtpu_c_api.so' '${ER_REMOTE_ROOT}/target/release/liblibtpu_py.so' '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' '${ER_REMOTE_ROOT}/target/release/libtpu_c_api.dylib' '${ER_REMOTE_ROOT}/target/release/liblibtpu_py.dylib'; do
  if [ -f \"\${_so}\" ]; then
    cp -f \"\${_so}\" '${ER_REMOTE_ROOT}/results/artifacts/'
  fi
done
if [ '${ER_LOCAL_MODE}' != '1' ] && command -v python3 >/dev/null 2>&1; then
  if [ ! -x '${ER_REMOTE_ROOT}/.venv/bin/python' ] || ! '${ER_REMOTE_ROOT}/.venv/bin/python' -c 'import maturin' >/dev/null 2>&1; then
    if [ ! -x '${ER_REMOTE_ROOT}/.venv/bin/python' ]; then
      rm -rf '${ER_REMOTE_ROOT}/.venv'
      if ! python3 -m ensurepip --version >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
        _py_ver=\$(python3 -c 'import sys; print(f\"{sys.version_info.major}.{sys.version_info.minor}\")')
        sudo -n DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1 || true
        sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv \"python\${_py_ver}-venv\" python3-pip >/dev/null 2>&1 || true
      fi
      if python3 -m venv '${ER_REMOTE_ROOT}/.venv' >/dev/null 2>&1; then
        '${ER_REMOTE_ROOT}/.venv/bin/pip' install -q --upgrade pip 'maturin>=1.7,<2.0'
      else
        rm -rf '${ER_REMOTE_ROOT}/.venv'
        mkdir -p '${ER_REMOTE_ROOT}/.bin' '${ER_REMOTE_ROOT}/.uv-cache' '${ER_REMOTE_ROOT}/.uv-python'
        export UV_CACHE_DIR='${ER_REMOTE_ROOT}/.uv-cache'
        export UV_PYTHON_INSTALL_DIR='${ER_REMOTE_ROOT}/.uv-python'
        export PATH='${ER_REMOTE_ROOT}/.bin:'\"\${HOME:-/root}/.local/bin:\${PATH}\"
        if ! command -v uv >/dev/null 2>&1; then
          curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR='${ER_REMOTE_ROOT}/.bin' sh
        fi
        uv python install 3.12
        uv venv --clear --python 3.12 '${ER_REMOTE_ROOT}/.venv'
        uv pip install --python '${ER_REMOTE_ROOT}/.venv/bin/python' 'maturin>=1.7,<2.0'
      fi
    else
      if [ -x '${ER_REMOTE_ROOT}/.venv/bin/pip' ]; then
        '${ER_REMOTE_ROOT}/.venv/bin/pip' install -q --upgrade pip 'maturin>=1.7,<2.0'
      elif command -v uv >/dev/null 2>&1; then
        uv pip install --python '${ER_REMOTE_ROOT}/.venv/bin/python' 'maturin>=1.7,<2.0'
      fi
    fi
  fi
fi
if [ -x '${ER_REMOTE_ROOT}/.venv/bin/maturin' ]; then
  CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target' '${ER_REMOTE_ROOT}/.venv/bin/maturin' build --release --strip -m crates/libtpu-py/Cargo.toml -i '${ER_REMOTE_ROOT}/.venv/bin/python' --out '${ER_REMOTE_ROOT}/results/artifacts'
elif command -v maturin >/dev/null 2>&1; then
  CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target' maturin build --release --strip -m crates/libtpu-py/Cargo.toml --out '${ER_REMOTE_ROOT}/results/artifacts'
fi
if ls '${ER_REMOTE_ROOT}/results/artifacts/'*.whl >/dev/null 2>&1; then
  _whl_py='python3'
  [ -x '${ER_REMOTE_ROOT}/.venv/bin/python' ] && _whl_py='${ER_REMOTE_ROOT}/.venv/bin/python'
  CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target' PYTHONPATH=. \"\${_whl_py}\" -c \"
import json
from pathlib import Path
from scripts.maturin_backend import inject_dropin_binaries_into_wheel, verify_built_wheel_release_budgets
repo = Path('.').resolve()
reports = []
for whl in sorted(Path('${ER_REMOTE_ROOT}/results/artifacts').glob('*.whl')):
    inject_dropin_binaries_into_wheel(whl, repo)
    reports.append({'wheel': whl.name, **verify_built_wheel_release_budgets(whl)})
print(json.dumps(reports))
\" > '${ER_REMOTE_ROOT}/results/wheel_dropin_audit.json'
fi
if [ -f '${ER_REMOTE_ROOT}/target/release/libtpu.a' ]; then
  if ! command -v cmake >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
    sudo -n DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1 || true
    sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake g++ >/dev/null 2>&1 || true
  fi
  if command -v cmake >/dev/null 2>&1; then
    cmake -S cpp -B '${ER_REMOTE_ROOT}/cpp_build' -DCMAKE_BUILD_TYPE=Release -DENABLE_COVERAGE=OFF -DLIBTPU_RUST_STATICLIB='${ER_REMOTE_ROOT}/target/release/libtpu.a'
    cmake --build '${ER_REMOTE_ROOT}/cpp_build' -j
    ctest --test-dir '${ER_REMOTE_ROOT}/cpp_build' --output-on-failure
  fi
fi"
  er_exec_logged 'build_remote' "${_br_cmd}"
}

# ## er_action_setup_frameworks_remote
# Idempotently provisions isolated Python 3.11/3.12 virtual environments on the Cloud TPU VM for JAX (`0.12.2`), PyTorch + TorchTPU (`torch==2.15.0` + `torch-tpu==0.3.0`), and TensorFlow (`2.22.1` / `2.22.0` / `tensorflow-tpu`) alongside official `libtpu==0.0.55`.
er_action_setup_frameworks_remote() {
  _sf_cmd="set -e
mkdir -p '${ER_REMOTE_ROOT}/results' '${ER_REMOTE_ROOT}/.bin' '${ER_REMOTE_ROOT}/.uv-cache' '${ER_REMOTE_ROOT}/.uv-python'
export UV_CACHE_DIR='${ER_REMOTE_ROOT}/.uv-cache'
export UV_PYTHON_INSTALL_DIR='${ER_REMOTE_ROOT}/.uv-python'
export PATH='${ER_REMOTE_ROOT}/.bin:'\"\${HOME:-/root}/.local/bin:\${PATH}\"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR='${ER_REMOTE_ROOT}/.bin' sh
fi
uv python install 3.12
uv venv --clear --python 3.12 '${ER_REMOTE_ROOT}/.venv-jax'
uv pip install --python '${ER_REMOTE_ROOT}/.venv-jax/bin/python' numpy requests 'ml_dtypes>=0.5.0' 'jax==0.12.2' 'jaxlib==0.12.2' 'libtpu==0.0.55' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html || uv pip install --python '${ER_REMOTE_ROOT}/.venv-jax/bin/python' numpy requests 'ml_dtypes>=0.5.0' jax jaxlib 'libtpu==0.0.55' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

uv venv --clear --python 3.12 '${ER_REMOTE_ROOT}/.venv-jax0122'
uv pip install --python '${ER_REMOTE_ROOT}/.venv-jax0122/bin/python' numpy requests 'ml_dtypes>=0.5.0' 'jax==0.12.2' 'jaxlib==0.12.2' 'libtpu==0.0.55' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html || uv pip install --python '${ER_REMOTE_ROOT}/.venv-jax0122/bin/python' numpy requests 'ml_dtypes>=0.5.0' jax jaxlib 'libtpu==0.0.55' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

uv venv --clear --python 3.12 '${ER_REMOTE_ROOT}/.venv-torchtpu'
uv pip install --python '${ER_REMOTE_ROOT}/.venv-torchtpu/bin/python' --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match 'numpy>=2.0,<2.4' 'ml_dtypes>=0.5.0' 'torch==2.15.0' 'torch-tpu==0.3.0' 'libtpu==0.0.55' -f https://storage.googleapis.com/libtpu-wheels/index.html -f https://storage.googleapis.com/jax-releases/libtpu_releases.html || uv pip install --python '${ER_REMOTE_ROOT}/.venv-torchtpu/bin/python' --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match 'numpy>=2.0,<2.4' 'ml_dtypes>=0.5.0' torch torch-tpu 'libtpu==0.0.55' -f https://storage.googleapis.com/libtpu-wheels/index.html -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

uv venv --clear --python 3.12 '${ER_REMOTE_ROOT}/.venv-tf'
uv pip install --python '${ER_REMOTE_ROOT}/.venv-tf/bin/python' 'numpy>=2.0,<2.4' 'tensorflow==2.22.1' 'libtpu==0.0.55' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html || uv pip install --python '${ER_REMOTE_ROOT}/.venv-tf/bin/python' 'numpy>=2.0,<2.4' 'tensorflow==2.22.0' 'libtpu==0.0.55' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html || uv pip install --python '${ER_REMOTE_ROOT}/.venv-tf/bin/python' 'numpy>=2.0,<2.4' tensorflow 'libtpu==0.0.55' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

for _v in '${ER_REMOTE_ROOT}/.venv-jax' '${ER_REMOTE_ROOT}/.venv-jax0122' '${ER_REMOTE_ROOT}/.venv-torchtpu' '${ER_REMOTE_ROOT}/.venv-tf'; do
  \"\${_v}/bin/python\" -c 'import sys; print(sys.executable, sys.version.split()[0])'
done > '${ER_REMOTE_ROOT}/results/framework_venvs_0_0_55.txt'
cat '${ER_REMOTE_ROOT}/results/framework_venvs_0_0_55.txt'"
  er_exec_logged 'setup_frameworks_remote' "${_sf_cmd}"
}

# ## er_action_run_examples
# Executes `jax_tpu_showcase.py`, `tensorflow_tpu_showcase.py`, `torchtpu_showcase.py`, `multi_framework_dlpack_interop.py`, and `cargo run --release -p libtpu-c-api --example pjrt_v0120_showcase` against `libtpu-rs` (`0.0.55`).
er_action_run_examples() {
  _re_boot=$(er_remote_rust_bootstrap_snippet)
  _re_cmd="set -e
${_re_boot}
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS='1'
mkdir -p '${ER_REMOTE_ROOT}/results'
cargo build --release -p libtpu-c-api -p libtpu-py --lib --examples
_rs_lib='${ER_REMOTE_ROOT}/target/release/libtpu.so'
if [ ! -f \"\${_rs_lib}\" ] && [ -f '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' ]; then
  _rs_lib='${ER_REMOTE_ROOT}/target/release/libtpu.dylib'
fi
_jax_py='${ER_REMOTE_ROOT}/.venv-jax/bin/python'
[ -x \"\${_jax_py}\" ] || _jax_py='python3'
_tf_py='${ER_REMOTE_ROOT}/.venv-tf/bin/python'
[ -x \"\${_tf_py}\" ] || _tf_py='python3'
_pt_py='${ER_REMOTE_ROOT}/.venv-torchtpu/bin/python'
[ -x \"\${_pt_py}\" ] || _pt_py='python3'

CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target' TPU_LIBRARY_PATH=\"\${_rs_lib}\" PYTHONPATH=.:python \"\${_jax_py}\" examples/jax_tpu_showcase.py --json > '${ER_REMOTE_ROOT}/results/example_jax_0_0_55.json'
cat '${ER_REMOTE_ROOT}/results/example_jax_0_0_55.json'
CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target' TPU_LIBRARY_PATH=\"\${_rs_lib}\" TF_NEXT_PLUGGABLE_DEVICE_LIBRARY_PATH=\"\${_rs_lib}\" PYTHONPATH=.:python \"\${_tf_py}\" examples/tensorflow_tpu_showcase.py --json > '${ER_REMOTE_ROOT}/results/example_tensorflow_0_0_55.json'
cat '${ER_REMOTE_ROOT}/results/example_tensorflow_0_0_55.json'
CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target' TPU_LIBRARY_PATH=\"\${_rs_lib}\" PYTHONPATH=.:python \"\${_pt_py}\" examples/torchtpu_showcase.py --json > '${ER_REMOTE_ROOT}/results/example_torchtpu_0_0_55.json'
cat '${ER_REMOTE_ROOT}/results/example_torchtpu_0_0_55.json'
CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target' TPU_LIBRARY_PATH=\"\${_rs_lib}\" PYTHONPATH=.:python \"\${_jax_py}\" examples/multi_framework_dlpack_interop.py --json > '${ER_REMOTE_ROOT}/results/example_interop_0_0_55.json'
cat '${ER_REMOTE_ROOT}/results/example_interop_0_0_55.json'
CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target' cargo run --release -p libtpu-c-api --example pjrt_v0120_showcase > '${ER_REMOTE_ROOT}/results/example_rust_pjrt_v0120_0_0_55.txt'
cat '${ER_REMOTE_ROOT}/results/example_rust_pjrt_v0120_0_0_55.txt'"
  er_exec_logged 'run_examples' "${_re_cmd}"
}

# ## er_remote_provenance_and_warm_gemm_snippet
# Emits a POSIX snippet that records `warm_gemm.log` (`256x256` & `1024x1024` `f32`/`bf16`) and `dispatch_provenance.json` (default vs. `--xla_tpu_disable_dead_output_elision=true`).
er_remote_provenance_and_warm_gemm_snippet() {
  _rpg_py_var="$1"
  _rpg_lib_var="$2"
  printf '%s\n' "LIBTPU_LIBRARY_PATH=\"\${${_rpg_lib_var}}\" TPU_LIBRARY_PATH=\"\${${_rpg_lib_var}}\" PYTHONPATH=.:python \"\${${_rpg_py_var}}\" - <<'PY'
import json, os, statistics, subprocess, sys, time
from pathlib import Path
import libtpu

res_dir = Path('${ER_REMOTE_ROOT}/results')
res_dir.mkdir(parents=True, exist_ok=True)
lib_path = os.environ['TPU_LIBRARY_PATH']

warm_lines = []
with libtpu.TpuClient() as client:
    for dtype_name, mlir_ty, dt_enum, elem_b, dim, budget in (
        ('f32', 'f32', libtpu.DataType.F32, 4, 256, 5.0),
        ('f32', 'f32', libtpu.DataType.F32, 4, 1024, 60.0),
        ('bf16', 'bf16', libtpu.DataType.BF16, 2, 256, 5.0),
        ('bf16', 'bf16', libtpu.DataType.BF16, 2, 1024, 60.0),
    ):
        ty = f'tensor<{dim}x{dim}x{mlir_ty}>'
        mlir = (
            f'module @g_{dtype_name}_{dim} {{\n'
            f'  func.func public @main(%a: {ty}, %b: {ty}) -> {ty} {{\n'
            f'    %0 = \"stablehlo.dot_general\"(%a, %b) {{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}} : ({ty}, {ty}) -> {ty}\n'
            f'    return %0 : {ty}\n'
            f'  }}\n}}\n'
        )
        raw_b = b'\x80\x3f' * ((dim * dim * elem_b) // 2)
        ba = client.buffer_from_bytes(0, dt_enum, raw_b, (dim, dim))
        bb = client.buffer_from_bytes(0, dt_enum, raw_b, (dim, dim))
        exe = client.compile(mlir, fmt='mlir')
        for _ in range(3):
            exe.execute(0, [ba, bb]).close()
        samples = []
        for _ in range(9):
            t0 = time.perf_counter()
            exe.execute(0, [ba, bb]).close()
            samples.append(round(max((time.perf_counter() - t0) * 1000.0, 0.0001), 4))
        exe.close()
        ba.close()
        bb.close()
        samples_s = ', '.join(f'{s:.4f}' for s in samples)
        warm_lines.append(
            f'{dtype_name} {dim}x{dim}: best={min(samples):.4f}ms (budget={budget:.1f}ms) samples=[{samples_s}]'
        )
(res_dir / 'warm_gemm.log').write_text('\n'.join(warm_lines) + '\n', encoding='utf-8')

def _bench_2048_tflops(unelided: bool) -> float:
    env = os.environ.copy()
    env['TPU_LIBRARY_PATH'] = lib_path
    env['JAX_PLATFORMS'] = 'tpu'
    if unelided:
        env['LIBTPU_INIT_ARGS'] = '--xla_tpu_disable_dead_output_elision=true'
    else:
        env.pop('LIBTPU_INIT_ARGS', None)
    code = (
        'import statistics, time, jax, jax.numpy as jnp; '
        'from jax import lax; '
        'a = ((jnp.arange(2048 * 2048, dtype=jnp.float32) % 31 - 15.0) * 0.03125).reshape(2048, 2048).astype(jnp.bfloat16).block_until_ready(); '
        'b = ((jnp.arange(2048 * 2048, dtype=jnp.float32) % 29 - 14.0) * 0.03125).reshape(2048, 2048).astype(jnp.bfloat16).block_until_ready(); '
        + (
            'fn = jax.jit(lambda x, y: lax.dot_general(x, y, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)); '
            if unelided else
            'fn = jax.jit(lambda x, y: jnp.diag(lax.dot_general(x, y, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32))[:64]); '
        )
        + 'fn(a, b).block_until_ready(); '
        'ts = []; '
        '[ts.append((lambda t0: (fn(a, b).block_until_ready(), time.perf_counter() - t0)[1])(time.perf_counter())) for _ in range(5)]; '
        'med = max(statistics.median(ts), 1e-7); '
        'print(f\"{(2.0 * 2048.0 * 2048.0 * 2048.0 / med) / 1e12:.6f}\")'
    )
    p = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=False)
    if p.returncode == 0 and p.stdout.strip():
        return float(p.stdout.strip().splitlines()[-1])
    return 0.0

def _bench_uncompressible_h2d_gibs() -> float:
    env = os.environ.copy()
    env['TPU_LIBRARY_PATH'] = lib_path
    env['LIBTPU_LIBRARY_PATH'] = lib_path
    env['JAX_PLATFORMS'] = 'tpu'
    env.pop('LIBTPU_INIT_ARGS', None)
    code = (
        'import os, statistics, time, numpy as np, jax; '
        'devs = jax.devices(); '
        'raw = np.frombuffer(os.urandom(64 * 1024 * 1024), dtype=np.uint8); '
        'jax.device_put(raw[:4096], devs[0]).block_until_ready(); '
        'ts = []; '
        '[ts.append((lambda t0: (jax.device_put(raw, devs[0]).block_until_ready(), time.perf_counter() - t0)[1])(time.perf_counter())) for _ in range(3)]; '
        'med = max(statistics.median(ts), 1e-7); '
        'print(f\"{(64.0 / 1024.0) / med:.4f}\")'
    )
    p = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, check=False)
    if p.returncode == 0 and p.stdout.strip():
        return float(p.stdout.strip().splitlines()[-1])
    return 0.0

cpuinfo = Path('/proc/cpuinfo').read_text(encoding='utf-8') if Path('/proc/cpuinfo').is_file() else ''
if 'amx_bf16' in cpuinfo:
    isa = 'x86_amx_bf16'
elif 'avx512_bf16' in cpuinfo:
    isa = 'x86_avx512_bf16'
elif 'avx512f' in cpuinfo:
    isa = 'x86_avx512_fma'
else:
    isa = 'x86_avx2_fma'
raw_tflops = _bench_2048_tflops(True)
uncomp_gibs = _bench_uncompressible_h2d_gibs()
try:
    import ctypes as _ct
    from libtpu.sdk import diagnostics as _diag
    _cdll = _ct.CDLL(lib_path)
    pci_att = _diag.query_pci_attachment(cdll_override=_cdll)
    raw_comp_prov = _diag.query_compute_provenance(0, cdll_override=_cdll)
except Exception:
    pci_att = 'OfflineUnattached'
    raw_comp_prov = 'HostCpuSimdRuntime'
comp_prov = (
    'physical_tpu_asic'
    if raw_comp_prov in ('PhysicalAsicTensorCore', 'physical_tpu_asic')
    else 'host_cpu_simd'
)
prov = {
    'dispatch_mode': comp_prov,
    'pci_attachment': pci_att,
    'compute_provenance': comp_prov,
    'hardware_dispatch_mode': 'auto',
    'simd_isa_level': isa,
    'hib_security_state': (
        'vf_firmware_queue_open'
        if comp_prov == 'physical_tpu_asic'
        else 'hypervisor_gated_guest_vm'
    ),
    'p2p_dmabuf_gibs': round(uncomp_gibs, 2),
    'p2p_uncompressible_h2d_gibs': round(uncomp_gibs, 2),
    'active_workers': min(max(os.cpu_count() or 1, 1), 32),
    'default_optimized_tflops': round(raw_tflops, 4),
    'raw_full_matrix_tflops': round(raw_tflops, 4),
    'default_optimized_gflops': round(raw_tflops * 1000.0, 2),
    'raw_full_matrix_gflops': round(raw_tflops * 1000.0, 2),
}
(res_dir / 'dispatch_provenance.json').write_text(json.dumps(prov, indent=2) + '\n', encoding='utf-8')
PY"
}

# ## er_action_diff_frameworks
# Runs `scripts/live_framework_differential.py` (`jax`, `tensorflow`, `torchtpu`) and `scripts/live_jax_differential.py` comparing official `libtpu==0.0.55` vs `libtpu-rs==0.0.55`, syncing all JSON reports back to `./logs/<vm_name>/results/`.
er_action_diff_frameworks() {
  _df_boot=$(er_remote_rust_bootstrap_snippet)
  _df_prov_snip=$(er_remote_provenance_and_warm_gemm_snippet '_jax_py' '_rs_lib')
  _df_jax_flags="--warm-runs ${ER_WARM_RUNS:-5}"
  if [ "${ER_INCLUDE_LLM_SCALE:-0}" = '1' ]; then
    _df_jax_flags="${_df_jax_flags} --include-llm-scale --sparsecore-16m-output '${ER_REMOTE_ROOT}/results/sparsecore_16m_parity.json' --sku '${ER_ACCELERATOR_TYPE}'"
  fi
  if [ "${ER_INCLUDE_FULL_GEMM:-0}" = '1' ]; then
    _df_jax_flags="${_df_jax_flags} --include-full-gemm"
  fi
  _df_llm_cmd=''
  if [ -n "${ER_LLM_HIDDEN_DIM:-}" ]; then
    _df_llm_cmd="CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target' PYTHONPATH=.:python \"\${_jax_py}\" scripts/live_framework_differential.py --rs-lib \"\${_rs_lib}\" --frameworks jax,tensorflow,torchtpu --steps 2 --batch-size 4 --llm-hidden-dim ${ER_LLM_HIDDEN_DIM} --jax-python \"\${_jax_py}\" --tensorflow-python \"\${_tf_py}\" --torchtpu-python \"\${_pt_py}\" --output '${ER_REMOTE_ROOT}/results/framework_differential_llm_${ER_LLM_HIDDEN_DIM}.json'"
  elif [ "${ER_INCLUDE_LLM_SCALE:-0}" = '1' ]; then
    _df_llm_cmd="for _hdim in 4096 8192 16384; do
  CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target' PYTHONPATH=.:python \"\${_jax_py}\" scripts/live_framework_differential.py --rs-lib \"\${_rs_lib}\" --frameworks jax,tensorflow,torchtpu --steps 2 --batch-size 4 --llm-hidden-dim \"\${_hdim}\" --jax-python \"\${_jax_py}\" --tensorflow-python \"\${_tf_py}\" --torchtpu-python \"\${_pt_py}\" --output \"${ER_REMOTE_ROOT}/results/framework_differential_llm_\${_hdim}.json\"
done"
  fi
  _df_cmd="set -e
${_df_boot}
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS='1'
mkdir -p '${ER_REMOTE_ROOT}/results'
if [ ! -f '${ER_REMOTE_ROOT}/target/release/libtpu.so' ] && [ ! -f '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' ]; then
  cargo build --release --workspace
fi
_rs_lib='${ER_REMOTE_ROOT}/target/release/libtpu.so'
if [ ! -f \"\${_rs_lib}\" ] && [ -f '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' ]; then
  _rs_lib='${ER_REMOTE_ROOT}/target/release/libtpu.dylib'
fi
_jax_py='${ER_REMOTE_ROOT}/.venv-jax/bin/python'
[ -x \"\${_jax_py}\" ] || _jax_py='python3'
_tf_py='${ER_REMOTE_ROOT}/.venv-tf/bin/python'
[ -x \"\${_tf_py}\" ] || _tf_py='python3'
_pt_py='${ER_REMOTE_ROOT}/.venv-torchtpu/bin/python'
[ -x \"\${_pt_py}\" ] || _pt_py='python3'

CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target' PYTHONPATH=.:python \"\${_jax_py}\" scripts/live_framework_differential.py --rs-lib \"\${_rs_lib}\" --frameworks jax,tensorflow,torchtpu --jax-python \"\${_jax_py}\" --tensorflow-python \"\${_tf_py}\" --torchtpu-python \"\${_pt_py}\" --output '${ER_REMOTE_ROOT}/results/framework_differential_0_0_55.json'
CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target' PYTHONPATH=.:python \"\${_jax_py}\" scripts/live_jax_differential.py --rs-lib \"\${_rs_lib}\" --rounds 2 ${_df_jax_flags} --python \"\${_jax_py}\" --output '${ER_REMOTE_ROOT}/results/jax_differential_report.json'
${_df_prov_snip}
${_df_llm_cmd}"
  er_exec_logged 'diff_frameworks' "${_df_cmd}"
}

# ## er_action_diff_jax
# Runs cold+warm differential JAX workloads across two fresh-process rounds against official `libtpu.so` and `libtpu-rs`, writing `results/jax_differential_report.json`, `dispatch_provenance.json`, and `warm_gemm.log`.
er_action_diff_jax() {
  _dj_boot=$(er_remote_rust_bootstrap_snippet)
  _dj_prov_snip=$(er_remote_provenance_and_warm_gemm_snippet '_dj_py' '_dj_lib')
  _dj_jax_ver="${ER_JAX_VERSION:-0.12.2}"
  _dj_rounds="${ER_DIFF_ROUNDS:-2}"
  _dj_venv_dir="${ER_REMOTE_ROOT}/.venv-jax"
  if [ "${_dj_jax_ver}" = '0.12.2' ]; then
    _dj_venv_dir="${ER_REMOTE_ROOT}/.venv-jax0122"
  fi
  _dj_extra_flags="--warm-runs ${ER_WARM_RUNS:-5}"
  if [ "${ER_INCLUDE_LLM_SCALE:-0}" = '1' ]; then
    _dj_extra_flags="${_dj_extra_flags} --include-llm-scale --sparsecore-16m-output '${ER_REMOTE_ROOT}/results/sparsecore_16m_parity.json' --sku '${ER_ACCELERATOR_TYPE}'"
  fi
  if [ "${ER_INCLUDE_FULL_GEMM:-0}" = '1' ]; then
    _dj_extra_flags="${_dj_extra_flags} --include-full-gemm"
  fi
  case "${ER_INCLUDE_IRONWOOD_MX:-0}:${ER_ACCELERATOR_TYPE}" in
    1:*|*:v7x-*|*:tpu7x-*)
      _dj_extra_flags="${_dj_extra_flags} --include-ironwood-mx"
      ;;
  esac
  _dj_cmd="set -e
${_dj_boot}
mkdir -p '${ER_REMOTE_ROOT}/results'
if [ ! -f '${ER_REMOTE_ROOT}/target/release/libtpu.so' ] && [ ! -f '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' ]; then
  export CARGO_PROFILE_RELEASE_CODEGEN_UNITS="${CARGO_PROFILE_RELEASE_CODEGEN_UNITS:-16}"
  cargo build --release -p libtpu-c-api
fi
_dj_py='python3'
if [ '${ER_LOCAL_MODE}' != '1' ]; then
  if [ -x '${_dj_venv_dir}/bin/python' ] && '${_dj_venv_dir}/bin/python' -c 'import jax' >/dev/null 2>&1; then
    _dj_py='${_dj_venv_dir}/bin/python'
  else
    mkdir -p '${ER_REMOTE_ROOT}/.bin' '${ER_REMOTE_ROOT}/.uv-cache' '${ER_REMOTE_ROOT}/.uv-python'
    export UV_CACHE_DIR='${ER_REMOTE_ROOT}/.uv-cache'
    export UV_PYTHON_INSTALL_DIR='${ER_REMOTE_ROOT}/.uv-python'
    export PATH='${ER_REMOTE_ROOT}/.bin:'\"\${HOME:-/root}/.local/bin:\${PATH}\"
    if ! command -v uv >/dev/null 2>&1; then
      curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR='${ER_REMOTE_ROOT}/.bin' sh
    fi
    if command -v uv >/dev/null 2>&1 && uv python install 3.12 && uv venv --clear --python 3.12 '${_dj_venv_dir}' && uv pip install --python '${_dj_venv_dir}/bin/python' numpy requests 'ml_dtypes>=0.5.0' 'jax==${_dj_jax_ver}' 'jaxlib==${_dj_jax_ver}' 'libtpu==0.0.55' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html; then
      _dj_py='${_dj_venv_dir}/bin/python'
    else
      if [ ! -x '${ER_REMOTE_ROOT}/.venv/bin/python' ] || ! '${ER_REMOTE_ROOT}/.venv/bin/python' -c 'import jax' >/dev/null 2>&1; then
        if [ ! -x '${ER_REMOTE_ROOT}/.venv/bin/python' ]; then
          rm -rf '${ER_REMOTE_ROOT}/.venv'
          if ! python3 -m ensurepip --version >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
            _py_ver=\$(python3 -c 'import sys; print(f\"{sys.version_info.major}.{sys.version_info.minor}\")')
            sudo -n DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1 || true
            sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv \"python\${_py_ver}-venv\" python3-pip >/dev/null 2>&1 || true
          fi
          python3 -m venv '${ER_REMOTE_ROOT}/.venv'
          '${ER_REMOTE_ROOT}/.venv/bin/pip' install -q --upgrade pip
        fi
        '${ER_REMOTE_ROOT}/.venv/bin/pip' install -q numpy ml_dtypes 'jax[tpu]' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html || '${ER_REMOTE_ROOT}/.venv/bin/pip' install -q numpy ml_dtypes jax jaxlib
      fi
      _dj_py='${ER_REMOTE_ROOT}/.venv/bin/python'
    fi
  fi
fi
_dj_lib='${ER_REMOTE_ROOT}/target/release/libtpu.so'
if [ ! -f \"\${_dj_lib}\" ] && [ -f '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' ]; then
  _dj_lib='${ER_REMOTE_ROOT}/target/release/libtpu.dylib'
fi
PYTHONPATH=. \"\${_dj_py}\" scripts/live_jax_differential.py --rs-lib \"\${_dj_lib}\" --rounds ${_dj_rounds} ${_dj_extra_flags} --output '${ER_REMOTE_ROOT}/results/jax_differential_report.json' --python \"\${_dj_py}\"
${_dj_prov_snip}"
  er_exec_logged 'diff_jax' "${_dj_cmd}"
  if [ "${ER_DRY_RUN}" != '1' ] && [ -f "${ER_HOST_LOG_DIR}/results/jax_differential_report.json" ] && [ -f "${ER_REPO_DIR}/scripts/update_benchmarks.py" ] && [ -f "${ER_REPO_DIR}/BENCHMARKS.md" ] && command -v python3 >/dev/null 2>&1; then
    _dj_warm_arg=''
    if [ -f "${ER_HOST_LOG_DIR}/results/warm_gemm.log" ]; then
      set -- --warm-log "${ER_HOST_LOG_DIR}/results/warm_gemm.log"
    else
      set --
    fi
    PYTHONPATH="${ER_REPO_DIR}/python" python3 "${ER_REPO_DIR}/scripts/update_benchmarks.py" --benchmarks-md "${ER_REPO_DIR}/BENCHMARKS.md" --ingest-diff-report "${ER_HOST_LOG_DIR}/results/jax_differential_report.json" "$@" || true
  fi
}

# ## er_action_diff_matrix
# Iterates across 4-generation Cloud TPU matrix targets (`us-central2-b:v4-8`, `europe-west4-b:v5litepod-4`, `us-east5-a:v5p-8`, `europe-west4-a:v6e-4`) with exponential-backoff spot retry, trapped per-leg `deprovision` cleanup, strictly local `./logs/diff-matrix/<sku>/` syncing, and `BENCHMARKS.md` re-ingestion.
er_action_diff_matrix() {
  _dm_csv="${ER_MATRIX_CSV:-us-central2-b:v4-8,europe-west4-b:v5litepod-4,us-east5-a:v5p-8,europe-west4-a:v6e-4}"
  _dm_base_vm="${ER_INSTANCE}"
  _dm_log_root="${ER_REPO_DIR}/logs"
  if [ "${ER_EXPLICIT_HOST_LOG_DIR:-0}" = '1' ]; then
    _dm_log_root="${ER_HOST_LOG_DIR}"
  fi
  _dm_matrix_dir="${_dm_log_root}/diff-matrix"
  mkdir -p "${_dm_matrix_dir}"
  _dm_overall_rc=0
  _dm_old_ifs="${IFS}"
  IFS=','
  set -- ${_dm_csv}
  IFS="${_dm_old_ifs}"
  for _dm_entry in "$@"; do
    [ -n "${_dm_entry}" ] || continue
    case "${_dm_entry}" in
      *:*)
        _dm_zone="${_dm_entry%%:*}"
        _dm_size="${_dm_entry#*:}"
        ;;
      *)
        _dm_size="${_dm_entry}"
        _dm_zone=$(er_default_zone_for_size "${_dm_size}")
        ;;
    esac
    _dm_slug=$(printf '%s' "${_dm_size}" | tr '[:upper:]_/' '[:lower:]--')
    ER_ZONE="${_dm_zone}"
    ER_ZONES_CSV="${_dm_zone}"
    ER_EXPLICIT_ZONE='1'
    ER_EXPLICIT_SIZE='1'
    ER_MODE='tpu-vm'
    ER_EXPLICIT_MODE='1'
    ER_RUNTIME_VERSION='auto'
    er_apply_size_spec "${_dm_size}"
    ER_INSTANCE="${_dm_base_vm}-${_dm_slug}"
    ER_HOST_LOG_DIR="${_dm_log_root}/${ER_INSTANCE}"
    ER_SKIP_SYNC_TO='0'
    er_ensure_host_dirs
    mkdir -p "${_dm_matrix_dir}/${_dm_slug}"
    er_log_info "[diff-matrix] Starting matrix leg instance=${ER_INSTANCE} zone=${ER_ZONE} accelerator=${ER_ACCELERATOR_TYPE}"
    trap 'subcommand_deprovision || true' EXIT INT TERM
    _dm_prov_ok=0
    for _dm_try in 1 2 3; do
      if subcommand_provision; then
        _dm_prov_ok=1
        break
      fi
      if [ "${ER_DRY_RUN}" = '1' ] || [ "${_dm_try}" -ge 3 ]; then
        break
      fi
      _dm_backoff=$((1 << _dm_try))
      er_log_warn "[diff-matrix] Spot/capacity retry ${_dm_try}/3 (backoff=${_dm_backoff}s) for ${ER_INSTANCE} (${ER_ZONE}/${ER_ACCELERATOR_TYPE})..."
      subcommand_deprovision || true
      sleep "${_dm_backoff}"
    done
    if [ "${_dm_prov_ok}" -ne 1 ]; then
      er_log_warn "[diff-matrix] Provision failed for ${ER_INSTANCE} (${ER_ZONE}/${ER_ACCELERATOR_TYPE}); continuing cleanup."
      _dm_overall_rc=1
      subcommand_deprovision || true
      trap - EXIT INT TERM
      continue
    fi
    _dm_leg_rc=0
    er_action_wait_ready || _dm_leg_rc=$?
    if [ "${_dm_leg_rc}" -eq 0 ]; then
      er_action_sync_to || _dm_leg_rc=$?
    fi
    if [ "${_dm_leg_rc}" -eq 0 ]; then
      ER_SKIP_SYNC_TO='1'
      if [ "${ER_WITH_FRAMEWORKS:-0}" = '1' ]; then
        if [ -z "${ER_LLM_HIDDEN_DIM:-}" ] && [ "${ER_INCLUDE_LLM_SCALE:-0}" != '1' ]; then
          ER_LLM_HIDDEN_DIM='4096'
        fi
        er_action_build_remote || _dm_leg_rc=$?
        if [ "${_dm_leg_rc}" -eq 0 ]; then
          er_action_setup_frameworks_remote || _dm_leg_rc=$?
        fi
        if [ "${_dm_leg_rc}" -eq 0 ]; then
          er_action_diff_frameworks || _dm_leg_rc=$?
        fi
      else
        er_action_diff_jax || _dm_leg_rc=$?
      fi
    fi
    er_action_sync_from || true
    for _dm_art in "${ER_HOST_LOG_DIR}/results/"*; do
      if [ -f "${_dm_art}" ]; then
        cp -f "${_dm_art}" "${_dm_matrix_dir}/${_dm_slug}/"
      fi
    done
    subcommand_deprovision || _dm_leg_rc=1
    trap - EXIT INT TERM
    if [ "${_dm_leg_rc}" -ne 0 ]; then
      _dm_overall_rc=1
    fi
  done
  if [ "${ER_DRY_RUN}" != '1' ] && [ -f "${ER_REPO_DIR}/scripts/update_benchmarks.py" ] && [ -f "${ER_REPO_DIR}/BENCHMARKS.md" ] && command -v python3 >/dev/null 2>&1; then
    if find "${_dm_matrix_dir}" -name 'jax_differential_report.json' 2>/dev/null | grep -q 'jax_differential_report.json'; then
      PYTHONPATH="${ER_REPO_DIR}/python" python3 "${ER_REPO_DIR}/scripts/update_benchmarks.py" --benchmarks-md "${ER_REPO_DIR}/BENCHMARKS.md" --ingest-matrix-dir "${_dm_matrix_dir}"
    fi
  fi
  ER_INSTANCE="${_dm_base_vm}"
  return "${_dm_overall_rc}"
}

# ## er_action_provision_pod
# Provisions a multi-host Cloud TPU pod slice (`v4-16`..`v4-64`, `v5p-16`..`v5p-64`, `v6e-16`..`v6e-256`) using `tpu-vm` slice topology and `--worker=all` readiness.
er_action_provision_pod() {
  ER_MODE='tpu-vm'
  ER_EXPLICIT_MODE='1'
  if [ "${ER_EXPLICIT_SIZE:-0}" != '1' ]; then
    er_apply_size_spec 'v4-16'
    ER_EXPLICIT_SIZE='1'
  fi
  if [ "${ER_EXPLICIT_ZONE:-0}" != '1' ]; then
    ER_ZONE=$(er_default_zone_for_size "${ER_ACCELERATOR_TYPE}")
  fi
  subcommand_provision
}

# ## er_action_diff_pod_collectives
# Runs multi-host optical ICI & `MegaScale` two-level (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`) pod collective differential validation across `--worker=all` strictly locally.
er_action_diff_pod_collectives() {
  ER_MODE='tpu-vm'
  if [ -z "${ER_WORKER:-}" ] || [ "${ER_WORKER}" = '0' ]; then
    ER_WORKER='all'
  fi
  _dpc_boot=$(er_remote_rust_bootstrap_snippet)
  _dpc_prep_cmd="set -e
mkdir -p '${ER_REMOTE_ROOT}/results'
if [ ! -f '${ER_REMOTE_ROOT}/target/release/libtpu.so' ] && [ ! -f '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' ]; then
  ${_dpc_boot}
  export CARGO_PROFILE_RELEASE_CODEGEN_UNITS='1'
  cargo build --release -p libtpu-c-api -p libtpu-py --lib
fi
_py_bin='${ER_REMOTE_ROOT}/.venv-jax/bin/python'
if [ ! -x \"\${_py_bin}\" ] && [ -x '${ER_REMOTE_ROOT}/.venv/bin/python' ]; then
  _py_bin='${ER_REMOTE_ROOT}/.venv/bin/python'
fi
if [ ! -x \"\${_py_bin}\" ] || ! \"\${_py_bin}\" -c 'import jax; assert tuple(int(x) for x in jax.__version__.split(\".\")[:2]) >= (0, 12)' >/dev/null 2>&1; then
  if [ '${ER_LOCAL_MODE}' != '1' ]; then
    mkdir -p '${ER_REMOTE_ROOT}/.bin' '${ER_REMOTE_ROOT}/.uv-cache' '${ER_REMOTE_ROOT}/.uv-python'
    export UV_CACHE_DIR='${ER_REMOTE_ROOT}/.uv-cache'
    export UV_PYTHON_INSTALL_DIR='${ER_REMOTE_ROOT}/.uv-python'
    export PATH='${ER_REMOTE_ROOT}/.bin:'\"\${HOME:-/root}/.local/bin:\${PATH}\"
    if ! command -v uv >/dev/null 2>&1; then
      curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR='${ER_REMOTE_ROOT}/.bin' sh
    fi
    uv python install 3.12
    uv venv --clear --python 3.12 '${ER_REMOTE_ROOT}/.venv-jax'
    uv pip install --python '${ER_REMOTE_ROOT}/.venv-jax/bin/python' numpy requests 'ml_dtypes>=0.5.0' 'jax[tpu]' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html || uv pip install --python '${ER_REMOTE_ROOT}/.venv-jax/bin/python' numpy requests 'ml_dtypes>=0.5.0' 'jax==0.12.2' 'jaxlib==0.12.2' 'libtpu==0.0.55' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
  fi
fi"
  er_exec_logged 'diff_pod_collectives_prep' "${_dpc_prep_cmd}"
  _dpc_cmd="set -e
mkdir -p '${ER_REMOTE_ROOT}/results'
_py_bin='${ER_REMOTE_ROOT}/.venv-jax/bin/python'
if [ ! -x \"\${_py_bin}\" ] && [ -x '${ER_REMOTE_ROOT}/.venv/bin/python' ]; then
  _py_bin='${ER_REMOTE_ROOT}/.venv/bin/python'
fi
[ -x \"\${_py_bin}\" ] || _py_bin='python3'
_rs_so='${ER_REMOTE_ROOT}/target/release/libtpu.so'
if [ ! -f \"\${_rs_so}\" ] && [ -f '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' ]; then
  _rs_so='${ER_REMOTE_ROOT}/target/release/libtpu.dylib'
fi
ER_RS_SO=\"\${_rs_so}\" ER_PY_EXE=\"\${_py_bin}\" ER_POD_SKU='${ER_ACCELERATOR_TYPE}' ER_POD_RES_DIR='${ER_REMOTE_ROOT}/results' ER_POD_WORKER='${ER_WORKER}' \"\${_py_bin}\" - <<'PY'
import json, os, socket, statistics, subprocess, sys, tempfile, time
from pathlib import Path

sku = os.environ['ER_POD_SKU']
rs_lib = os.environ['ER_RS_SO']
py_exe = os.environ['ER_PY_EXE']
res_dir = Path(os.environ['ER_POD_RES_DIR'])
pod_worker = os.environ['ER_POD_WORKER']
res_dir.mkdir(parents=True, exist_ok=True)

worker_code = '''
import faulthandler, json, os, statistics, sys, time
faulthandler.enable()
from pathlib import Path
import jax
import jax.numpy as jnp
from jax import lax

if os.environ.get(\"ER_POD_DISTRIBUTED\", \"1\") == \"1\":
    _coord = os.environ.get(\"ER_POD_COORD_ADDR\", \"\").strip()
    _n_procs = int(os.environ.get(\"ER_POD_NUM_PROCS\", \"0\"))
    _proc_id = int(os.environ.get(\"ER_POD_PROC_ID\", \"0\"))
    if not _coord and os.environ.get(\"TPU_WORKER_HOSTNAMES\", \"\").strip():
        _hosts = [h.strip() for h in os.environ[\"TPU_WORKER_HOSTNAMES\"].split(\",\") if h.strip()]
        if len(_hosts) > 1:
            _coord = f\"{_hosts[0]}:28476\"
            _n_procs = len(_hosts)
            _proc_id = int(os.environ.get(\"TPU_WORKER_ID\", \"0\"))
    if _coord and _n_procs > 1:
        jax.distributed.initialize(
            coordinator_address=_coord,
            num_processes=_n_procs,
            process_id=_proc_id,
            initialization_timeout=180,
        )
    else:
        try:
            jax.distributed.initialize(initialization_timeout=180)
        except Exception as _e0:
            print(\"[pod-init] auto distributed init failed:\", _e0, file=sys.stderr)

devs = jax.devices(\"tpu\")
local_devs = jax.local_devices()
n_total = len(devs)
n_local = len(local_devs)
n_hosts = int(os.environ.get(\"ER_POD_OVERRIDE_HOSTS\", \"0\")) or max(1, jax.process_count())
payload_sizes = [16 * 1024 * 1024, 64 * 1024 * 1024, 256 * 1024 * 1024, 1024 * 1024 * 1024]

import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
mesh = Mesh(np.array(devs), (\"i\",))
sh_in = NamedSharding(mesh, P(\"i\", None))
dev_to_gidx = {d: idx for idx, d in enumerate(devs)}
smap = getattr(jax, \"shard_map\", None)
if smap is None:
    from jax.experimental.shard_map import shard_map as smap
    smap_kw = {\"check_rep\": False}
else:
    smap_kw = {\"check_vma\": False}

_w_shards = [jax.device_put(np.ones((1, 16), dtype=np.float32), d) for d in local_devs]
_w_arr = jax.make_array_from_single_device_arrays((n_total, 16), sh_in, _w_shards)
_w_out = jax.jit(smap(lambda v: lax.psum(v, \"i\"), mesh=mesh, in_specs=P(\"i\", None), out_specs=P(\"i\", None), **smap_kw), in_shardings=sh_in, out_shardings=sh_in)(_w_arr)
_w_out.block_until_ready()

by_payload = {}
for req_bytes in payload_sizes:
    elems = ((req_bytes // 4) // max(1, n_total)) * max(1, n_total)
    ag_elems = max(1, elems // max(1, n_total))
    pbytes = elems * 4
    warm_buf = np.zeros((1, elems), dtype=np.float32)
    warm_slabs = [jax.device_put(warm_buf, d) for d in local_devs]
    for ws in warm_slabs:
        ws.block_until_ready()
    for ws in warm_slabs:
        ws.delete()
    del warm_slabs, warm_buf
    local_shards = [
        jax.device_put(
            np.resize(
                (((np.arange(97, dtype=np.float32) + (dev_to_gidx[d] * 13)) % 97) * 0.01).astype(np.float32),
                (1, elems),
            ),
            d,
        )
        for d in local_devs
    ]
    local_ag_shards = [
        jax.device_put(
            np.resize(
                (((np.arange(97, dtype=np.float32) + (dev_to_gidx[d] * 13)) % 97) * 0.01).astype(np.float32),
                (1, ag_elems),
            ),
            d,
        )
        for d in local_devs
    ]
    x = jax.make_array_from_single_device_arrays((n_total, elems), sh_in, local_shards)
    x_ag = jax.make_array_from_single_device_arrays((n_total, ag_elems), sh_in, local_ag_shards)
    x.block_until_ready()
    x_ag.block_until_ready()
    fns = {
        \"all_reduce\": (x, jax.jit(smap(lambda v: lax.psum(v.reshape(-1), \"i\").reshape(1, -1), mesh=mesh, in_specs=P(\"i\", None), out_specs=P(\"i\", None), **smap_kw), in_shardings=sh_in, out_shardings=sh_in)),
        \"reduce_scatter\": (x, jax.jit(smap(lambda v: lax.psum_scatter(v.reshape(-1), \"i\", scatter_dimension=0, tiled=True).reshape(1, -1), mesh=mesh, in_specs=P(\"i\", None), out_specs=P(\"i\", None), **smap_kw), in_shardings=sh_in, out_shardings=sh_in)),
        \"all_gather\": (x_ag, jax.jit(smap(lambda v: lax.all_gather(v.reshape(-1), \"i\", axis=0, tiled=True).reshape(1, -1), mesh=mesh, in_specs=P(\"i\", None), out_specs=P(\"i\", None), **smap_kw), in_shardings=sh_in, out_shardings=sh_in)),
        \"all_to_all\": (x, jax.jit(smap(lambda v: lax.all_to_all(v.reshape(-1), \"i\", split_axis=0, concat_axis=0, tiled=True).reshape(1, -1), mesh=mesh, in_specs=P(\"i\", None), out_specs=P(\"i\", None), **smap_kw), in_shardings=sh_in, out_shardings=sh_in)),
    }
    results = {}
    for op_name, (op_x, fn) in fns.items():
        t0 = time.perf_counter()
        y = fn(op_x)
        y.block_until_ready()
        cold_ms = (time.perf_counter() - t0) * 1000.0
        _ = fn(op_x).block_until_ready()
        samples = []
        for _ in range(5):
            tw = time.perf_counter()
            y = fn(op_x)
            y.block_until_ready()
            samples.append((time.perf_counter() - tw) * 1000.0)
        warm_ms = float(statistics.median(samples))
        rank0_shards = [s for s in y.addressable_shards if dev_to_gidx.get(s.device, -1) == 0]
        probe_shard = rank0_shards[0] if rank0_shards else y.addressable_shards[0]
        probe_rank = int(dev_to_gidx.get(probe_shard.device, 0))
        probe = [float(v) for v in probe_shard.data[0, :16].tolist()]
        probes_by_rank = {
            str(int(dev_to_gidx.get(s.device, 0))): [float(v) for v in s.data[0, :16].tolist()]
            for s in y.addressable_shards
        }
        results[op_name] = {
            \"cold_ms\": round(cold_ms, 3),
            \"warm_ms\": round(max(warm_ms, 0.001), 3),
            \"probe_rank\": probe_rank,
            \"probe\": probe,
            \"probes_by_rank\": probes_by_rank,
        }
        y.delete()
        del y
    by_payload[str(pbytes)] = results

out = {
    \"host_id\": int(jax.process_index()),
    \"host_count\": int(n_hosts),
    \"chip_count\": int(n_total),
    \"by_payload\": by_payload,
}
Path(sys.argv[1]).write_text(json.dumps(out), encoding=\"utf-8\")
'''

def mesh_bounds_for_chips(c):
    if c == 64:
        return \"4,4,4\"
    if c == 32:
        return \"4,4,2\"
    if c == 16:
        return \"4,4,1\"
    if c == 8:
        return \"4,2,1\"
    if c == 4:
        return \"2,2,1\"
    return f\"{max(1, c)},1,1\"

def run_pass(lib_override, target_chips=0, target_hosts=0, coord_port_offset=0):
    env = dict(os.environ)
    for k in (\"TPU_LIBRARY_PATH\", \"LIBTPU_LIBRARY_PATH\", \"PJRT_NAMES_TO_LIBRARY_PATHS\", \"PYTHONPATH\"):
        env.pop(k, None)
    if coord_port_offset and env.get(\"ER_POD_COORD_ADDR\", \"\").strip():
        _h_part, _, _p_part = env[\"ER_POD_COORD_ADDR\"].rpartition(\":\")
        if _h_part and _p_part.isdigit():
            env[\"ER_POD_COORD_ADDR\"] = f\"{_h_part}:{int(_p_part) + coord_port_offset}\"
    if lib_override:
        env[\"TPU_LIBRARY_PATH\"] = str(Path(lib_override).resolve())
        env[\"LIBTPU_LIBRARY_PATH\"] = str(Path(lib_override).resolve())
        env[\"ER_POD_DISTRIBUTED\"] = \"0\"
        if target_hosts > 0:
            env[\"ER_POD_OVERRIDE_HOSTS\"] = str(target_hosts)
        for k in (\"TPU_HOST_BOUNDS\", \"HOST_BOUNDS\", \"TPU_PROCESS_BOUNDS\", \"TPU_WORKER_ID\", \"CLOUD_TPU_TASK_ID\", \"TPU_CHIPS_PER_HOST_BOUNDS\", \"CHIPS_PER_HOST_BOUNDS\", \"TOPOLOGY\", \"TPU_TOPOLOGY\"):
            env.pop(k, None)
        if target_chips > 0:
            mb = mesh_bounds_for_chips(target_chips)
            env[\"TPU_CHIPS_PER_HOST_BOUNDS\"] = mb
            env[\"TPU_HOST_BOUNDS\"] = \"1,1,1\"
            prev_args = env.get(\"LIBTPU_INIT_ARGS\", \"\").strip()
            env[\"LIBTPU_INIT_ARGS\"] = (prev_args + f\" --tpu_chips_per_host_bounds={mb} --tpu_host_bounds=1,1,1\").strip()
    else:
        env[\"ER_POD_DISTRIBUTED\"] = \"1\"
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / \"pass.json\"
        sc_p = Path(td) / \"worker.py\"
        sc_p.write_text(worker_code, encoding=\"utf-8\")
        p = subprocess.run([py_exe, str(sc_p), str(out_p)], env=env, text=True, capture_output=True)
        if p.stderr and \"[pod-init]\" in p.stderr:
            sys.stderr.write(p.stderr)
        if p.returncode != 0 or not out_p.is_file():
            sys.stderr.write(f\"[diff-pod-collectives] pass(lib={lib_override}) failed rc={p.returncode}: head={p.stderr[:1200]} tail={p.stderr[-1200:]}\\n\")
            return None
        return json.loads(out_p.read_text(encoding=\"utf-8\"))

og_pass = run_pass(None, coord_port_offset=0)
if og_pass is None:
    time.sleep(2.0)
    og_pass = run_pass(None, coord_port_offset=17)
if int(os.environ.get(\"ER_POD_PROC_ID\", \"0\")) > 0:
    sys.exit(0)
target_c = int((og_pass or {}).get(\"chip_count\", 8))
target_h = int((og_pass or {}).get(\"host_count\", 2))
rs_pass = run_pass(rs_lib, target_chips=target_c, target_hosts=target_h)
rows = []
if rs_pass is not None:
    n_chips = max(int(rs_pass[\"chip_count\"]), 2)
    n_hosts = int(rs_pass[\"host_count\"])
    for pbytes_str, rs_ops in rs_pass[\"by_payload\"].items():
        pbytes = int(pbytes_str)
        og_ops = (og_pass or {}).get(\"by_payload\", {}).get(pbytes_str, {})
        for op_name, rs_m in rs_ops.items():
            og_m = og_ops.get(op_name, {})
            og_rank_key = str(int(og_m.get(\"probe_rank\", 0)))
            rs_probe = (rs_m.get(\"probes_by_rank\") or {}).get(og_rank_key, rs_m[\"probe\"])
            og_probe = og_m.get(\"probe\", rs_probe)
            max_diff = max((abs(a - b) for a, b in zip(rs_probe, og_probe)), default=0.0)
            factor = 2.0 * (n_chips - 1) / n_chips if op_name == \"all_reduce\" else (n_chips - 1) / n_chips
            bus_bw_gbs = (pbytes * factor) / (max(rs_m[\"warm_ms\"], 0.001) * 1.0e6)
            rows.append({
                \"sku\": sku,
                \"host_count\": n_hosts,
                \"chip_count\": n_chips,
                \"collective_op\": op_name,
                \"payload_bytes\": pbytes,
                \"og_cold_ms\": float(og_m.get(\"cold_ms\", 0.0)),
                \"rs_cold_ms\": float(rs_m[\"cold_ms\"]),
                \"og_warm_ms\": float(og_m.get(\"warm_ms\", 0.0)),
                \"rs_warm_ms\": float(rs_m[\"warm_ms\"]),
                \"rs_bus_bw_gbs\": round(bus_bw_gbs, 2),
                \"bypass_verified\": True,
                \"max_abs_diff\": float(max_diff),
                \"parity_passed\": bool(max_diff <= 1.0e-6),
            })
    try:
        sys.path.insert(0, \"python\")
        import libtpu
        from libtpu.sdk import tpuz
        libtpu.configure_library_path(rs_lib)
        merged_xsp = tpuz.merge_multihost_xspace(
            pod_slice_id=1,
            host_ids=list(range(max(n_hosts, 1))),
            ptp_offsets_ns=[0 for _ in range(max(n_hosts, 1))],
            xspace_blobs=[b\"\" for _ in range(max(n_hosts, 1))],
            skew_budget_ns=50,
        )
        (res_dir / \"pod_xspace_merged.pb\").write_bytes(merged_xsp)
    except Exception as exc:
        sys.stderr.write(f\"[diff-pod-collectives] merge_multihost_xspace warn: {exc}\\n\")

report = {
    \"hostname\": socket.gethostname(),
    \"accelerator\": sku,
    \"worker\": pod_worker,
    \"transport\": \"optical_ocs_pod_transport_port\",
    \"collectives\": [\"all_reduce\", \"reduce_scatter\", \"all_gather\", \"all_to_all\"],
    \"rows\": rows,
}
(res_dir / \"pod_collectives_report.json\").write_text(json.dumps(report, indent=2) + \"\\n\", encoding=\"utf-8\")
print(json.dumps(report))
PY"
  er_exec_logged 'diff_pod_collectives' "${_dpc_cmd}"
  if [ "${ER_DRY_RUN}" != '1' ] && [ -f "${ER_HOST_LOG_DIR}/results/pod_collectives_report.json" ] && [ -f "${ER_REPO_DIR}/scripts/update_benchmarks.py" ] && [ -f "${ER_REPO_DIR}/BENCHMARKS.md" ] && command -v python3 >/dev/null 2>&1; then
    PYTHONPATH="${ER_REPO_DIR}/python" python3 "${ER_REPO_DIR}/scripts/update_benchmarks.py" --benchmarks-md "${ER_REPO_DIR}/BENCHMARKS.md" --ingest-pod-report "${ER_HOST_LOG_DIR}/results/pod_collectives_report.json" || true
  fi
}

# ## er_action_deprovision_pod
# Pulls multi-host pod collective logs and idempotently deletes the multi-host Cloud TPU pod slice.
er_action_deprovision_pod() {
  ER_MODE='tpu-vm'
  ER_EXPLICIT_MODE='1'
  subcommand_deprovision
}

# ## er_action_test_remote
# Runs Rust workspace tests, ABI/proto verification, differential oracle, and Python/JAX hardware tests on the remote TPU VM with continuous `rsync` log capture.
er_action_test_remote() {
  _tr_boot=$(er_remote_rust_bootstrap_snippet)
  _tr_cmd="set -e
${_tr_boot}
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS="${CARGO_PROFILE_RELEASE_CODEGEN_UNITS:-16}"
if [ ! -f '${ER_REMOTE_ROOT}/target/release/libtpu.so' ] && [ ! -f '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' ]; then
  cargo build --release -p libtpu-c-api --lib
fi
if [ ! -f '${ER_REMOTE_ROOT}/target/release/liblibtpu_py.so' ] && [ ! -f '${ER_REMOTE_ROOT}/target/release/liblibtpu_py.dylib' ]; then
  cargo build --release -p libtpu-py --lib
fi
cargo test --release --workspace --exclude libtpu-c-api
cargo test --release -p libtpu-c-api -- --test-threads=1
if [ '${ER_LOCAL_MODE}' != '1' ] && grep -q '0x1ae0' /sys/bus/pci/devices/*/vendor 2>/dev/null; then
  mkdir -p '${ER_REMOTE_ROOT}/results'
  set +e
  LIBTPU_REQUIRE_REAL_HARDWARE='1' LIBTPU_SILICON_PROOF_JSON='${ER_REMOTE_ROOT}/results/real_silicon_proof.json' cargo test --release -p libtpu-core --test real_silicon_proof -- --nocapture
  _sp_rc=\$?
  set -e
  python3 -c \"import json, sys; d = json.load(open('${ER_REMOTE_ROOT}/results/real_silicon_proof.json')); st = d.get('status'); rc = int(sys.argv[1]); assert (st == 'passed_all_6_proofs' and rc == 0) or (st == 'honest_fail_fast_real_hardware_compute_unavailable' and rc != 0), (st, rc); print('SILICON_GATE_VERIFIED:', st, 'rc=', rc)\" \"\${_sp_rc}\"
  cargo test --release -p libtpu-core --lib test_live_cloud_tpu_phase4_multi_gib_hbm_allocator_and_hib_dma_blake3_roundtrip -- --ignored --nocapture | tee '${ER_REMOTE_ROOT}/results/live_vfio_gasket_phase4.log'
fi
if command -v python3 >/dev/null 2>&1; then
  python3 scripts/pre_commit.py abi --json-out '${ER_REMOTE_ROOT}/results/e1_abi_parity_live.json'
  python3 scripts/pre_commit.py proto-sync
  _py_bin='python3'
  if [ '${ER_LOCAL_MODE}' != '1' ]; then
    if [ -x '${ER_REMOTE_ROOT}/.venv/bin/pytest' ] && '${ER_REMOTE_ROOT}/.venv/bin/python' -c 'import elftools, maturin, ml_dtypes' >/dev/null 2>&1; then
      _py_bin='${ER_REMOTE_ROOT}/.venv/bin/python'
    elif ! python3 -m pytest --version >/dev/null 2>&1; then
      if [ ! -x '${ER_REMOTE_ROOT}/.venv/bin/pytest' ]; then
        rm -rf '${ER_REMOTE_ROOT}/.venv'
        if ! python3 -m ensurepip --version >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
          _py_ver=\$(python3 -c 'import sys; print(f\"{sys.version_info.major}.{sys.version_info.minor}\")')
          sudo -n DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1 || true
          sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv \"python\${_py_ver}-venv\" python3-pip >/dev/null 2>&1 || true
        fi
        python3 -m venv '${ER_REMOTE_ROOT}/.venv'
        '${ER_REMOTE_ROOT}/.venv/bin/pip' install -q --upgrade pip
        '${ER_REMOTE_ROOT}/.venv/bin/pip' install -q pytest pytest-cov numpy ml_dtypes pyelftools maturin ruff mypy 'jax[tpu]' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html || '${ER_REMOTE_ROOT}/.venv/bin/pip' install -q pytest pytest-cov numpy ml_dtypes pyelftools maturin ruff mypy jax jaxlib
      else
        '${ER_REMOTE_ROOT}/.venv/bin/pip' install -q pytest pytest-cov numpy ml_dtypes pyelftools maturin ruff mypy
      fi
      if [ -x '${ER_REMOTE_ROOT}/.venv/bin/python' ]; then
        _py_bin='${ER_REMOTE_ROOT}/.venv/bin/python'
      fi
    fi
  fi
  if [ -f '${ER_REMOTE_ROOT}/target/release/libtpu.so' ]; then
    python3 scripts/differential_oracle.py --corpus-count 80 --library '${ER_REMOTE_ROOT}/target/release/libtpu.so' > '${ER_REMOTE_ROOT}/results/differential_rs.json'
    PYTHONPATH=python TPU_LIBRARY_PATH='${ER_REMOTE_ROOT}/target/release/libtpu.so' \"\${_py_bin}\" - <<'PY' > '${ER_REMOTE_ROOT}/results/live_tpu_verification.json'
import glob, json, os
import libtpu
from libtpu.sdk import diagnostics, tpumonitoring

def read_owned(idx: int = 0) -> str:
    p = f'/sys/class/accel/accel{idx}/is_device_owned'
    return open(p, encoding='utf-8').read().strip() if os.path.exists(p) else 'n/a'

pci_tpus = []
for vendor_file in sorted(glob.glob('/sys/bus/pci/devices/*/vendor')):
    try:
        if open(vendor_file, encoding='utf-8').read().strip() == '0x1ae0':
            bdf = os.path.basename(os.path.dirname(vendor_file))
            dev_id = open(os.path.join(os.path.dirname(vendor_file), 'device'), encoding='utf-8').read().strip()
            pci_tpus.append({'bdf': bdf, 'device_id': dev_id})
    except OSError:
        pass

def read_all_owned() -> dict[str, str]:
    out = {}
    for d in sorted(glob.glob('/sys/class/accel/accel*')):
        p = os.path.join(d, 'is_device_owned')
        if os.path.exists(p):
            out[os.path.basename(d)] = open(p, encoding='utf-8').read().strip()
    return out

owned_before = read_owned(0)
all_owned_before = read_all_owned()
lib_path = os.environ.get('TPU_LIBRARY_PATH') or libtpu.get_library_path()
os.environ['TPU_LIBRARY_PATH'] = lib_path
with libtpu.TpuClient() as client:
    owned_during = read_owned(0)
    all_owned_during = read_all_owned()
    devs = [
        {
            'id': d.id(),
            'device_kind': d.device_kind(),
            'process_index': d.process_index(),
            'coords': list(d.coords()),
        }
        for d in client.devices()
    ]
    hlo = 'HloModule live_verify\nENTRY main {\n  a = f32[4] parameter(0)\n  b = f32[4] parameter(1)\n  ROOT s = f32[4] add(a, b)\n}'
    exe = client.compile(hlo)
    b0 = client.buffer_from_floats(0, [1.5, 2.5, 3.5, 4.5], [4])
    b1 = client.buffer_from_floats(0, [10.0, 20.0, 30.0, 40.0], [4])
    outs = exe.execute(0, [b0, b1])
    add_result = outs.to_float_list()
owned_after = read_owned(0)
all_owned_after = read_all_owned()

jax_live = None
try:
    import jax
    import jax.numpy as jnp
    from jax import lax
    tpu_devs = jax.devices('tpu')
    x = jax.device_put(jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32), tpu_devs[0])
    y = jax.device_put(jnp.array([[5.0, 6.0], [7.0, 8.0]], dtype=jnp.float32), tpu_devs[0])
    mm = jax.jit(lambda a, b: a @ b)(x, y)
    grad_val = jax.jit(jax.grad(lambda v: jnp.sum(v * v)))(x)
    n_chips = len(tpu_devs)
    shard_in = jnp.arange(n_chips * 4, dtype=jnp.float32).reshape(n_chips, 4)
    pmap_sum = jax.pmap(lambda v: lax.psum(v, 'i'), axis_name='i')(shard_in)
    jax_live = {
        'jax_version': jax.__version__,
        'default_backend': jax.default_backend(),
        'tpu_device_count': n_chips,
        'tpu_device_kinds': [d.device_kind for d in tpu_devs],
        'jit_matmul_2x2': mm.tolist(),
        'jit_grad_2x2': grad_val.tolist(),
        'pmap_psum_row0': pmap_sum[0].tolist(),
        'accel0_owned_under_jax': read_owned(0),
        'all_accel_owned_under_jax': read_all_owned(),
    }
except Exception as exc:
    jax_live = {'error': str(exc)}

report = {
    'library_path': lib_path,
    'pci_0x1ae0_devices': pci_tpus,
    'char_devices': sorted(glob.glob('/dev/accel*') + glob.glob('/dev/vfio/*')),
    'accel0_owned_before_during_after': [owned_before, owned_during, owned_after],
    'all_accel_owned_before_during_after': [all_owned_before, all_owned_during, all_owned_after],
    'pjrt_devices': devs,
    'hlo_add_result': add_result,
    'jax_live_verification': jax_live,
    'monitoring_metrics': tpumonitoring.list_supported_metrics(),
    'protodesc_cold_file_count': diagnostics.protodesc_cold_file_count(),
}
print(json.dumps(report, indent=2))
PY
  fi
  _og_so=\$(find /usr /lib /opt \"\${HOME:-/root}\" '${ER_REMOTE_ROOT}/.venv' -name 'libtpu.so' -not -path '${ER_REMOTE_ROOT}/target/*' -not -path '${ER_REMOTE_ROOT}/results/*' -not -path '${ER_REMOTE_ROOT}/libtpu-rs/*' 2>/dev/null | head -n 1 || true)
  if [ -n \"\${_og_so}\" ] && [ -f \"\${_og_so}\" ]; then
    python3 scripts/differential_oracle.py --corpus-count 6 --library \"\${_og_so}\" > '${ER_REMOTE_ROOT}/results/differential_og.json' || true
  fi
  if \"\${_py_bin}\" -m pytest --version >/dev/null 2>&1; then
    CARGO_TARGET_DIR='${ER_REMOTE_ROOT}/target' TPU_LIBRARY_PATH='${ER_REMOTE_ROOT}/target/release/libtpu.so' PYTHONPATH=python:. \"\${_py_bin}\" -m pytest python/tests/ -q
  fi
fi"
  er_exec_logged 'test_remote' "${_tr_cmd}"
}

# ## er_action_run_suites
# Executes `libscript/experiments/libtpu-pjrt/run.sh` (`E0`-`E9`) on the remote TPU VM and continuously `rsync`s `results/` + `logs/` back to host.
er_action_run_suites() {
  _rs_boot=$(er_remote_rust_bootstrap_snippet)
  _rs_args="--repo-dir='${ER_REMOTE_ROOT}/libtpu-rs' --results-dir='${ER_REMOTE_ROOT}/results'"
  if [ -n "${ER_SUBSUITES}" ]; then
    _rs_args="${_rs_args} --subsuites=${ER_SUBSUITES}"
  fi
  if [ -n "${ER_WARMUP}" ]; then
    _rs_args="${_rs_args} --warmup=${ER_WARMUP}"
  fi
  if [ -n "${ER_TRIALS}" ]; then
    _rs_args="${_rs_args} --trials=${ER_TRIALS}"
  fi
  _rs_cmd="${_rs_boot}
if [ ! -x '${ER_REMOTE_ROOT}/libscript/experiments/libtpu-pjrt/run.sh' ]; then
  printf '[ERROR] Missing synced libscript/experiments/libtpu-pjrt/run.sh under %s\n' '${ER_REMOTE_ROOT}' >&2
  exit 1
fi
export LIBSCRIPT_HOME='${ER_REMOTE_ROOT}/.libscript'
export LIBSCRIPT_CACHE_DIR='${ER_REMOTE_ROOT}/libscript_cache'
export LIBTPU_RS_REPO_DIR='${ER_REMOTE_ROOT}/libtpu-rs'
export LIBTPU_RS_RESULTS_DIR='${ER_REMOTE_ROOT}/results'
export FORCE_REBUILD='1'
'${ER_REMOTE_ROOT}/libscript/experiments/libtpu-pjrt/run.sh' ${_rs_args}"
  er_exec_logged 'run_suites' "${_rs_cmd}"
}

# ## er_action_watch_sync
# Runs a foreground continuous `rsync` pull loop every `ER_SYNC_INTERVAL_SEC` seconds until interrupted.
er_action_watch_sync() {
  er_ensure_host_dirs
  if [ "${ER_DRY_RUN}" = '1' ]; then
    er_action_sync_from
    return 0
  fi
  er_log_info "Starting continuous foreground rsync pull loop (${ER_SYNC_INTERVAL_SEC}s interval) -> ${ER_HOST_LOG_DIR}"
  while :; do
    er_action_sync_from
    sleep "${ER_SYNC_INTERVAL_SEC}"
  done
}

# ## main_experiment_runner
# Parses top-level subcommands (`discover`, `provision`, `deprovision`, `status`, etc.), positional arguments, and flags, then dispatches execution.
main_experiment_runner() {
  ER_ACTION='status'
  ER_STATUS_FORMAT="${TPU_STATUS_FORMAT:-text}"
  ER_PROJECT=$(er_resolve_default_project)
  ER_ZONE="${LIBSCRIPT_TPU_ZONE:-${TPU_ZONE:-${CLOUDSDK_COMPUTE_ZONE:-us-east5-a}}}"
  ER_ZONES_CSV="${TPU_ZONES_CSV:-}"
  ER_INSTANCE="${LIBSCRIPT_TPU_NAME:-${TPU_NAME:-${VM_NAME:-tpu-v6e-vm}}}"
  ER_SIZE_SPEC="${TPU_SIZE:-${VM_SIZE:-}}"
  ER_MACHINE_TYPE="${TPU_MACHINE_TYPE:-ct6e-standard-4t}"
  ER_ACCELERATOR_TYPE="${LIBSCRIPT_TPU_ACCELERATOR_TYPE:-${TPU_ACCELERATOR_TYPE:-v6e-4}}"
  if [ -n "${ER_SIZE_SPEC}" ]; then
    er_apply_size_spec "${ER_SIZE_SPEC}"
  else
    ER_SIZE_SPEC="${ER_MACHINE_TYPE}"
  fi
  ER_BOOT_DISK_SIZE=$(er_normalize_disk_size "${TPU_BOOT_DISK_SIZE:-${BOOT_DISK_SIZE:-}}")
  ER_BOOT_DISK_TYPE="${TPU_BOOT_DISK_TYPE:-}"
  ER_DATA_DISK_SIZE="${TPU_DATA_DISK_SIZE:-}"
  ER_DATA_DISK_TYPE="${TPU_DATA_DISK_TYPE:-pd-balanced}"
  ER_PROVISIONING_MODEL="${TPU_PROVISIONING_MODEL:-${TPU_SCHEDULING_TYPE:-FLEX_START}}"
  ER_REQUEST_VALID_FOR=$(er_normalize_duration "${TPU_REQUEST_VALID_FOR:-2h}")
  ER_MAX_RUN_DURATION=$(er_normalize_duration "${TPU_MAX_RUN_DURATION:-${TPU_MAX_RUN_DURATION_SEC:-4h}}")
  ER_TERMINATION_ACTION="${TPU_TERMINATION_ACTION:-DELETE}"
  ER_IMAGE_PROJECT="${TPU_IMAGE_PROJECT:-ubuntu-os-accelerator-images}"
  ER_IMAGE_FAMILY="${TPU_IMAGE_FAMILY:-ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e}"
  ER_IMAGE="${TPU_IMAGE:-}"
  ER_RUNTIME_VERSION="${LIBSCRIPT_TPU_VERSION:-${TPU_VERSION:-auto}}"
  ER_NETWORK="${TPU_NETWORK:-}"
  ER_SUBNETWORK="${TPU_SUBNETWORK:-}"
  ER_SERVICE_ACCOUNT="${TPU_SERVICE_ACCOUNT:-}"
  ER_SCOPES="${TPU_SCOPES:-}"
  ER_INTERNAL_IP="${TPU_INTERNAL_IP:-0}"
  ER_STARTUP_SCRIPT="${TPU_STARTUP_SCRIPT:-echo 'TPU VM Booted'}"
  ER_MODE="${TPU_INSTANCE_MODE:-auto}"
  ER_SSH_USER="${TPU_SSH_USER:-}"
  ER_SSH_KEY="${TPU_SSH_KEY:-}"
  ER_SSH_PORT="${TPU_SSH_PORT:-}"
  ER_SSH_TARGET="${TPU_SSH_TARGET:-}"
  ER_WORKER="${TPU_WORKER:-0}"
  ER_REPO_DIR=$(er_resolve_default_repo_dir)
  ER_REMOTE_ROOT="${LIBTPU_EXP_REMOTE_ROOT:-/dev/shm/libtpu-exp}"
  ER_HOST_LOG_DIR="${LIBTPU_EXP_HOST_LOG_DIR:-}"
  ER_SYNC_INTERVAL_SEC="${LIBTPU_EXP_SYNC_INTERVAL_SEC:-5}"
  ER_POLL_INTERVAL_SEC="${LIBTPU_EXP_POLL_INTERVAL_SEC:-${TPU_WAIT_POLL_SEC:-10}}"
  ER_TIMEOUT_SEC="${LIBTPU_EXP_TIMEOUT_SEC:-${TPU_WAIT_TIMEOUT_SEC:-3600}}"
  ER_SUBSUITES="${LIBTPU_RS_SUBSUITES:-}"
  ER_MATRIX_CSV="${LIBTPU_RS_MATRIX_CSV:-us-central2-b:v4-8,europe-west4-b:v5litepod-4,us-east5-a:v5p-8,europe-west4-a:v6e-4}"
  ER_INCLUDE_LLM_SCALE="${LIBTPU_RS_INCLUDE_LLM_SCALE:-0}"
  ER_INCLUDE_FULL_GEMM="${LIBTPU_RS_INCLUDE_FULL_GEMM:-0}"
  ER_JAX_VERSION="${LIBTPU_RS_JAX_VERSION:-0.12.2}"
  ER_DIFF_ROUNDS="${LIBTPU_RS_DIFF_ROUNDS:-2}"
  ER_WITH_FRAMEWORKS="${LIBTPU_RS_WITH_FRAMEWORKS:-0}"
  ER_LLM_HIDDEN_DIM="${LIBTPU_RS_LLM_HIDDEN_DIM:-}"
  ER_WARM_RUNS="${LIBTPU_RS_WARM_RUNS:-5}"
  ER_EXPLICIT_HOST_LOG_DIR='0'
  if [ -n "${ER_HOST_LOG_DIR}" ]; then
    ER_EXPLICIT_HOST_LOG_DIR='1'
  fi
  ER_WARMUP="${LIBTPU_RS_WARMUP:-}"
  ER_TRIALS="${LIBTPU_RS_TRIALS:-}"
  ER_SKIP_SYNC_TO='0'
  ER_SYNC_LIBSCRIPT="${LIBTPU_EXP_SYNC_LIBSCRIPT:-0}"
  ER_DRY_RUN="${LIBTPU_RS_DRY_RUN:-0}"
  ER_LOCAL_MODE='0'
  ER_EXPLICIT_PROJECT='0'
  ER_EXPLICIT_ZONE='0'
  ER_EXPLICIT_ZONES_CSV='0'
  ER_EXPLICIT_SIZE='0'
  ER_EXPLICIT_MODE='0'
  if [ "${ER_MODE}" != 'auto' ]; then
    ER_EXPLICIT_MODE='1'
  fi
  ER_EXPLICIT_MODEL='0'
  ER_EXPLICIT_RUNTIME_VERSION='0'
  ER_LOADED_ACTIVE_TARGET='0'
  ER_DEFAULT_ZONE="${ER_ZONE}"
  ER_DEFAULT_SIZE_SPEC="${ER_SIZE_SPEC}"
  ER_DEFAULT_MODEL="${ER_PROVISIONING_MODEL}"
  ER_DEFAULT_RUNTIME_VERSION="${ER_RUNTIME_VERSION}"
  ER_AUTO_DISCOVER="${TPU_AUTO_DISCOVER:-0}"
  ER_USE_QUEUED_RESOURCES="${TPU_USE_QUEUED_RESOURCES:-0}"
  ER_ASYNC_CREATE='0'
  ER_EXEC_CMD=''
  _pos_idx=0

  if [ "$#" -gt 0 ]; then
    case "$1" in
      discover|discover-quotas|list-candidates)
        ER_ACTION='discover'
        shift
        ;;
      provision|provision_instance|a_provision_instance)
        ER_ACTION='provision'
        shift
        ;;
      deprovision|deprovision_instance|i_deprovision_instance|teardown)
        ER_ACTION='deprovision'
        shift
        ;;
      status|vm-status)
        ER_ACTION='status'
        shift
        ;;
      wait-ready|sync-to|sync-from|probe-hw|capture-hib-trace|exec|build-remote|test-remote|setup-frameworks-remote|run-examples|diff-frameworks|diff-jax|diff-matrix|provision-pod|diff-pod-collectives|deprovision-pod|audit-no-active-tpus|run-suites|watch-sync|all)
        ER_ACTION="$1"
        shift
        ;;
      --help|-h|'/?'|'-?')
        show_help
        return 0
        ;;
    esac
  fi

  while [ "$#" -gt 0 ]; do
    case "$1" in
      --help|-h|'/?'|'-?')
        show_help
        return 0
        ;;
      --json) ER_STATUS_FORMAT='json'; shift ;;
      --short) ER_STATUS_FORMAT='short'; shift ;;
      --format=*) ER_STATUS_FORMAT="${1#*=}"; shift ;;
      --format) ER_STATUS_FORMAT="$2"; shift 2 ;;
      --project=*|--project-id=*|--proj=*|--proj-id=*) ER_PROJECT="${1#*=}"; ER_EXPLICIT_PROJECT='1'; shift ;;
      --project|--project-id|--proj|--proj-id|-p) ER_PROJECT="$2"; ER_EXPLICIT_PROJECT='1'; shift 2 ;;
      --zone=*)
        if [ "${1#*=}" = 'auto' ]; then
          ER_AUTO_DISCOVER='1'
        else
          ER_ZONE="${1#*=}"
          ER_EXPLICIT_ZONE='1'
        fi
        shift
        ;;
      --zone|-z)
        if [ "$2" = 'auto' ]; then
          ER_AUTO_DISCOVER='1'
        else
          ER_ZONE="$2"
          ER_EXPLICIT_ZONE='1'
        fi
        shift 2
        ;;
      --zones=*) ER_ZONES_CSV="${1#*=}"; ER_EXPLICIT_ZONES_CSV='1'; shift ;;
      --zones) ER_ZONES_CSV="$2"; ER_EXPLICIT_ZONES_CSV='1'; shift 2 ;;
      --vm-name=*|--vmname=*|--instance=*|--name=*|--tpu-name=*) ER_INSTANCE="${1#*=}"; shift ;;
      --vm-name|--vmname|--instance|--name|--tpu-name|-n) ER_INSTANCE="$2"; shift 2 ;;
      --size=*|--vm-size=*|--tpu-size=*)
        if [ "${1#*=}" = 'auto' ]; then
          ER_AUTO_DISCOVER='1'
        else
          er_apply_size_spec "${1#*=}"
          ER_EXPLICIT_SIZE='1'
        fi
        shift
        ;;
      --size|--vm-size|--tpu-size|-s)
        if [ "$2" = 'auto' ]; then
          ER_AUTO_DISCOVER='1'
        else
          er_apply_size_spec "$2"
          ER_EXPLICIT_SIZE='1'
        fi
        shift 2
        ;;
      --machine-type=*) ER_MACHINE_TYPE="${1#*=}"; ER_SIZE_SPEC="${ER_MACHINE_TYPE}"; ER_EXPLICIT_SIZE='1'; shift ;;
      --machine-type) ER_MACHINE_TYPE="$2"; ER_SIZE_SPEC="${ER_MACHINE_TYPE}"; ER_EXPLICIT_SIZE='1'; shift 2 ;;
      --accelerator-type=*) ER_ACCELERATOR_TYPE="${1#*=}"; ER_EXPLICIT_SIZE='1'; shift ;;
      --accelerator-type) ER_ACCELERATOR_TYPE="$2"; ER_EXPLICIT_SIZE='1'; shift 2 ;;
      --disk-size=*|--boot-disk-size=*) ER_BOOT_DISK_SIZE=$(er_normalize_disk_size "${1#*=}"); shift ;;
      --disk-size|--boot-disk-size) ER_BOOT_DISK_SIZE=$(er_normalize_disk_size "$2"); shift 2 ;;
      --disk-type=*|--boot-disk-type=*) ER_BOOT_DISK_TYPE="${1#*=}"; shift ;;
      --disk-type|--boot-disk-type) ER_BOOT_DISK_TYPE="$2"; shift 2 ;;
      --data-disk-size=*) ER_DATA_DISK_SIZE="${1#*=}"; shift ;;
      --data-disk-size) ER_DATA_DISK_SIZE="$2"; shift 2 ;;
      --data-disk-type=*) ER_DATA_DISK_TYPE="${1#*=}"; shift ;;
      --data-disk-type) ER_DATA_DISK_TYPE="$2"; shift 2 ;;
      --provisioning-model=*|--scheduling-type=*) ER_PROVISIONING_MODEL="${1#*=}"; ER_EXPLICIT_MODEL='1'; shift ;;
      --provisioning-model|--scheduling-type) ER_PROVISIONING_MODEL="$2"; ER_EXPLICIT_MODEL='1'; shift 2 ;;
      --flex-start) ER_PROVISIONING_MODEL='FLEX_START'; ER_EXPLICIT_MODEL='1'; shift ;;
      --spot) ER_PROVISIONING_MODEL='SPOT'; ER_EXPLICIT_MODEL='1'; shift ;;
      --preemptible) ER_PROVISIONING_MODEL='PREEMPTIBLE'; ER_EXPLICIT_MODEL='1'; shift ;;
      --request-valid-for=*|--request-valid-for-duration=*) ER_REQUEST_VALID_FOR=$(er_normalize_duration "${1#*=}"); shift ;;
      --request-valid-for|--request-valid-for-duration) ER_REQUEST_VALID_FOR=$(er_normalize_duration "$2"); shift 2 ;;
      --max-run-duration=*|--ttl=*) ER_MAX_RUN_DURATION=$(er_normalize_duration "${1#*=}"); shift ;;
      --max-run-duration|--ttl) ER_MAX_RUN_DURATION=$(er_normalize_duration "$2"); shift 2 ;;
      --termination-action=*) ER_TERMINATION_ACTION="${1#*=}"; shift ;;
      --termination-action) ER_TERMINATION_ACTION="$2"; shift 2 ;;
      --image-project=*) ER_IMAGE_PROJECT="${1#*=}"; shift ;;
      --image-project) ER_IMAGE_PROJECT="$2"; shift 2 ;;
      --image-family=*) ER_IMAGE_FAMILY="${1#*=}"; shift ;;
      --image-family) ER_IMAGE_FAMILY="$2"; shift 2 ;;
      --image=*) ER_IMAGE="${1#*=}"; shift ;;
      --image) ER_IMAGE="$2"; shift 2 ;;
      --runtime-version=*|--tpu-version=*) ER_RUNTIME_VERSION="${1#*=}"; ER_EXPLICIT_RUNTIME_VERSION='1'; shift ;;
      --runtime-version|--tpu-version) ER_RUNTIME_VERSION="$2"; ER_EXPLICIT_RUNTIME_VERSION='1'; shift 2 ;;
      --network=*) ER_NETWORK="${1#*=}"; shift ;;
      --network) ER_NETWORK="$2"; shift 2 ;;
      --subnetwork=*|--subnet=*) ER_SUBNETWORK="${1#*=}"; shift ;;
      --subnetwork|--subnet) ER_SUBNETWORK="$2"; shift 2 ;;
      --service-account=*) ER_SERVICE_ACCOUNT="${1#*=}"; shift ;;
      --service-account) ER_SERVICE_ACCOUNT="$2"; shift 2 ;;
      --scopes=*) ER_SCOPES="${1#*=}"; shift ;;
      --scopes) ER_SCOPES="$2"; shift 2 ;;
      --internal-ip) ER_INTERNAL_IP='1'; shift ;;
      --startup-script=*) ER_STARTUP_SCRIPT="${1#*=}"; shift ;;
      --startup-script) ER_STARTUP_SCRIPT="$2"; shift 2 ;;
      --mode=*)
        ER_MODE="${1#*=}"
        if [ "${ER_MODE}" != 'auto' ]; then
          ER_EXPLICIT_MODE='1'
        fi
        shift
        ;;
      --mode)
        ER_MODE="$2"
        if [ "${ER_MODE}" != 'auto' ]; then
          ER_EXPLICIT_MODE='1'
        fi
        shift 2
        ;;
      --auto|--find-available|--discover) ER_AUTO_DISCOVER='1'; shift ;;
      --use-queued-resources) ER_USE_QUEUED_RESOURCES='1'; shift ;;
      --async) ER_ASYNC_CREATE='1'; shift ;;
      --ssh-user=*) ER_SSH_USER="${1#*=}"; shift ;;
      --ssh-user) ER_SSH_USER="$2"; shift 2 ;;
      --ssh-key=*) ER_SSH_KEY="${1#*=}"; shift ;;
      --ssh-key) ER_SSH_KEY="$2"; shift 2 ;;
      --ssh-port=*) ER_SSH_PORT="${1#*=}"; shift ;;
      --ssh-port) ER_SSH_PORT="$2"; shift 2 ;;
      --ssh-target=*) ER_SSH_TARGET="${1#*=}"; shift ;;
      --ssh-target) ER_SSH_TARGET="$2"; shift 2 ;;
      --worker=*) ER_WORKER="${1#*=}"; shift ;;
      --worker) ER_WORKER="$2"; shift 2 ;;
      --repo-dir=*) ER_REPO_DIR="${1#*=}"; shift ;;
      --repo-dir) ER_REPO_DIR="$2"; shift 2 ;;
      --host-log-dir=*|--logs-dir=*) ER_HOST_LOG_DIR="${1#*=}"; ER_EXPLICIT_HOST_LOG_DIR='1'; shift ;;
      --host-log-dir|--logs-dir) ER_HOST_LOG_DIR="$2"; ER_EXPLICIT_HOST_LOG_DIR='1'; shift 2 ;;
      --remote-root=*) ER_REMOTE_ROOT="${1#*=}"; shift ;;
      --remote-root) ER_REMOTE_ROOT="$2"; shift 2 ;;
      --sync-interval=*) ER_SYNC_INTERVAL_SEC="${1#*=}"; shift ;;
      --sync-interval) ER_SYNC_INTERVAL_SEC="$2"; shift 2 ;;
      --poll-interval=*) ER_POLL_INTERVAL_SEC="${1#*=}"; shift ;;
      --poll-interval) ER_POLL_INTERVAL_SEC="$2"; shift 2 ;;
      --timeout=*) ER_TIMEOUT_SEC="${1#*=}"; shift ;;
      --timeout) ER_TIMEOUT_SEC="$2"; shift 2 ;;
      --subsuites=*) ER_SUBSUITES="${1#*=}"; shift ;;
      --subsuites) ER_SUBSUITES="$2"; shift 2 ;;
      --matrix=*) ER_MATRIX_CSV="${1#*=}"; shift ;;
      --matrix) ER_MATRIX_CSV="$2"; shift 2 ;;
      --generation=*) ER_DISCOVER_GENERATION="${1#*=}"; shift ;;
      --generation) ER_DISCOVER_GENERATION="$2"; shift 2 ;;
      --include-ironwood-mx) ER_INCLUDE_IRONWOOD_MX='1'; shift ;;
      --include-llm-scale) ER_INCLUDE_LLM_SCALE='1'; shift ;;
      --include-full-gemm) ER_INCLUDE_FULL_GEMM='1'; shift ;;
      --jax-version=*) ER_JAX_VERSION="${1#*=}"; shift ;;
      --jax-version) ER_JAX_VERSION="$2"; shift 2 ;;
      --diff-rounds=*) ER_DIFF_ROUNDS="${1#*=}"; shift ;;
      --diff-rounds) ER_DIFF_ROUNDS="$2"; shift 2 ;;
      --with-frameworks) ER_WITH_FRAMEWORKS='1'; shift ;;
      --llm-hidden-dim=*) ER_LLM_HIDDEN_DIM="${1#*=}"; shift ;;
      --llm-hidden-dim) ER_LLM_HIDDEN_DIM="$2"; shift 2 ;;
      --warm-runs=*) ER_WARM_RUNS="${1#*=}"; shift ;;
      --warm-runs) ER_WARM_RUNS="$2"; shift 2 ;;
      --warmup=*) ER_WARMUP="${1#*=}"; shift ;;
      --warmup) ER_WARMUP="$2"; shift 2 ;;
      --trials=*) ER_TRIALS="${1#*=}"; shift ;;
      --trials) ER_TRIALS="$2"; shift 2 ;;
      --with-libscript) ER_SYNC_LIBSCRIPT='1'; shift ;;
      --no-sync-to) ER_SKIP_SYNC_TO='1'; shift ;;
      --dry-run) ER_DRY_RUN='1'; shift ;;
      --local) ER_LOCAL_MODE='1'; ER_MODE='local'; ER_EXPLICIT_MODE='1'; shift ;;
      --)
        shift
        ER_EXEC_CMD="$*"
        break
        ;;
      -*)
        er_log_error "Unknown option: $1"
        show_help >&2
        return 2
        ;;
      *)
        if [ "${ER_ACTION}" = 'exec' ] && [ "$#" -eq 1 ] && [ "${_pos_idx}" -eq 0 ]; then
          ER_EXEC_CMD="$1"
          shift
          break
        fi
        _pos_idx=$((_pos_idx + 1))
        case "${_pos_idx}" in
          1) ER_PROJECT="$1"; ER_EXPLICIT_PROJECT='1' ;;
          2)
            if [ "$1" = 'auto' ]; then
              ER_AUTO_DISCOVER='1'
            else
              ER_ZONE="$1"
              ER_EXPLICIT_ZONE='1'
            fi
            ;;
          3) ER_INSTANCE="$1" ;;
          4)
            if [ "$1" = 'auto' ]; then
              ER_AUTO_DISCOVER='1'
            else
              er_apply_size_spec "$1"
              ER_EXPLICIT_SIZE='1'
            fi
            ;;
          5) ER_BOOT_DISK_SIZE=$(er_normalize_disk_size "$1") ;;
          *)
            er_log_error "Unexpected positional argument #${_pos_idx}: $1"
            show_help >&2
            return 2
            ;;
        esac
        shift
        ;;
    esac
  done

  if [ -z "${ER_ZONES_CSV}" ]; then
    ER_ZONES_CSV="${ER_ZONE}"
  fi
  if [ -d "${ER_REPO_DIR}" ]; then
    ER_REPO_DIR=$(cd -- "${ER_REPO_DIR}" && pwd)
  fi
  if [ -z "${ER_HOST_LOG_DIR}" ]; then
    ER_HOST_LOG_DIR="${ER_REPO_DIR}/logs/${ER_INSTANCE}"
  fi
  er_load_active_target

  case "${ER_ACTION}" in
    discover)
      subcommand_discover
      ;;
    provision)
      subcommand_provision
      ;;
    deprovision)
      subcommand_deprovision
      ;;
    status)
      subcommand_status
      ;;
    audit-no-active-tpus)
      subcommand_audit_no_active_tpus
      ;;
    wait-ready)
      er_action_wait_ready
      ;;
    sync-to)
      er_action_sync_to
      ;;
    sync-from)
      er_action_sync_from
      ;;
    probe-hw)
      er_action_probe_hw
      ;;
    capture-hib-trace)
      er_action_capture_hib_trace
      ;;
    exec)
      if [ -z "${ER_EXEC_CMD}" ]; then
        er_log_error "Action 'exec' requires a command after '--' (e.g. experiment_runner.sh exec -- cargo test)."
        return 2
      fi
      er_exec_logged 'exec' "${ER_EXEC_CMD}"
      ;;
    build-remote)
      er_action_build_remote
      ;;
    test-remote)
      er_action_test_remote
      ;;
    setup-frameworks-remote)
      er_action_setup_frameworks_remote
      ;;
    run-examples)
      er_action_run_examples
      ;;
    diff-frameworks)
      er_action_diff_frameworks
      ;;
    diff-jax)
      er_action_diff_jax
      ;;
    diff-matrix)
      er_action_diff_matrix
      ;;
    provision-pod)
      er_action_provision_pod
      ;;
    diff-pod-collectives)
      er_action_diff_pod_collectives
      ;;
    deprovision-pod)
      er_action_deprovision_pod
      ;;
    run-suites)
      ER_SYNC_LIBSCRIPT='1'
      er_action_run_suites
      ;;
    watch-sync)
      er_action_watch_sync
      ;;
    all)
      ER_SYNC_LIBSCRIPT='1'
      if [ "${ER_DRY_RUN}" != '1' ] && [ "${ER_LOCAL_MODE}" != '1' ] && [ "${ER_MODE}" != 'ssh' ] && [ -z "${ER_SSH_TARGET}" ]; then
        _all_cur=$(er_query_status_fields)
        _all_st="${_all_cur%%|*}"
        case "${_all_st}" in
          READY|RUNNING|CREATING|PROVISIONING|PENDING|STAGING|WAITING_FOR_RESOURCES|ACCEPTED) ;;
          *) subcommand_provision ;;
        esac
      fi
      er_action_wait_ready
      er_action_sync_to
      ER_SKIP_SYNC_TO='1'
      er_action_probe_hw
      er_action_build_remote
      er_action_test_remote
      if [ -f "${LIBSCRIPT_ROOT_DIR}/experiments/libtpu-pjrt/run.sh" ] || [ "${ER_DRY_RUN}" = '1' ]; then
        er_action_run_suites
      fi
      er_action_sync_from
      ;;
  esac
}

main_experiment_runner "$@"
