#!/bin/sh
# ## Overview
# Idempotent, parameterized Cloud TPU (GCE `ct6e`/`ct5lp`/`ct5p` or Cloud TPU VM) lifecycle and continuous bidirectional `rsync` experiment runner with automatic `gcloud` bootstrap via LibScript (`google-cloud-sdk`) and persistent host-side `stdout`/`stderr` capture for `libtpu-rs` (`experiments/libtpu-pjrt`).
# ## Usage
# ./scripts/experiment_runner.sh <provision|deprovision|status|wait-ready|sync-to|sync-from|probe-hw|exec|build-remote|test-remote|run-suites|watch-sync|all> [project_id] [zone] [vm_name] [size] [disk_size] [--project-id=<id>] [--zone=<zone>] [--zones=<csv>] [--vm-name=<name>] [--size=<sku_or_slice>] [--disk-size=<gb>] [--provisioning-model=<FLEX_START|SPOT|STANDARD>] [--request-valid-for=<dur>] [--max-run-duration=<dur>] [--json] [--short] [--dry-run] [--local] [-- <cmd>...]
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
    ct*)
      ER_MACHINE_TYPE="${_ass_raw}"
      ;;
    v[2-7]*|tpu7*)
      ER_ACCELERATOR_TYPE="${_ass_raw}"
      ;;
    *)
      ER_MACHINE_TYPE="${_ass_raw}"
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

# ## show_help
# Displays CLI usage, top-level subcommands, positional arguments, flags, and LibScript environment variables.
show_help() {
  printf '%s\n' 'Usage:'
  printf '%s\n' '  experiment_runner.sh <subcommand> [project_id] [zone] [vm_name] [size] [disk_size] [options] [-- <remote_cmd>...]'
  printf '\n'
  printf '%s\n' 'Top-Level Lifecycle Subcommands:'
  printf '%s\n' '  provision      Idempotently create (or adopt/start) GCE TPU VM or Cloud TPU VM across candidate zones.'
  printf '%s\n' '  deprovision    Sync final logs to host, idempotently delete the TPU VM if present, and report VM status.'
  printf '%s\n' '  status         Display live VM status (e.g., PENDING, PROVISIONING, RUNNING, NOT_FOUND), IP, size, and operation state.'
  printf '\n'
  printf '%s\n' 'Experiment & Sync Subcommands:'
  printf '%s\n' '  wait-ready     Poll VM status until RUNNING and SSH-reachable, logging every sample.'
  printf '%s\n' '  sync-to        Rsync local libtpu-rs (and libscript when requested) to remote /dev/shm.'
  printf '%s\n' '  sync-from      Rsync remote logs, stdout/stderr captures, and results back to host.'
  printf '%s\n' '  probe-hw       Capture non-destructive PCIe 0x1ae0, VFIO/Gasket, BAR, and RAM telemetry.'
  printf '%s\n' '  exec           Sync to VM, run command with live tee + background rsync loop + final pull.'
  printf '%s\n' '  build-remote   Build release libtpu-rs workspace and wheel in remote /dev/shm.'
  printf '%s\n' '  test-remote    Execute Rust, ABI, differential oracle, and Python/JAX hardware tests.'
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
    libscript_ssh_mux_opts
  else
    printf '%s\n' '-o BatchMode=yes -o StrictHostKeyChecking=no -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ConnectTimeout=20'
  fi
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
  if gcloud compute instances describe "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --format='value(status)' >/dev/null 2>&1; then
    printf 'gce-instance\n'
    return 0
  fi
  if [ -x "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" ]; then
    _tpu_probe=$(GCP_PROJECT_ID="${ER_PROJECT}" TPU_ZONE="${ER_ZONE}" "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" status "${ER_INSTANCE}" 2>/dev/null | tail -n 1 | awk '{ gsub(/[[:space:]]/, ""); print }' || true)
    if [ -n "${_tpu_probe}" ] && [ "${_tpu_probe}" != 'NOT_FOUND' ] && [ "${_tpu_probe}" != 'UNKNOWN' ]; then
      printf 'tpu-vm\n'
      return 0
    fi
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

  if [ -x "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" ]; then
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
# Queries `<op_type>|<op_status>|<op_error_code>` for the latest GCE operation targeting `ER_INSTANCE`.
er_query_latest_operation_summary() {
  if [ "${ER_DRY_RUN}" = '1' ] || [ "$(er_detect_backend_mode)" = 'local' ] || [ "$(er_detect_backend_mode)" = 'ssh' ]; then
    printf '|||\n'
    return 0
  fi
  er_ensure_gcloud || { printf '|||\n'; return 0; }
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
# Top-level `status` subcommand: queries live VM state (e.g., `PENDING`, `RUNNING`, `NOT_FOUND`), writes `status/latest.json`, and prints human, `--json`, or `--short` output.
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
  _op_err=$(printf '%s' "${_op_err}" | awk '{ gsub(/[[:space:]]/, ""); print }')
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
# Top-level `provision` subcommand: two-pass idempotent VM creation/adoption/restart across `--zones` candidates, auto-installing `gcloud` via LibScript if missing.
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

  if [ "${ER_MODE}" = 'tpu-vm' ] && [ -x "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" ]; then
    _existing_tpu=$(er_query_status_fields)
    _existing_tpu_st="${_existing_tpu%%|*}"
    if [ "${_existing_tpu_st}" != 'NOT_FOUND' ] && [ "${_existing_tpu_st}" != 'UNKNOWN' ]; then
      er_log_info "[IDEMPOTENT] Cloud TPU VM '${ER_INSTANCE}' already exists in '${ER_ZONE}' (status=${_existing_tpu_st})."
      subcommand_status
      return 0
    fi
    _tpu_sched='on-demand'
    case "${ER_PROVISIONING_MODEL}" in
      SPOT|spot) _tpu_sched='spot' ;;
      PREEMPTIBLE|preemptible) _tpu_sched='preemptible' ;;
    esac
    GCP_PROJECT_ID="${ER_PROJECT}" \
      TPU_ZONE="${ER_ZONE}" \
      TPU_ACCELERATOR_TYPE="${ER_ACCELERATOR_TYPE}" \
      TPU_VERSION="${ER_RUNTIME_VERSION}" \
      TPU_SCHEDULING_TYPE="${_tpu_sched}" \
      TPU_DATA_DISK_SIZE="${ER_DATA_DISK_SIZE}" \
      TPU_DATA_DISK_TYPE="${ER_DATA_DISK_TYPE}" \
      TPU_NETWORK="${ER_NETWORK}" \
      TPU_SUBNETWORK="${ER_SUBNETWORK}" \
      "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" create "${ER_INSTANCE}" >> "${_pr_log}" 2>&1
    _tpu_rc=$?
    subcommand_status
    return "${_tpu_rc}"
  fi

  # Pass 1 (Idempotency): scan all candidate zones before creating anything.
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
        subcommand_status
        return 0
        ;;
      STOPPED|TERMINATED)
        er_log_info "[IDEMPOTENT] Starting existing stopped instance '${ER_INSTANCE}' in '${ER_PROJECT}/${ER_ZONE}'..."
        gcloud compute instances start "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --async --quiet >> "${_pr_log}" 2>&1 || true
        subcommand_status
        return 0
        ;;
    esac
  done
  IFS="${_old_ifs}"

  # Pass 2: create in first available candidate zone.
  _old_ifs="${IFS}"
  IFS=','
  for _cand_zone in ${ER_ZONES_CSV}; do
    IFS="${_old_ifs}"
    [ -n "${_cand_zone}" ] || continue
    ER_ZONE="${_cand_zone}"
    er_log_info "Requesting GCE TPU instance '${ER_INSTANCE}' (${ER_MACHINE_TYPE}, model=${ER_PROVISIONING_MODEL}) in '${ER_PROJECT}/${ER_ZONE}'..."
    if er_create_gce_instance_in_zone "${ER_ZONE}" >> "${_pr_log}" 2>&1; then
      er_log_info "Submitted create request for '${ER_INSTANCE}' in '${ER_PROJECT}/${ER_ZONE}'."
      subcommand_status
      return 0
    fi
  done
  IFS="${_old_ifs}"
  er_log_error "Failed to provision '${ER_INSTANCE}' across candidate zones: ${ER_ZONES_CSV}"
  return 1
}

# ## subcommand_deprovision
# Top-level `deprovision` subcommand: pulls final logs if `RUNNING`, idempotently deletes the TPU VM when present, and reports VM status.
subcommand_deprovision() {
  er_ensure_host_dirs
  _dp_log="${ER_HOST_LOG_DIR}/status/deprovision.log"
  if [ "${ER_DRY_RUN}" = '1' ]; then
    printf '[DRY-RUN] deprovision instance=%s (%s/%s)\n' "${ER_INSTANCE}" "${ER_PROJECT}" "${ER_ZONE}" | tee -a "${_dp_log}"
    printf 'VM Status: DRY_RUN\n'
    return 0
  fi

  er_ensure_gcloud
  _dp_fields=$(er_query_status_fields)
  _dp_st="${_dp_fields%%|*}"
  if [ "${_dp_st}" = 'RUNNING' ]; then
    er_action_sync_from || true
  fi
  if [ "${_dp_st}" = 'NOT_FOUND' ]; then
    er_log_info "[IDEMPOTENT] Instance '${ER_INSTANCE}' already absent in '${ER_PROJECT}/${ER_ZONE}'."
    subcommand_status
    return 0
  fi

  if [ "${ER_MODE}" = 'tpu-vm' ] && [ -x "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" ]; then
    GCP_PROJECT_ID="${ER_PROJECT}" TPU_ZONE="${ER_ZONE}" \
      "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" delete "${ER_INSTANCE}" >> "${_dp_log}" 2>&1 || true
    subcommand_status
    return 0
  fi
  gcloud compute instances delete "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --quiet >> "${_dp_log}" 2>&1 || true
  subcommand_status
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

  _rse_fields=$(er_query_status_fields)
  _rse_st="${_rse_fields%%|*}"
  _rse_rest="${_rse_fields#*|}"
  _rse_ip="${_rse_rest%%|*}"
  if [ "${_rse_st}" != 'RUNNING' ]; then
    er_log_error "Instance '${ER_INSTANCE}' in ${ER_PROJECT}/${ER_ZONE} is '${_rse_st}' (not RUNNING)."
    return 1
  fi

  _gce_key="${ER_SSH_KEY:-${HOME:-/tmp}/.ssh/google_compute_engine}"
  if [ ! -f "${_gce_key}" ] && command -v gcloud >/dev/null 2>&1; then
    gcloud compute config-ssh --project="${ER_PROJECT}" --quiet >/dev/null 2>&1 || true
  fi

  if [ -z "${ER_SSH_USER}" ] && [ -z "${ER_SSH_PORT}" ] && [ "${ER_INTERNAL_IP}" != '1' ]; then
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
# Returns SSH mux flags plus optional `-i <ssh_key>` and `-p <ssh_port>`.
er_ssh_key_opts() {
  _sko_base=$(er_ssh_mux_opts)
  _sko_key="${ER_SSH_KEY:-${HOME:-/tmp}/.ssh/google_compute_engine}"
  if [ -f "${_sko_key}" ]; then
    _sko_base="${_sko_base} -i ${_sko_key}"
  fi
  if [ -n "${ER_SSH_PORT}" ]; then
    _sko_base="${_sko_base} -p ${ER_SSH_PORT}"
  fi
  printf '%s\n' "${_sko_base}"
}

# ## er_run_ssh_raw
# Executes a remote POSIX shell snippet on the target VM using OpenSSH or `gcloud compute ssh` / `gcp-tpu-vm/cli.sh`.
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

  if _rsr_target=$(er_resolve_ssh_endpoint 2>/dev/null) && [ "${_rsr_target}" != 'local' ]; then
    _rsr_opts=$(er_ssh_key_opts)
    # shellcheck disable=SC2086,SC2029
    if ssh ${_rsr_opts} "${_rsr_target}" "${_rsr_cmd}"; then
      return 0
    fi
  fi

  er_ensure_gcloud
  if [ "${_rsr_mode}" = 'tpu-vm' ] && [ -x "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" ]; then
    GCP_PROJECT_ID="${ER_PROJECT}" TPU_ZONE="${ER_ZONE}" \
      "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" ssh "${ER_INSTANCE}" --worker="${ER_WORKER}" -- "${_rsr_cmd}"
    return $?
  fi

  set -- gcloud compute ssh "${ER_INSTANCE}" --zone="${ER_ZONE}" --project="${ER_PROJECT}" --quiet
  if [ "${ER_INTERNAL_IP}" = '1' ]; then
    set -- "$@" --internal-ip
  fi
  "$@" --command="${_rsr_cmd}"
}

# ## er_action_wait_ready
# Polls VM status until `RUNNING` and verifies live SSH connectivity, logging every poll iteration on host.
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

    if [ "${_wr_st}" = 'RUNNING' ]; then
      gcloud compute config-ssh --project="${ER_PROJECT}" --quiet >> "${_wr_log}" 2>&1 || true
      if er_run_ssh_raw "mkdir -p '${ER_REMOTE_ROOT}/logs' '${ER_REMOTE_ROOT}/results' && printf 'SSH_READY\n'" >> "${_wr_log}" 2>&1; then
        subcommand_status >/dev/null
        er_log_info "Instance '${ER_INSTANCE}' (${_wr_ip:-ssh}) is RUNNING and SSH-ready."
        return 0
      fi
    elif [ "${_wr_st}" = 'TERMINATED' ] || [ "${_wr_st}" = 'STOPPED' ] || [ "${_wr_st}" = 'NOT_FOUND' ]; then
      _wr_op_raw=$(er_query_latest_operation_summary)
      _wr_op_err="${_wr_op_raw##*|}"
      er_log_error "Instance '${ER_INSTANCE}' entered terminal/missing state '${_wr_st}' (last_op_error='${_wr_op_err:-none}')."
      return 1
    fi

    sleep "${ER_POLL_INTERVAL_SEC}"
    _wr_elapsed=$((_wr_elapsed + ER_POLL_INTERVAL_SEC))
  done

  er_log_error "Timed out after ${ER_TIMEOUT_SEC}s waiting for '${ER_INSTANCE}' to reach RUNNING + SSH-ready."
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
    rsync -a --exclude='.git/' --exclude='/target/' --exclude='/logs/' --exclude='.pytest_cache/' --exclude='.mypy_cache/' --exclude='.ruff_cache/' --exclude='__pycache__/' "${ER_REPO_DIR}/" "${ER_REMOTE_ROOT}/libtpu-rs/" > "${_st_out}" 2> "${_st_err}"
    if [ "${ER_SYNC_LIBSCRIPT}" = '1' ] && [ -f "${LIBSCRIPT_ROOT_DIR}/libscript.sh" ]; then
      mkdir -p "${ER_REMOTE_ROOT}/libscript"
      # libscript-allow-raw-sync
      rsync -a --exclude='.git/' --exclude='/cache/' --exclude='/build/' --exclude='.venv*/' --exclude='results/' "${LIBSCRIPT_ROOT_DIR}/" "${ER_REMOTE_ROOT}/libscript/" >> "${_st_out}" 2>> "${_st_err}"
    fi
    er_log_info "Synced local workspace into loopback staging '${ER_REMOTE_ROOT}'."
    return 0
  fi

  er_run_ssh_raw "mkdir -p '${ER_REMOTE_ROOT}/libtpu-rs' '${ER_REMOTE_ROOT}/logs' '${ER_REMOTE_ROOT}/results' '${ER_REMOTE_ROOT}/target' '${ER_REMOTE_ROOT}/hardware'" >> "${_st_out}" 2>> "${_st_err}"

  if _st_target=$(er_resolve_ssh_endpoint 2>/dev/null) && [ "${_st_target}" != 'local' ]; then
    _st_ssh_opts=$(er_ssh_key_opts)
    if command -v libscript_sync_app_to_remote >/dev/null 2>&1; then
      LIBSCRIPT_SSH_EXTRA_OPTS="${_st_ssh_opts}" libscript_sync_app_to_remote "${ER_REPO_DIR}" "${_st_target}" "${ER_REMOTE_ROOT}/libtpu-rs" >> "${_st_out}" 2>> "${_st_err}"
    else
      # libscript-allow-raw-sync
      rsync -az --delete --filter='P target' --filter='P .venv' --exclude='.git/' --exclude='/target/' --exclude='/logs/' --exclude='__pycache__/' -e "ssh ${_st_ssh_opts}" "${ER_REPO_DIR}/" "${_st_target}:${ER_REMOTE_ROOT}/libtpu-rs/" >> "${_st_out}" 2>> "${_st_err}"
    fi

    if [ "${ER_SYNC_LIBSCRIPT}" = '1' ] && [ -f "${LIBSCRIPT_ROOT_DIR}/libscript.sh" ]; then
      # libscript-allow-raw-sync
      rsync -az --exclude='.git/' --exclude='/cache/' --exclude='/build/' --exclude='.venv*/' --exclude='results/' --exclude='__pycache__/' -e "ssh ${_st_ssh_opts}" "${LIBSCRIPT_ROOT_DIR}/" "${_st_target}:${ER_REMOTE_ROOT}/libscript/" >> "${_st_out}" 2>> "${_st_err}"
    fi
    er_log_info "Synced libtpu-rs to ${_st_target}:${ER_REMOTE_ROOT}/libtpu-rs (log: ${_st_out})."
    return 0
  fi

  if [ "${_st_mode}" = 'tpu-vm' ] && [ -x "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" ]; then
    GCP_PROJECT_ID="${ER_PROJECT}" TPU_ZONE="${ER_ZONE}" \
      "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" sync-repo "${ER_INSTANCE}" "${ER_REPO_DIR}" "${ER_REMOTE_ROOT}/libtpu-rs" >> "${_st_out}" 2>> "${_st_err}"
    return 0
  fi

  er_log_error "Unable to resolve OpenSSH endpoint for sync-to on '${ER_INSTANCE}'."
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

  if _sf_target=$(er_resolve_ssh_endpoint 2>/dev/null) && [ "${_sf_target}" != 'local' ]; then
    _sf_ssh_opts=$(er_ssh_key_opts)
    for _sf_pair in 'logs:remote_logs' 'results:results' 'hardware:hardware'; do
      _sf_src="${ER_REMOTE_ROOT}/${_sf_pair%%:*}"
      _sf_dst="${ER_HOST_LOG_DIR}/${_sf_pair#*:}"
      mkdir -p "${_sf_dst}"
      # libscript-allow-raw-sync
      rsync -az -e "ssh ${_sf_ssh_opts}" "${_sf_target}:${_sf_src}/" "${_sf_dst}/" >> "${_sf_audit}" 2>&1 || true
    done
    return 0
  fi

  if [ "${_sf_mode}" = 'tpu-vm' ] && [ -x "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" ]; then
    GCP_PROJECT_ID="${ER_PROJECT}" TPU_ZONE="${ER_ZONE}" \
      "${LIBSCRIPT_ROOT_DIR}/infrastructure/providers/gcp-tpu-vm/cli.sh" scp-from "${ER_INSTANCE}" "${ER_INSTANCE}:${ER_REMOTE_ROOT}/results/*" "${ER_HOST_LOG_DIR}/results" --recurse --worker="${ER_WORKER}" >> "${_sf_audit}" 2>&1 || true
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
if [ ! -L '${ER_REMOTE_ROOT}/libtpu-rs/target' ]; then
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

# ## er_remote_rust_bootstrap_snippet
# Emits a POSIX snippet that ensures `cargo` and `rustc` exist inside `${ER_REMOTE_ROOT}` (via synced `libscript.sh` when needed) without touching the boot disk.
er_remote_rust_bootstrap_snippet() {
  printf '%s\n' "if ! command -v cargo >/dev/null 2>&1; then
  export CARGO_HOME='${ER_REMOTE_ROOT}/cargo_home'
  export RUSTUP_HOME='${ER_REMOTE_ROOT}/rustup_home'
  export LIBSCRIPT_HOME='${ER_REMOTE_ROOT}/.libscript'
  export LIBSCRIPT_CACHE_DIR='${ER_REMOTE_ROOT}/libscript_cache'
  mkdir -p \"\${CARGO_HOME}\" \"\${RUSTUP_HOME}\" \"\${LIBSCRIPT_HOME}\" \"\${LIBSCRIPT_CACHE_DIR}\"
  if [ -x '${ER_REMOTE_ROOT}/libscript/libscript.sh' ]; then
    '${ER_REMOTE_ROOT}/libscript/libscript.sh' install rust latest
  fi
  export PATH=\"\${CARGO_HOME}/bin:\${LIBSCRIPT_HOME:-/tmp/.libscript}/rust/default/bin:\${PATH}\"
fi"
}

# ## er_action_build_remote
# Idempotently compiles the `libtpu-rs` workspace (`--release`) and Python wheel in `${ER_REMOTE_ROOT}/target` with continuous log `rsync`.
er_action_build_remote() {
  _br_boot=$(er_remote_rust_bootstrap_snippet)
  _br_cmd="${_br_boot}
export CARGO_PROFILE_RELEASE_OPT_LEVEL='3'
export CARGO_PROFILE_RELEASE_LTO='thin'
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS='1'
cargo build --release --workspace
mkdir -p '${ER_REMOTE_ROOT}/results/artifacts'
if [ -f '${ER_REMOTE_ROOT}/target/release/libtpu.so' ]; then
  rm -f '${ER_REMOTE_ROOT}/target/release/libtpu_c_api.so'
  ln -sf '${ER_REMOTE_ROOT}/target/release/libtpu.so' '${ER_REMOTE_ROOT}/target/release/libtpu_c_api.so'
fi
if [ -f '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' ]; then
  rm -f '${ER_REMOTE_ROOT}/target/release/libtpu_c_api.dylib'
  ln -sf '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' '${ER_REMOTE_ROOT}/target/release/libtpu_c_api.dylib'
fi
for _so in '${ER_REMOTE_ROOT}/target/release/libtpu.so' '${ER_REMOTE_ROOT}/target/release/libtpu_c_api.so' '${ER_REMOTE_ROOT}/target/release/libtpu.dylib' '${ER_REMOTE_ROOT}/target/release/libtpu_c_api.dylib'; do
  if [ -f \"\${_so}\" ]; then
    cp -f \"\${_so}\" '${ER_REMOTE_ROOT}/results/artifacts/'
  fi
done
if command -v python3 >/dev/null 2>&1; then
  python3 -m pip wheel --no-deps --wheel-dir '${ER_REMOTE_ROOT}/results/artifacts' . 2>/dev/null || true
fi"
  er_exec_logged 'build_remote' "${_br_cmd}"
}

# ## er_action_test_remote
# Runs Rust workspace tests, ABI/proto verification, differential oracle, and Python/JAX hardware tests on the remote TPU VM with continuous `rsync` log capture.
er_action_test_remote() {
  _tr_boot=$(er_remote_rust_bootstrap_snippet)
  _tr_cmd="${_tr_boot}
cargo test --workspace
if command -v python3 >/dev/null 2>&1; then
  python3 scripts/pre_commit.py abi --json-out '${ER_REMOTE_ROOT}/results/e1_abi_parity_live.json'
  python3 scripts/pre_commit.py proto-sync
  if [ -f '${ER_REMOTE_ROOT}/target/release/libtpu.so' ]; then
    python3 scripts/differential_oracle.py --corpus-count 64 --library '${ER_REMOTE_ROOT}/target/release/libtpu.so' > '${ER_REMOTE_ROOT}/results/differential_rs.json'
  fi
  _og_so=\$(find /usr /lib /opt \"\${HOME:-/root}\" -name 'libtpu.so' -not -path '${ER_REMOTE_ROOT}/*' 2>/dev/null | head -n 1 || true)
  if [ -n \"\${_og_so}\" ] && [ -f \"\${_og_so}\" ]; then
    python3 scripts/differential_oracle.py --corpus-count 64 --library \"\${_og_so}\" > '${ER_REMOTE_ROOT}/results/differential_og.json' || true
  fi
  if python3 -m pytest --version >/dev/null 2>&1; then
    PYTHONPATH=python python3 -m pytest python/tests/ -q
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
# Parses top-level subcommands (`provision`, `deprovision`, `status`, etc.), positional arguments, and flags, then dispatches execution.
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
  ER_WARMUP="${LIBTPU_RS_WARMUP:-}"
  ER_TRIALS="${LIBTPU_RS_TRIALS:-}"
  ER_SKIP_SYNC_TO='0'
  ER_SYNC_LIBSCRIPT="${LIBTPU_EXP_SYNC_LIBSCRIPT:-0}"
  ER_DRY_RUN="${LIBTPU_RS_DRY_RUN:-0}"
  ER_LOCAL_MODE='0'
  ER_EXEC_CMD=''
  _pos_idx=0

  if [ "$#" -gt 0 ]; then
    case "$1" in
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
      wait-ready|sync-to|sync-from|probe-hw|exec|build-remote|test-remote|run-suites|watch-sync|all)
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
      --project=*|--project-id=*|--proj=*|--proj-id=*) ER_PROJECT="${1#*=}"; shift ;;
      --project|--project-id|--proj|--proj-id|-p) ER_PROJECT="$2"; shift 2 ;;
      --zone=*) ER_ZONE="${1#*=}"; shift ;;
      --zone|-z) ER_ZONE="$2"; shift 2 ;;
      --zones=*) ER_ZONES_CSV="${1#*=}"; shift ;;
      --zones) ER_ZONES_CSV="$2"; shift 2 ;;
      --vm-name=*|--vmname=*|--instance=*|--name=*|--tpu-name=*) ER_INSTANCE="${1#*=}"; shift ;;
      --vm-name|--vmname|--instance|--name|--tpu-name|-n) ER_INSTANCE="$2"; shift 2 ;;
      --size=*|--vm-size=*|--tpu-size=*) er_apply_size_spec "${1#*=}"; shift ;;
      --size|--vm-size|--tpu-size|-s) er_apply_size_spec "$2"; shift 2 ;;
      --machine-type=*) ER_MACHINE_TYPE="${1#*=}"; ER_SIZE_SPEC="${ER_MACHINE_TYPE}"; shift ;;
      --machine-type) ER_MACHINE_TYPE="$2"; ER_SIZE_SPEC="${ER_MACHINE_TYPE}"; shift 2 ;;
      --accelerator-type=*) ER_ACCELERATOR_TYPE="${1#*=}"; shift ;;
      --accelerator-type) ER_ACCELERATOR_TYPE="$2"; shift 2 ;;
      --disk-size=*|--boot-disk-size=*) ER_BOOT_DISK_SIZE=$(er_normalize_disk_size "${1#*=}"); shift ;;
      --disk-size|--boot-disk-size) ER_BOOT_DISK_SIZE=$(er_normalize_disk_size "$2"); shift 2 ;;
      --disk-type=*|--boot-disk-type=*) ER_BOOT_DISK_TYPE="${1#*=}"; shift ;;
      --disk-type|--boot-disk-type) ER_BOOT_DISK_TYPE="$2"; shift 2 ;;
      --data-disk-size=*) ER_DATA_DISK_SIZE="${1#*=}"; shift ;;
      --data-disk-size) ER_DATA_DISK_SIZE="$2"; shift 2 ;;
      --data-disk-type=*) ER_DATA_DISK_TYPE="${1#*=}"; shift ;;
      --data-disk-type) ER_DATA_DISK_TYPE="$2"; shift 2 ;;
      --provisioning-model=*|--scheduling-type=*) ER_PROVISIONING_MODEL="${1#*=}"; shift ;;
      --provisioning-model|--scheduling-type) ER_PROVISIONING_MODEL="$2"; shift 2 ;;
      --flex-start) ER_PROVISIONING_MODEL='FLEX_START'; shift ;;
      --spot) ER_PROVISIONING_MODEL='SPOT'; shift ;;
      --preemptible) ER_PROVISIONING_MODEL='PREEMPTIBLE'; shift ;;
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
      --runtime-version=*|--tpu-version=*) ER_RUNTIME_VERSION="${1#*=}"; shift ;;
      --runtime-version|--tpu-version) ER_RUNTIME_VERSION="$2"; shift 2 ;;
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
      --mode=*) ER_MODE="${1#*=}"; shift ;;
      --mode) ER_MODE="$2"; shift 2 ;;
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
      --host-log-dir=*|--logs-dir=*) ER_HOST_LOG_DIR="${1#*=}"; shift ;;
      --host-log-dir|--logs-dir) ER_HOST_LOG_DIR="$2"; shift 2 ;;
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
      --warmup=*) ER_WARMUP="${1#*=}"; shift ;;
      --warmup) ER_WARMUP="$2"; shift 2 ;;
      --trials=*) ER_TRIALS="${1#*=}"; shift ;;
      --trials) ER_TRIALS="$2"; shift 2 ;;
      --with-libscript) ER_SYNC_LIBSCRIPT='1'; shift ;;
      --no-sync-to) ER_SKIP_SYNC_TO='1'; shift ;;
      --dry-run) ER_DRY_RUN='1'; shift ;;
      --local) ER_LOCAL_MODE='1'; ER_MODE='local'; shift ;;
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
          1) ER_PROJECT="$1" ;;
          2) ER_ZONE="$1" ;;
          3) ER_INSTANCE="$1" ;;
          4) er_apply_size_spec "$1" ;;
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

  case "${ER_ACTION}" in
    provision)
      subcommand_provision
      ;;
    deprovision)
      subcommand_deprovision
      ;;
    status)
      subcommand_status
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
    run-suites)
      ER_SYNC_LIBSCRIPT='1'
      er_action_run_suites
      ;;
    watch-sync)
      er_action_watch_sync
      ;;
    all)
      ER_SYNC_LIBSCRIPT='1'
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
