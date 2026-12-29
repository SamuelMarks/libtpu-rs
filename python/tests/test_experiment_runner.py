"""Unit and integration tests for `scripts/experiment_runner.{sh,cmd}`."""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_SH = REPO_ROOT / "scripts" / "experiment_runner.sh"
RUNNER_CMD = REPO_ROOT / "scripts" / "experiment_runner.cmd"
README_MD = REPO_ROOT / "README.md"


def _run_runner(
    args: list[str],
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Executes `scripts/experiment_runner.sh` in an isolated subprocess environment.

    Args:
        args: Command-line arguments forwarded to `experiment_runner.sh`.
        env_overrides: Optional environment variable overrides.

    Returns:
        Completed subprocess result with captured UTF-8 `stdout` and `stderr`.
    """
    env = dict(os.environ)
    env.pop("STACK", None)
    env.pop("SCRIPT_NAME", None)
    if env_overrides is not None:
        env.update(env_overrides)
    return subprocess.run(
        ["/bin/sh", str(RUNNER_SH), *args],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_libscript_standards_windows_parity_and_readme_docs() -> None:
    """Verifies POSIX/Batch standards, 100% function/label docblocks, and `README.md` docs."""
    assert RUNNER_SH.is_file()
    assert RUNNER_CMD.is_file()
    assert README_MD.is_file()

    sh_text = RUNNER_SH.read_text(encoding="utf-8")
    cmd_text = RUNNER_CMD.read_text(encoding="utf-8")
    readme_text = README_MD.read_text(encoding="utf-8")

    for required_doc_token in (
        "scripts/experiment_runner.sh",
        "scripts/experiment_runner.cmd",
        "google-cloud-sdk",
        "./scripts/experiment_runner.sh provision",
        "./scripts/experiment_runner.sh status",
        "./scripts/experiment_runner.sh deprovision",
    ):
        assert required_doc_token in readme_text

    assert sh_text.startswith("#!/bin/sh\n")
    assert "\r" not in sh_text
    assert "# ## Overview" in sh_text
    assert "# ## Usage" in sh_text
    assert "<provision|deprovision|status|" in sh_text
    assert "install google-cloud-sdk" in sh_text
    assert "set -feu" in sh_text
    assert "THIS_FILE=" in sh_text
    assert "export STACK=" in sh_text
    assert "LIBSCRIPT_ROOT_DIR" in sh_text
    assert "git push" not in sh_text
    assert "cargo build --release -p libtpu-c-api --lib" in sh_text
    assert "cargo build --release -p libtpu-py --lib" in sh_text
    assert re.search(r"(^|[;&|\s])eval\s+", sh_text, flags=re.MULTILINE) is None

    sh_lines = sh_text.splitlines()
    func_count = 0
    for idx, line in enumerate(sh_lines):
        match = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\(\)\s*\{", line)
        if match is not None:
            func_count += 1
            fn_name = match.group(1)
            window = "\n".join(sh_lines[max(0, idx - 4) : idx])
            assert f"# ## {fn_name}" in window
    assert func_count >= 20

    assert cmd_text.startswith("@echo off\n")
    assert ":: ## Overview" in cmd_text
    assert ":: ## Usage" in cmd_text
    assert "<provision|deprovision|status|" in cmd_text
    assert "install google-cloud-sdk" in cmd_text
    assert "setlocal EnableDelayedExpansion" in cmd_text
    cmd_lines = cmd_text.splitlines()
    label_count = 0
    for idx, line in enumerate(cmd_lines):
        label_match = re.match(r"^:([a-zA-Z_][a-zA-Z0-9_]*)\s*$", line)
        if label_match is not None:
            label_count += 1
            lbl = label_match.group(1)
            window = "\n".join(cmd_lines[max(0, idx - 4) : idx])
            assert f":: ## {lbl}" in window
    assert label_count >= 9


def test_recursion_guard_and_cli_validation(tmp_path: Path) -> None:
    """Verifies `STACK` recursion guard, `--help`, unknown flags, and positional bounds.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    guarded = _run_runner(
        ["status"],
        env_overrides={"STACK": f":{RUNNER_SH}:"},
    )
    assert guarded.returncode == 0
    assert "[STOP]" in guarded.stderr

    for help_flag in ("--help", "-h", "/?", "-?"):
        help_res = _run_runner([help_flag])
        assert help_res.returncode == 0
        assert "experiment_runner.sh <subcommand>" in help_res.stdout
        assert "provision" in help_res.stdout
        assert "deprovision" in help_res.stdout
        assert "status" in help_res.stdout

    sub_help = _run_runner(["status", "--help"])
    assert sub_help.returncode == 0
    assert "Target & Sizing Options" in sub_help.stdout

    unknown = _run_runner(["status", "--bogus-flag"])
    assert unknown.returncode == 2
    assert "Unknown option" in unknown.stderr

    too_many_pos = _run_runner(
        ["status", "p1", "z1", "vm1", "4t", "50", "extra6", "--dry-run"],
    )
    assert too_many_pos.returncode == 2
    assert "Unexpected positional argument" in too_many_pos.stderr

    empty_exec = _run_runner(
        ["exec", "--dry-run", f"--host-log-dir={tmp_path / 'logs'}"],
    )
    assert empty_exec.returncode == 2
    assert "requires a command" in empty_exec.stderr


def test_parameterized_positional_and_named_sizing(tmp_path: Path) -> None:
    """Verifies positional (`proj_id zone vm_name size disk_size`), `--short`, and `--json` status.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    host_logs = tmp_path / "pos_logs"
    human_res = _run_runner(
        [
            "status",
            "proj-alpha",
            "europe-west4-a",
            "custom-tpu-vm",
            "8t",
            "80",
            "--dry-run",
            f"--host-log-dir={host_logs}",
        ],
    )
    assert human_res.returncode == 0
    assert "VM Status: DRY_RUN" in human_res.stdout
    assert "Instance:  custom-tpu-vm (project=proj-alpha, zone=europe-west4-a" in human_res.stdout

    short_res = _run_runner(
        [
            "status",
            "proj-alpha",
            "europe-west4-a",
            "custom-tpu-vm",
            "8t",
            "--short",
            "--dry-run",
            f"--host-log-dir={host_logs}",
        ],
    )
    assert short_res.returncode == 0
    assert short_res.stdout.strip() == "DRY_RUN"

    pos_res = _run_runner(
        [
            "status",
            "proj-alpha",
            "europe-west4-a",
            "custom-tpu-vm",
            "8t",
            "80",
            "--json",
            "--dry-run",
            f"--host-log-dir={host_logs}",
        ],
    )
    assert pos_res.returncode == 0
    pos_json = json.loads(pos_res.stdout)
    assert pos_json["project"] == "proj-alpha"
    assert pos_json["zone"] == "europe-west4-a"
    assert pos_json["instance"] == "custom-tpu-vm"
    assert pos_json["machine_type"] == "ct6e-standard-8t"
    assert pos_json["accelerator"] == "v6e-8"
    assert pos_json["boot_disk_size"] == "80GB"

    size_cases = [
        ("1t", "ct6e-standard-1t", "v6e-1"),
        ("v6e-4", "ct6e-standard-4t", "v6e-4"),
        ("v5litepod-4", "ct5lp-hightpu-4t", "v5litepod-4"),
        ("v5e-8", "ct5lp-hightpu-8t", "v5litepod-8"),
        ("v5p-8", "ct5p-hightpu-4t", "v5p-8"),
        ("v4-8", "ct4p-hightpu-4t", "v4-8"),
    ]
    for idx, (size_in, exp_mtype, exp_accel) in enumerate(size_cases):
        res = _run_runner(
            [
                "status",
                "--format=json",
                "-p",
                f"proj-{idx}",
                "-z",
                "us-central2-b",
                "-n",
                f"vm-{idx}",
                "-s",
                size_in,
                "--disk-size=100GB",
                "--spot",
                "--max-run-duration=7200",
                "--dry-run",
                f"--host-log-dir={tmp_path / f'logs_{idx}'}",
            ],
        )
        assert res.returncode == 0
        parsed = json.loads(res.stdout)
        assert parsed["project"] == f"proj-{idx}"
        assert parsed["zone"] == "us-central2-b"
        assert parsed["instance"] == f"vm-{idx}"
        assert parsed["machine_type"] == exp_mtype
        assert parsed["accelerator"] == exp_accel
        assert parsed["boot_disk_size"] == "100GB"
        assert parsed["provisioning_model"] == "SPOT"
        assert parsed["max_run_duration"] == "7200s"


def test_dry_run_all_lifecycle_actions(tmp_path: Path) -> None:
    """Verifies `--dry-run` across all lifecycle subcommands and host log manifest generation.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    host_logs = tmp_path / "host_logs"
    all_res = _run_runner(
        [
            "all",
            "--dry-run",
            "--project-id=multiml",
            "--zone=us-east5-a",
            "--zones=us-east5-a,us-east5-b",
            "--vm-name=tpu-v6e-vm",
            "--size=ct6e-standard-4t",
            "--boot-disk-size=60",
            "--boot-disk-type=pd-balanced",
            "--data-disk-size=200",
            "--data-disk-type=pd-balanced",
            "--provisioning-model=FLEX_START",
            "--request-valid-for=2h",
            "--ttl=4h",
            "--termination-action=DELETE",
            "--image-project=ubuntu-os-accelerator-images",
            "--image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e",
            "--runtime-version=v2-alpha-tpuv6e",
            "--network=default",
            "--subnetwork=default",
            "--service-account=tpu@example.iam.gserviceaccount.com",
            "--scopes=cloud-platform",
            "--internal-ip",
            "--ssh-user=ubuntu",
            "--ssh-port=2222",
            "--worker=0",
            f"--host-log-dir={host_logs}",
            "--remote-root=/dev/shm/exp_test",
            "--sync-interval=3",
            "--poll-interval=2",
            "--timeout=30",
            "--subsuites=E0,E1",
            "--warmup=5",
            "--trials=25",
        ],
    )
    assert all_res.returncode == 0

    prov_res = _run_runner(
        [
            "provision",
            "--dry-run",
            "--project-id=my-proj",
            "--zones=us-east5-a,us-east5-b",
            "--vmname=my-tpu",
            "--vm-size=1t",
            "--disk-size=40GB",
            f"--host-log-dir={host_logs}",
        ],
    )
    assert prov_res.returncode == 0
    assert "project=my-proj" in prov_res.stdout
    assert "machine=ct6e-standard-1t" in prov_res.stdout
    assert "disk=40GB" in prov_res.stdout
    assert "VM Status: DRY_RUN" in prov_res.stdout

    deprov_res = _run_runner(
        ["deprovision", "--dry-run", f"--host-log-dir={host_logs}"],
    )
    assert deprov_res.returncode == 0
    assert "VM Status: DRY_RUN" in deprov_res.stdout

    watch_res = _run_runner(
        ["watch-sync", "--dry-run", f"--host-log-dir={host_logs}"],
    )
    assert watch_res.returncode == 0
    hib_res = _run_runner(
        [
            "capture-hib-trace",
            "--dry-run",
            "--size=v4-8",
            f"--host-log-dir={host_logs}",
        ],
    )
    assert hib_res.returncode == 0
    assert (host_logs / "status" / "sync_from.log").is_file()
    meta_files = list((host_logs / "streams").glob("*.meta.json"))
    assert len(meta_files) >= 4


def test_local_loopback_rsync_and_idempotent_reruns(tmp_path: Path) -> None:
    """Verifies real `rsync` to/from, dual `stdout`/`stderr` capture, and re-entrant idempotency.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    mini_repo = tmp_path / "mini_repo"
    (mini_repo / "scripts").mkdir(parents=True)
    (mini_repo / "Cargo.toml").write_text("[package]\nname = 'mini'\n", encoding="utf-8")
    remote_root = tmp_path / "remote_shm"
    host_logs = tmp_path / "host_logs"

    for run_idx in (1, 2):
        exec_res = _run_runner(
            [
                "exec",
                "--local",
                f"--repo-dir={mini_repo}",
                f"--remote-root={remote_root}",
                f"--host-log-dir={host_logs}",
                "--sync-interval=1",
                "--",
                (
                    f"printf 'hello-stdout-{run_idx}\\n' && "
                    f"printf 'hello-stderr-{run_idx}\\n' >&2 && "
                    f"printf '{{\"ok\":true}}\\n' > '{remote_root}/results/unit_result.json'"
                ),
            ],
        )
        assert exec_res.returncode == 0
        assert f"hello-stdout-{run_idx}" in exec_res.stdout
        assert f"hello-stderr-{run_idx}" in exec_res.stderr

    assert (remote_root / "libtpu-rs" / "Cargo.toml").is_file()
    assert (host_logs / "results" / "unit_result.json").is_file()
    assert (host_logs / "latest.stdout.log").read_text(encoding="utf-8").strip() == "hello-stdout-2"
    assert (host_logs / "latest.stderr.log").read_text(encoding="utf-8").strip() == "hello-stderr-2"

    fail_res = _run_runner(
        [
            "exec",
            "--local",
            "--no-sync-to",
            f"--repo-dir={mini_repo}",
            f"--remote-root={remote_root}",
            f"--host-log-dir={host_logs}",
            "printf 'boom-err\\n' >&2; exit 7",
        ],
    )
    assert fail_res.returncode == 7
    assert "boom-err" in fail_res.stderr


def test_auto_install_gcloud_via_libscript_when_missing(tmp_path: Path) -> None:
    """Verifies automatic idempotent `gcloud` installation via `libscript.sh` when not in `PATH`.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    # Build an isolated PATH containing POSIX utilities (`sh`, `awk`, `grep`, `cat`, `mkdir`, etc.)
    # while excluding `gcloud`.
    sys_bin = tmp_path / "sys_bin"
    sys_bin.mkdir(parents=True)
    for util in (
        "awk",
        "basename",
        "cat",
        "chmod",
        "cp",
        "date",
        "dirname",
        "grep",
        "head",
        "kill",
        "ln",
        "mkdir",
        "mkfifo",
        "mv",
        "printf",
        " pwd",
        "rm",
        "rsync",
        "sh",
        "sleep",
        "tail",
        "tee",
        "tr",
    ):
        u_name = util.strip()
        for cand_dir in ("/bin", "/usr/bin"):
            src_bin = Path(cand_dir) / u_name
            if src_bin.exists() and not (sys_bin / u_name).exists():
                (sys_bin / u_name).symlink_to(src_bin)

    fake_ls_root = tmp_path / "fake_libscript"
    fake_ls_root.mkdir(parents=True)
    fake_ls_home = tmp_path / "ls_home"
    install_log = tmp_path / "libscript_install_calls.txt"

    libscript_sh = fake_ls_root / "libscript.sh"
    libscript_sh.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        f"printf '%s\\n' \"$*\" >> '{install_log}'\n"
        'gcloud_bin="${LIBSCRIPT_HOME}/google-cloud-sdk/${3:-latest}/bin"\n'
        'mkdir -p "${gcloud_bin}"\n'
        "cat <<'EOF_GC' > \"${gcloud_bin}/gcloud\"\n"
        "#!/bin/sh\n"
        'case "$*" in\n'
        "  *'instances describe'*)\n"
        "    printf 'PENDING||ct6e-standard-4t|ct6e\\n'\n"
        "    ;;\n"
        "  *'operations list'*)\n"
        "    printf 'insert|RUNNING|\\n'\n"
        "    ;;\n"
        "  *)\n"
        "    exit 0\n"
        "    ;;\n"
        "esac\n"
        "EOF_GC\n"
        'chmod +x "${gcloud_bin}/gcloud"\n',
        encoding="utf-8",
    )
    libscript_sh.chmod(libscript_sh.stat().st_mode | stat.S_IXUSR)

    env_no_gcloud = {
        "PATH": str(sys_bin),
        "HOME": str(tmp_path),
        "LIBSCRIPT_ROOT_DIR": str(fake_ls_root),
        "LIBSCRIPT_HOME": str(fake_ls_home),
    }

    # First run: gcloud is absent -> installs google-cloud-sdk via libscript.sh and reports PENDING
    first = _run_runner(
        ["status", f"--host-log-dir={tmp_path / 'logs1'}"],
        env_overrides=env_no_gcloud,
    )
    assert first.returncode == 0
    assert "VM Status: PENDING" in first.stdout
    calls_after_first = install_log.read_text(encoding="utf-8").splitlines()
    assert calls_after_first == ["install google-cloud-sdk latest"]

    # Second run: idempotently discovers cached ${LIBSCRIPT_HOME}/google-cloud-sdk/latest/bin/gcloud
    second = _run_runner(
        ["status", f"--host-log-dir={tmp_path / 'logs2'}"],
        env_overrides=env_no_gcloud,
    )
    assert second.returncode == 0
    assert "VM Status: PENDING" in second.stdout
    calls_after_second = install_log.read_text(encoding="utf-8").splitlines()
    assert calls_after_second == ["install google-cloud-sdk latest"]

    # Missing both gcloud and libscript.sh -> exits 1 cleanly
    empty_ls_root = tmp_path / "empty_ls"
    empty_ls_root.mkdir(parents=True)
    missing_res = _run_runner(
        ["provision", f"--host-log-dir={tmp_path / 'logs_missing'}"],
        env_overrides={
            "PATH": str(sys_bin),
            "HOME": str(tmp_path),
            "LIBSCRIPT_ROOT_DIR": str(empty_ls_root),
            "LIBSCRIPT_HOME": str(tmp_path / "empty_ls_home"),
        },
    )
    assert missing_res.returncode == 1
    assert "gcloud CLI not found" in missing_res.stderr


def test_idempotent_provision_status_deprovision_and_wait(tmp_path: Path) -> None:
    """Verifies two-pass idempotent `provision` (including `STOPPED` restart) and `deprovision`.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    bin_dir = tmp_path / "mock_bin"
    bin_dir.mkdir(parents=True)
    state_file = tmp_path / "vm_state.txt"
    state_file.write_text("0\n", encoding="utf-8")
    create_log = tmp_path / "gcloud_create_args.txt"
    start_log = tmp_path / "gcloud_start_args.txt"
    delete_log = tmp_path / "gcloud_delete_args.txt"

    gcloud_mock = bin_dir / "gcloud"
    gcloud_mock.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        f"STATE_FILE='{state_file}'\n"
        f"CREATE_LOG='{create_log}'\n"
        f"START_LOG='{start_log}'\n"
        f"DELETE_LOG='{delete_log}'\n"
        'case "$*" in\n'
        "  *'instances create'*)\n"
        '    printf \'%s\\n\' "$*" >> "${CREATE_LOG}"\n'
        "    printf '1\\n' > \"${STATE_FILE}\"\n"
        "    exit 0\n"
        "    ;;\n"
        "  *'instances start'*)\n"
        '    printf \'%s\\n\' "$*" >> "${START_LOG}"\n'
        "    printf '3\\n' > \"${STATE_FILE}\"\n"
        "    exit 0\n"
        "    ;;\n"
        "  *'instances delete'*)\n"
        '    printf \'%s\\n\' "$*" >> "${DELETE_LOG}"\n'
        "    printf '0\\n' > \"${STATE_FILE}\"\n"
        "    exit 0\n"
        "    ;;\n"
        "  *'instances describe'*)\n"
        '    cnt=$(cat "${STATE_FILE}")\n'
        '    if [ "${cnt}" -eq 0 ]; then\n'
        "      printf 'ERROR: resource was not found (404)\\n' >&2\n"
        "      exit 1\n"
        "    elif [ \"${cnt}\" = 'STOPPED' ]; then\n"
        "      printf 'STOPPED||ct6e-standard-1t|ct6e\\n'\n"
        '    elif [ "${cnt}" -lt 3 ]; then\n'
        "      next=$((cnt + 1))\n"
        '      printf \'%s\\n\' "${next}" > "${STATE_FILE}"\n'
        "      printf 'PENDING||ct6e-standard-1t|ct6e\\n'\n"
        "    else\n"
        "      printf 'RUNNING|203.0.113.10|ct6e-standard-1t|ct6e\\n'\n"
        "    fi\n"
        "    ;;\n"
        "  *'operations list'*)\n"
        "    printf 'insert|RUNNING|\\n'\n"
        "    exit 0\n"
        "    ;;\n"
        "  *)\n"
        "    exit 0\n"
        "    ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    gcloud_mock.chmod(gcloud_mock.stat().st_mode | stat.S_IXUSR)

    ssh_mock = bin_dir / "ssh"
    ssh_mock.write_text("#!/bin/sh\nprintf 'SSH_READY\\n'\nexit 0\n", encoding="utf-8")
    ssh_mock.chmod(ssh_mock.stat().st_mode | stat.S_IXUSR)

    host_logs = tmp_path / "gce_logs"
    env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
        "HOME": str(tmp_path),
    }

    # First provision creates the instance
    prov1 = _run_runner(
        [
            "provision",
            "custom-proj",
            "us-east5-b",
            "custom-v6e",
            "1t",
            "75",
            "--mode=gce-instance",
            f"--host-log-dir={host_logs}",
        ],
        env_overrides=env,
    )
    assert prov1.returncode == 0
    assert "VM Status: PENDING" in prov1.stdout
    assert len(create_log.read_text(encoding="utf-8").splitlines()) == 1

    # Second provision across --zones=us-east5-a,us-east5-b is idempotent (0 extra creates!)
    prov2 = _run_runner(
        [
            "provision",
            "--project-id=custom-proj",
            "--zones=us-east5-a,us-east5-b",
            "--vm-name=custom-v6e",
            "--size=1t",
            "--mode=gce-instance",
            f"--host-log-dir={host_logs}",
        ],
        env_overrides=env,
    )
    assert prov2.returncode == 0
    assert "[IDEMPOTENT]" in prov2.stderr
    assert len(create_log.read_text(encoding="utf-8").splitlines()) == 1

    # Stopped instance is started idempotently rather than recreated
    state_file.write_text("STOPPED\n", encoding="utf-8")
    prov_stopped = _run_runner(
        [
            "provision",
            "custom-proj",
            "us-east5-b",
            "custom-v6e",
            "1t",
            "--mode=gce-instance",
            f"--host-log-dir={host_logs}",
        ],
        env_overrides=env,
    )
    assert prov_stopped.returncode == 0
    assert len(start_log.read_text(encoding="utf-8").splitlines()) == 1
    assert len(create_log.read_text(encoding="utf-8").splitlines()) == 1

    ready = _run_runner(
        [
            "wait-ready",
            "custom-proj",
            "us-east5-b",
            "custom-v6e",
            "1t",
            "--mode=gce-instance",
            "--poll-interval=0",
            "--timeout=5",
            f"--host-log-dir={host_logs}",
        ],
        env_overrides=env,
    )
    assert ready.returncode == 0

    # First deprovision deletes; second deprovision is idempotent (0 extra deletes!)
    deprov1 = _run_runner(
        [
            "deprovision",
            "custom-proj",
            "us-east5-b",
            "custom-v6e",
            "--mode=gce-instance",
            f"--host-log-dir={host_logs}",
        ],
        env_overrides=env,
    )
    assert deprov1.returncode == 0
    assert "VM Status: NOT_FOUND" in deprov1.stdout
    assert len(delete_log.read_text(encoding="utf-8").splitlines()) == 1

    deprov2 = _run_runner(
        [
            "deprovision",
            "custom-proj",
            "us-east5-b",
            "custom-v6e",
            "--mode=gce-instance",
            f"--host-log-dir={host_logs}",
        ],
        env_overrides=env,
    )
    assert deprov2.returncode == 0
    assert "[IDEMPOTENT]" in deprov2.stderr
    assert len(delete_log.read_text(encoding="utf-8").splitlines()) == 1


def test_tpu_vm_auto_discover_ready_state_and_target_persistence(tmp_path: Path) -> None:
    """Verifies TFRC/GDE `discover`, `tpu-vm` fallback, `READY` state, and `deprovision`.

    Args:
        tmp_path: Isolated pytest temporary directory.
    """
    fake_bin = tmp_path / "fake_tpu_bin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    state_dir = tmp_path / "tpu_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    log_dir = tmp_path / "tpu_logs"

    gcloud_mock = fake_bin / "gcloud"
    gcloud_mock.write_text(
        "#!/bin/sh\n"
        f'STATE_DIR="{state_dir}"\n'
        'case "$*" in\n'
        "  *'alpha services quota list'*)\n"
        "    cat <<'EOF'\n"
        '[{"metric":"tpu.googleapis.com/tpu-v6e-preemptible",'
        '"consumerQuotaLimits":[{"quotaBuckets":['
        '{"effectiveLimit":"64","dimensions":{"zone":"us-east1-d"}}]}]},'
        '{"metric":"tpu.googleapis.com/tpu-v4s-pod",'
        '"consumerQuotaLimits":[{"quotaBuckets":['
        '{"effectiveLimit":"64","dimensions":{"zone":"us-central2-b"}}]}]}]\n'
        "EOF\n"
        "    ;;\n"
        "  *'compute regions list'*)\n"
        "    printf '[]\\n'\n"
        "    ;;\n"
        "  *'auth print-access-token'*)\n"
        "    exit 1\n"
        "    ;;\n"
        "  *'tpus tpu-vm create'*'us-east1-d'*)\n"
        "    printf 'ERROR: RESOURCE_EXHAUSTED: no more capacity in us-east1-d\\n' >&2\n"
        "    exit 1\n"
        "    ;;\n"
        "  *'tpus tpu-vm create'*'us-central2-b'*)\n"
        "    printf 'READY\\n' > \"${STATE_DIR}/us-central2-b.state\"\n"
        "    exit 0\n"
        "    ;;\n"
        "  *'tpus tpu-vm describe'*'us-central2-b'*)\n"
        '    if [ -f "${STATE_DIR}/us-central2-b.state" ]; then\n'
        "      printf 'READY|35.186.106.146|tpu-ubuntu2204-base|"
        "projects/multiml/locations/us-central2-b/acceleratorTypes/v4-8\\n'\n"
        "      exit 0\n"
        "    fi\n"
        "    printf 'NOT_FOUND\\n' >&2\n"
        "    exit 1\n"
        "    ;;\n"
        "  *'tpus tpu-vm describe'*)\n"
        "    printf 'NOT_FOUND\\n' >&2\n"
        "    exit 1\n"
        "    ;;\n"
        "  *'instances describe'*)\n"
        "    printf 'NOT_FOUND\\n' >&2\n"
        "    exit 1\n"
        "    ;;\n"
        "  *'tpus queued-resources describe'*)\n"
        "    exit 1\n"
        "    ;;\n"
        "  *'tpus tpu-vm ssh'*)\n"
        "    printf 'REMOTE_USER=tpu_researcher\\nSSH_READY\\n'\n"
        "    exit 0\n"
        "    ;;\n"
        "  *'tpus tpu-vm delete'*'us-central2-b'*)\n"
        '    rm -f "${STATE_DIR}/us-central2-b.state"\n'
        "    exit 0\n"
        "    ;;\n"
        "  *)\n"
        "    exit 0\n"
        "    ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    gcloud_mock.chmod(0o755)

    ssh_mock = fake_bin / "ssh"
    ssh_mock.write_text("#!/bin/sh\nexit 255\n", encoding="utf-8")
    ssh_mock.chmod(0o755)

    env = {
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "HOME": str(tmp_path),
    }

    r_disc = _run_runner(
        ["discover", "--project-id=multiml", "--json", f"--host-log-dir={log_dir}"],
        env_overrides=env,
    )
    assert r_disc.returncode == 0, r_disc.stderr
    disc_payload = json.loads(r_disc.stdout)
    assert disc_payload["project"] == "multiml"
    zones_found = [c["zone"] for c in disc_payload["candidates"]]
    assert "us-east1-d" in zones_found
    assert "us-central2-b" in zones_found

    r_prov = _run_runner(
        ["provision", "--project-id=multiml", "--auto", f"--host-log-dir={log_dir}"],
        env_overrides=env,
    )
    assert r_prov.returncode == 0, r_prov.stderr
    assert "VM Status: READY" in r_prov.stdout
    assert "zone=us-central2-b" in r_prov.stdout
    assert "mode=tpu-vm" in r_prov.stdout
    assert "35.186.106.146" in r_prov.stdout
    assert (log_dir / "status" / "active_target.env").exists()

    r_stat = _run_runner(["status", "--json", f"--host-log-dir={log_dir}"], env_overrides=env)
    assert r_stat.returncode == 0
    stat_json = json.loads(r_stat.stdout)
    assert stat_json["status"] == "READY"
    assert stat_json["zone"] == "us-central2-b"
    assert stat_json["backend_mode"] == "tpu-vm"
    assert stat_json["accelerator"] == "v4-8"

    r_wait = _run_runner(
        ["wait-ready", "--poll-interval=0", "--timeout=5", f"--host-log-dir={log_dir}"],
        env_overrides=env,
    )
    assert r_wait.returncode == 0, r_wait.stderr
    assert "user=tpu_researcher" in r_wait.stderr

    r_dep = _run_runner(["deprovision", f"--host-log-dir={log_dir}"], env_overrides=env)
    assert r_dep.returncode == 0, r_dep.stderr
    assert "VM Status: NOT_FOUND" in r_dep.stdout
    assert not (log_dir / "status" / "active_target.env").exists()


def test_default_provision_without_auto_and_stale_target_recovery(tmp_path: Path) -> None:
    """Verifies default `provision` (no `--auto`), stale target recovery, and valid zone matrices.

    Args:
        tmp_path: Isolated pytest temporary directory.
    """
    fake_bin = tmp_path / "fake_default_bin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    state_dir = tmp_path / "default_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    log_dir = tmp_path / "default_logs"

    gcloud_mock = fake_bin / "gcloud"
    gcloud_mock.write_text(
        "#!/bin/sh\n"
        f'STATE_DIR="{state_dir}"\n'
        'case "$*" in\n'
        "  *'alpha services quota list'*)\n"
        "    cat <<'EOF'\n"
        '[{"metric":"tpu.googleapis.com/tpu-v6e-preemptible",'
        '"consumerQuotaLimits":[{"quotaBuckets":['
        '{"effectiveLimit":"16"}]}]},'
        '{"metric":"tpu.googleapis.com/tpu-v4s-pod",'
        '"consumerQuotaLimits":[{"quotaBuckets":['
        '{"effectiveLimit":"64","dimensions":{"zone":"us-central2-b"}}]}]}]\n'
        "EOF\n"
        "    ;;\n"
        "  *'compute regions list'*)\n"
        "    cat <<'EOF'\n"
        '[{"name":"us-west4","quotas":[{"metric":"TPU_LITE_PODSLICE_V5","limit":16,"usage":0}]},'
        '{"name":"us-east5","quotas":[{"metric":"TPU_LITE_PODSLICE_V5","limit":16,"usage":0}]}]\n'
        "EOF\n"
        "    ;;\n"
        "  *'auth print-access-token'*)\n"
        "    exit 1\n"
        "    ;;\n"
        "  *'tpus tpu-vm create'*'us-central2-b'*)\n"
        '    if [ -f "${STATE_DIR}/block_c2b" ]; then\n'
        "      printf 'ERROR: RESOURCE_EXHAUSTED in us-central2-b\\n' >&2\n"
        "      exit 1\n"
        "    fi\n"
        "    printf 'READY\\n' > \"${STATE_DIR}/us-central2-b.state\"\n"
        "    exit 0\n"
        "    ;;\n"
        "  *'tpus tpu-vm create'*'europe-west4-a'*)\n"
        "    printf 'READY\\n' > \"${STATE_DIR}/europe-west4-a.state\"\n"
        "    exit 0\n"
        "    ;;\n"
        "  *'tpus tpu-vm create'*)\n"
        "    printf 'ERROR: RESOURCE_EXHAUSTED\\n' >&2\n"
        "    exit 1\n"
        "    ;;\n"
        "  *'tpus tpu-vm describe'*'us-central2-b'*)\n"
        '    if [ -f "${STATE_DIR}/us-central2-b.state" ]; then\n'
        '      st=$(cat "${STATE_DIR}/us-central2-b.state")\n'
        "      printf '%s|35.186.106.146|tpu-ubuntu2204-base|v4-8\\n' \"${st}\"\n"
        "      exit 0\n"
        "    fi\n"
        "    exit 1\n"
        "    ;;\n"
        "  *'tpus tpu-vm describe'*'europe-west4-a'*)\n"
        '    if [ -f "${STATE_DIR}/europe-west4-a.state" ]; then\n'
        "      printf 'READY|34.90.10.20|v2-alpha-tpuv6e|v6e-4\\n'\n"
        "      exit 0\n"
        "    fi\n"
        "    exit 1\n"
        "    ;;\n"
        "  *'tpus tpu-vm describe'*|*'instances describe'*|*'tpus queued-resources describe'*)\n"
        "    exit 1\n"
        "    ;;\n"
        "  *'tpus tpu-vm delete'*'us-central2-b'*)\n"
        '    rm -f "${STATE_DIR}/us-central2-b.state"\n'
        "    exit 0\n"
        "    ;;\n"
        "  *)\n"
        "    exit 0\n"
        "    ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    gcloud_mock.chmod(0o755)

    env = {
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "HOME": str(tmp_path),
    }

    # 1. Verify valid zone matrices (no v6e in us-east5-c/us-central2-b/us-west4-a; no ct5lp in
    # us-east5).
    disc = _run_runner(
        ["discover", "multiml", "--json", f"--host-log-dir={log_dir}"],
        env_overrides=env,
    )
    assert disc.returncode == 0, disc.stderr
    cands = json.loads(disc.stdout)["candidates"]
    v6e_zones = {c["zone"] for c in cands if c["accelerator"].startswith("v6e-")}
    assert "us-east5-c" not in v6e_zones
    assert "us-central2-b" not in v6e_zones
    assert "us-west4-a" not in v6e_zones
    gce_v5_zones = {c["zone"] for c in cands if str(c["size"]).startswith("ct5lp-")}
    assert "us-west4-a" in gce_v5_zones
    assert "us-east5-a" not in gce_v5_zones

    # 2. Default `provision multiml` WITHOUT `--auto` auto-discovers TFRC v4-8 in us-central2-b!
    prov1 = _run_runner(
        ["provision", "multiml", f"--host-log-dir={log_dir}"],
        env_overrides=env,
    )
    assert prov1.returncode == 0, prov1.stderr
    assert "zone=us-central2-b" in prov1.stdout
    assert "VM Status: READY" in prov1.stdout

    # 3. Simulate preemption in us-central2-b + stockout there; `provision multiml` (still without
    # `--auto`!) automatically cleans up the stale target and fails over to europe-west4-a v6e-4!
    (state_dir / "us-central2-b.state").write_text("PREEMPTED\n", encoding="utf-8")
    (state_dir / "block_c2b").write_text("1\n", encoding="utf-8")
    prov2 = _run_runner(
        ["provision", "multiml", f"--host-log-dir={log_dir}"],
        env_overrides=env,
    )
    assert prov2.returncode == 0, prov2.stderr
    assert "zone=europe-west4-a" in prov2.stdout
    assert "accelerator=v6e-4" in prov2.stdout
    assert "VM Status: READY" in prov2.stdout


def test_phase7_diff_jax_and_wheel_bootstrap_parity(tmp_path: Path) -> None:
    """Verifies `diff-jax` CLI parity and `build-remote` `.venv` wheel bootstrap.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    sh_text = RUNNER_SH.read_text(encoding="utf-8")
    cmd_text = RUNNER_CMD.read_text(encoding="utf-8")

    # Phase 7.1: build-remote bootstraps .venv + maturin>=1.7,<2.0 without broken pip wheel fallback
    assert "maturin>=1.7,<2.0" in sh_text
    assert "pip wheel --no-deps --wheel-dir" not in sh_text

    # Phase 7.2: discover & diff-jax mirrored in both .sh and .cmd with :: docblocks
    assert "# ## er_action_diff_jax" in sh_text
    assert ":: ## subcommand_discover" in cmd_text
    assert ":: ## do_diff_jax" in cmd_text
    assert ":do_diff_jax" in cmd_text
    assert "scripts/live_jax_differential.py" in sh_text
    assert "scripts/live_jax_differential.py" in cmd_text

    help_res = _run_runner(["--help"])
    assert help_res.returncode == 0
    assert "diff-jax" in help_res.stdout
    assert "discover" in help_res.stdout

    dry_logs = tmp_path / "diff_jax_dry_logs"
    dry_res = _run_runner(
        [
            "diff-jax",
            "multiml",
            "us-central2-b",
            "tpu-v6e-vm",
            "--dry-run",
            f"--host-log-dir={dry_logs}",
        ]
    )
    assert dry_res.returncode == 0, dry_res.stderr
    diff_logs = list((dry_logs / "streams").glob("*_diff_jax.stdout.log"))
    assert len(diff_logs) == 1
    diff_stream = diff_logs[0].read_text(encoding="utf-8")
    assert "live_jax_differential.py" in diff_stream
    assert "jax_differential_report.json" in diff_stream

    build_res = _run_runner(
        [
            "build-remote",
            "multiml",
            "us-central2-b",
            "tpu-v6e-vm",
            "--dry-run",
            f"--host-log-dir={dry_logs}",
        ]
    )
    assert build_res.returncode == 0, build_res.stderr
    build_logs = list((dry_logs / "streams").glob("*_build_remote.stdout.log"))
    assert len(build_logs) == 1
    assert "maturin>=1.7,<2.0" in build_logs[0].read_text(encoding="utf-8")


def test_phase6_diff_matrix_multi_zone_multi_accelerator_parity(tmp_path: Path) -> None:
    """Verifies `diff-matrix` multi-zone/multi-accelerator lifecycle and `.sh`/`.cmd` parity.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    sh_text = RUNNER_SH.read_text(encoding="utf-8")
    cmd_text = RUNNER_CMD.read_text(encoding="utf-8")

    assert "# ## er_default_zone_for_size" in sh_text
    assert "# ## er_action_diff_matrix" in sh_text
    assert ":: ## default_zone_for_size" in cmd_text
    assert ":: ## do_diff_matrix" in cmd_text
    assert ":do_diff_matrix" in cmd_text
    assert "--include-llm-scale" in sh_text
    assert "--include-llm-scale" in cmd_text
    assert "git push" not in cmd_text

    matrix_logs = tmp_path / "matrix_logs"
    res = _run_runner(
        [
            "diff-matrix",
            "--project-id=multiml",
            "--vm-name=tpu-mat",
            "--matrix=v4-8,v5e-4,v5p-8,europe-west4-a:v6e-8",
            "--include-llm-scale",
            "--warm-runs=5",
            "--dry-run",
            f"--host-log-dir={matrix_logs}",
        ]
    )
    assert res.returncode == 0, res.stderr

    expected_targets = (
        ("tpu-mat-v4-8", "us-central2-b", "v4-8"),
        ("tpu-mat-v5e-4", "europe-west4-b", "v5litepod-4"),
        ("tpu-mat-v5p-8", "us-east5-a", "v5p-8"),
        ("tpu-mat-v6e-8", "europe-west4-a", "v6e-8"),
    )
    for vm_name, expected_zone, expected_accel in expected_targets:
        vm_dir = matrix_logs / vm_name
        assert (vm_dir / "results").is_dir()
        prov_log = (vm_dir / "status" / "provision.log").read_text(encoding="utf-8")
        assert f"zones={expected_zone}" in prov_log
        assert f"accel={expected_accel}" in prov_log
        deprov_log = (vm_dir / "status" / "deprovision.log").read_text(encoding="utf-8")
        assert vm_name in deprov_log
        diff_streams = list((vm_dir / "streams").glob("*_diff_jax.stdout.log"))
        assert len(diff_streams) == 1
        stream_txt = diff_streams[0].read_text(encoding="utf-8")
        assert "--warm-runs 5 --include-llm-scale" in stream_txt
        assert "jax_differential_report.json" in stream_txt
        assert "dispatch_provenance.json" in stream_txt
        assert "warm_gemm.log" in stream_txt
    for slug in ("v4-8", "v5e-4", "v5p-8", "v6e-8"):
        assert (matrix_logs / "diff-matrix" / slug).is_dir()

    # Also verify `--with-frameworks` + `--llm-hidden-dim=4096` dry-run matrix leg orchestration
    matrix_fw_logs = tmp_path / "matrix_fw_logs"
    res_fw = _run_runner(
        [
            "diff-matrix",
            "--project-id=multiml",
            "--vm-name=tpu-matfw",
            "--matrix=europe-west4-b:v5litepod-4",
            "--include-llm-scale",
            "--with-frameworks",
            "--llm-hidden-dim=4096",
            "--warm-runs=3",
            "--dry-run",
            f"--host-log-dir={matrix_fw_logs}",
        ]
    )
    assert res_fw.returncode == 0, res_fw.stderr
    fw_vm_dir = matrix_fw_logs / "tpu-matfw-v5litepod-4"
    assert (matrix_fw_logs / "diff-matrix" / "v5litepod-4").is_dir()
    df_streams = list((fw_vm_dir / "streams").glob("*_diff_frameworks.stdout.log"))
    assert len(df_streams) == 1
    df_stream_txt = df_streams[0].read_text(encoding="utf-8")
    assert "--llm-hidden-dim 4096" in df_stream_txt
    assert "framework_differential_llm_4096.json" in df_stream_txt
    assert "dispatch_provenance.json" in df_stream_txt
    assert "warm_gemm.log" in df_stream_txt


def test_0_0_54_setup_frameworks_run_examples_and_diff_frameworks_parity(tmp_path: Path) -> None:
    """Verifies `setup-frameworks-remote`, `run-examples`, and `diff-frameworks` parity (`0.0.55`).

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    sh_text = RUNNER_SH.read_text(encoding="utf-8")
    cmd_text = RUNNER_CMD.read_text(encoding="utf-8")

    for sh_doc in (
        "# ## er_action_setup_frameworks_remote",
        "# ## er_action_run_examples",
        "# ## er_action_diff_frameworks",
    ):
        assert sh_doc in sh_text

    for cmd_doc in (
        ":: ## do_setup_frameworks_remote",
        ":: ## do_run_examples",
        ":: ## do_diff_frameworks",
    ):
        assert cmd_doc in cmd_text

    help_res = _run_runner(["--help"])
    assert help_res.returncode == 0
    for subcmd in ("setup-frameworks-remote", "run-examples", "diff-frameworks"):
        assert subcmd in help_res.stdout

    fw_logs = tmp_path / "fw_0_0_54_logs"
    setup_res = _run_runner(
        [
            "setup-frameworks-remote",
            "multiml",
            "us-central2-b",
            "tpu-054-vm",
            "--dry-run",
            f"--host-log-dir={fw_logs}",
        ]
    )
    assert setup_res.returncode == 0, setup_res.stderr
    setup_streams = list((fw_logs / "streams").glob("*_setup_frameworks_remote.stdout.log"))
    assert len(setup_streams) == 1
    setup_txt = setup_streams[0].read_text(encoding="utf-8")
    assert "libtpu==0.0.55" in setup_txt
    assert "jax==0.12.2" in setup_txt
    assert "torch==2.15.0" in setup_txt
    assert "torch-tpu==0.3.0" in setup_txt
    assert "tensorflow==2.22.1" in setup_txt
    assert "git push" not in sh_text
    assert "git push" not in cmd_text

    ex_res = _run_runner(
        [
            "run-examples",
            "multiml",
            "us-central2-b",
            "tpu-054-vm",
            "--dry-run",
            f"--host-log-dir={fw_logs}",
        ]
    )
    assert ex_res.returncode == 0, ex_res.stderr
    ex_streams = list((fw_logs / "streams").glob("*_run_examples.stdout.log"))
    assert len(ex_streams) == 1
    ex_txt = ex_streams[0].read_text(encoding="utf-8")
    for showcase in (
        "examples/jax_tpu_showcase.py",
        "examples/tensorflow_tpu_showcase.py",
        "examples/torchtpu_showcase.py",
        "examples/multi_framework_dlpack_interop.py",
        "pjrt_v0120_showcase",
    ):
        assert showcase in ex_txt

    df_res = _run_runner(
        [
            "diff-frameworks",
            "multiml",
            "us-central2-b",
            "tpu-054-vm",
            "--include-llm-scale",
            "--warm-runs=3",
            "--dry-run",
            f"--host-log-dir={fw_logs}",
        ]
    )
    assert df_res.returncode == 0, df_res.stderr
    df_streams = list((fw_logs / "streams").glob("*_diff_frameworks.stdout.log"))
    assert len(df_streams) == 1
    df_txt = df_streams[0].read_text(encoding="utf-8")
    assert "scripts/live_framework_differential.py" in df_txt
    assert "framework_differential_0_0_55.json" in df_txt
    assert "scripts/live_jax_differential.py" in df_txt
    assert "--warm-runs 3 --include-llm-scale" in df_txt


def test_phase4_pod_orchestration_subcommands_and_windows_parity(tmp_path: Path) -> None:
    """Verifies `provision-pod`, `diff-pod-collectives`, and `deprovision-pod` (`Phase 4` §7.2).

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    sh_text = RUNNER_SH.read_text(encoding="utf-8")
    cmd_text = RUNNER_CMD.read_text(encoding="utf-8")
    assert "git push" not in sh_text
    assert "git push" not in cmd_text

    for sh_doc in (
        "# ## er_action_provision_pod",
        "# ## er_action_diff_pod_collectives",
        "# ## er_action_deprovision_pod",
    ):
        assert sh_doc in sh_text
    for cmd_doc in (
        ":: ## do_provision_pod",
        ":: ## do_diff_pod_collectives",
        ":: ## do_deprovision_pod",
    ):
        assert cmd_doc in cmd_text

    help_res = _run_runner(["--help"])
    assert help_res.returncode == 0
    for subcmd in ("provision-pod", "diff-pod-collectives", "deprovision-pod"):
        assert subcmd in help_res.stdout

    pod_logs = tmp_path / "pod_phase4_logs"
    # 1. Default size (`v4-16` in `us-central2-b`) `provision-pod --dry-run`
    prov_default = _run_runner(
        [
            "provision-pod",
            "--project-id=multiml",
            "--vm-name=tpu-v4-16-pod",
            "--dry-run",
            f"--host-log-dir={pod_logs}",
        ]
    )
    assert prov_default.returncode == 0, prov_default.stderr
    assert "v4-16" in prov_default.stdout or "DRY_RUN" in prov_default.stdout

    # 2. Explicit `v6e-16` `provision-pod`, `diff-pod-collectives`, and `deprovision-pod`
    prov_v6e16 = _run_runner(
        [
            "provision-pod",
            "multiml",
            "us-east5-a",
            "tpu-v6e-16-pod",
            "v6e-16",
            "--dry-run",
            f"--host-log-dir={pod_logs}",
        ]
    )
    assert prov_v6e16.returncode == 0, prov_v6e16.stderr

    diff_pod = _run_runner(
        [
            "diff-pod-collectives",
            "multiml",
            "us-east5-a",
            "tpu-v6e-16-pod",
            "v6e-16",
            "--dry-run",
            f"--host-log-dir={pod_logs}",
        ]
    )
    assert diff_pod.returncode == 0, diff_pod.stderr
    pod_streams = list((pod_logs / "streams").glob("*_diff_pod_collectives.stdout.log"))
    assert len(pod_streams) == 1
    pod_stream_txt = pod_streams[0].read_text(encoding="utf-8")
    assert "pod_collectives_report.json" in pod_stream_txt
    assert "optical_ocs_pod_transport_port" in pod_stream_txt

    deprov_pod = _run_runner(
        [
            "deprovision-pod",
            "multiml",
            "us-east5-a",
            "tpu-v6e-16-pod",
            "v6e-16",
            "--dry-run",
            f"--host-log-dir={pod_logs}",
        ]
    )
    assert deprov_pod.returncode == 0, deprov_pod.stderr


def test_audit_no_active_tpus_subcommand_clean_and_orphan_detection(tmp_path: Path) -> None:
    """Verifies `audit-no-active-tpus` queries `tpu-vm`, `queued-resources`, and `instances` lists.

    Args:
        tmp_path: Pytest temporary directory fixture.
    """
    sh_text = RUNNER_SH.read_text(encoding="utf-8")
    cmd_text = RUNNER_CMD.read_text(encoding="utf-8")
    assert "# ## subcommand_audit_no_active_tpus" in sh_text
    assert ":: ## subcommand_audit_no_active_tpus" in cmd_text

    help_res = _run_runner(["--help"])
    assert help_res.returncode == 0
    assert "audit-no-active-tpus" in help_res.stdout

    dry_logs = tmp_path / "audit_dry_logs"
    dry_short = _run_runner(
        [
            "audit-no-active-tpus",
            "--project-id=multiml",
            "--zones=us-central2-b,us-east5-a",
            "--short",
            "--dry-run",
            f"--host-log-dir={dry_logs}",
        ]
    )
    assert dry_short.returncode == 0, dry_short.stderr
    assert dry_short.stdout.strip() == "DRY_RUN"

    dry_json = _run_runner(
        [
            "audit-no-active-tpus",
            "--project-id=multiml",
            "--zone=us-east5-a",
            "--json",
            "--dry-run",
            f"--host-log-dir={dry_logs}",
        ]
    )
    assert dry_json.returncode == 0, dry_json.stderr
    parsed_dry = json.loads(dry_json.stdout)
    assert parsed_dry["status"] == "DRY_RUN"
    assert parsed_dry["active_count"] == 0
    assert parsed_dry["zones_audited"] == "us-east5-a"

    mock_bin = tmp_path / "mock_gcloud_bin"
    mock_bin.mkdir(parents=True, exist_ok=True)
    mock_gcloud = mock_bin / "gcloud"
    mock_gcloud.write_text(
        "#!/bin/sh\n"
        'cmd="$*"\n'
        'case "$cmd" in\n'
        '  *"compute instances list"*)\n'
        '    if [ "${MOCK_GCE_ACTIVE:-0}" = "1" ]; then\n'
        '      printf "orphan-gce-vm|us-east5-a|RUNNING|ct6e-standard-4t\\n"\n'
        "    else\n"
        '      printf "old-stopped-vm|us-east5-a|TERMINATED|ct6e-standard-4t\\n"\n'
        "    fi\n"
        "    ;;\n"
        '  *"compute tpus tpu-vm list"*)\n'
        '    if [ "${MOCK_TPU_ACTIVE:-0}" = "1" ]; then\n'
        '      case "$cmd" in\n'
        '        *"us-central2-b"*) printf "orphan-v4-vm|READY|v4-8\\n" ;;\n'
        "      esac\n"
        "    fi\n"
        "    ;;\n"
        '  *"compute tpus queued-resources list"*)\n'
        '    if [ "${MOCK_QR_ACTIVE:-0}" = "1" ]; then\n'
        '      case "$cmd" in\n'
        '        *"us-east5-a"*) printf "orphan-v6e-qr|WAITING_FOR_RESOURCES\\n" ;;\n'
        "      esac\n"
        "    fi\n"
        "    ;;\n"
        "esac\n"
        "exit 0\n",
        encoding="utf-8",
    )
    mock_gcloud.chmod(mock_gcloud.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    mock_path = f"{mock_bin}:{os.environ.get('PATH', '')}"

    clean_logs = tmp_path / "audit_clean_logs"
    clean_res = _run_runner(
        [
            "audit-no-active-tpus",
            "--project-id=multiml",
            "--zones=us-central2-b,us-east5-a",
            "--json",
            f"--host-log-dir={clean_logs}",
        ],
        env_overrides={"PATH": mock_path},
    )
    assert clean_res.returncode == 0, clean_res.stderr
    parsed_clean = json.loads(clean_res.stdout)
    assert parsed_clean["status"] == "CLEAN"
    assert parsed_clean["active_count"] == 0
    assert parsed_clean["active_resources"] == []

    orphan_logs = tmp_path / "audit_orphan_logs"
    orphan_res = _run_runner(
        [
            "audit-no-active-tpus",
            "--project-id=multiml",
            "--zones=us-central2-b,us-east5-a",
            "--json",
            f"--host-log-dir={orphan_logs}",
        ],
        env_overrides={
            "PATH": mock_path,
            "MOCK_GCE_ACTIVE": "1",
            "MOCK_TPU_ACTIVE": "1",
            "MOCK_QR_ACTIVE": "1",
        },
    )
    assert orphan_res.returncode == 1
    parsed_orphan = json.loads(orphan_res.stdout)
    assert parsed_orphan["status"] == "ACTIVE_FOUND"
    assert parsed_orphan["active_count"] == 3
    kinds = {item["kind"] for item in parsed_orphan["active_resources"]}
    assert kinds == {"gce-instance", "tpu-vm", "queued-resource"}

    orphan_text = _run_runner(
        [
            "audit-no-active-tpus",
            "--project-id=multiml",
            "--zones=us-central2-b,us-east5-a",
            f"--host-log-dir={orphan_logs}",
        ],
        env_overrides={"PATH": mock_path, "MOCK_TPU_ACTIVE": "1"},
    )
    assert orphan_text.returncode == 1
    assert "[ACTIVE] kind=tpu-vm zone=us-central2-b name=orphan-v4-vm" in orphan_text.stdout
