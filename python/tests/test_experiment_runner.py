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
