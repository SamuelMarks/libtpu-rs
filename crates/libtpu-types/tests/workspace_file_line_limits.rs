//! Pure-Rust workspace modularity gate (`INV-7`) enforcing `<= 2,000` lines per `.rs` and `.py` file.
//!
//! Runs natively inside `cargo test` in `< 10 ms` without external Python or `rustc_private`
//! processes:
//! - Every `.rs` file in `crates/**` and `examples/**` must have `<= 2,000` lines (`0` exceptions).
//! - Every `.py` file in `python/**`, `scripts/**`, and `examples/**` must have `<= 2,000` lines
//!   (locking the 7 pre-existing `> 2,000`-`LoC` `.py` files behind non-growing ratchet ceilings;
//!   `.pyi` type stubs and C/C++ `.h`/`.hpp`/`.c`/`.cpp` files in `cpp/` are exempt).

#![cfg_attr(coverage_nightly, feature(coverage_attribute))]

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod workspace_file_line_limit_gate {
    //! Recursive `.rs` and `.py` line-count verification across the 15-crate workspace.

    use std::path::{Path, PathBuf};

    use libtpu_types::error::{LibTpuError, LibTpuResult};

    /// Hard maximum line count per `.rs` file across `crates/**` and `examples/**` (`0` exceptions).
    const MAX_RUST_FILE_LINES: usize = 2_000;

    /// Hard maximum line count per new or non-legacy `.py` file across `python/**`, `scripts/**`, and `examples/**`.
    const MAX_PYTHON_FILE_LINES: usize = 2_000;

    /// Non-growing ratchet ceilings for the 7 pre-existing `> 2,000`-`LoC` `.py` files.
    const LEGACY_OVERSIZED_PYTHON_FILES: &[(&str, usize)] = &[
        ("python/libtpu/__init__.py", 4_567),
        ("scripts/pre_commit.py", 3_675),
        ("scripts/live_jax_differential.py", 2_982),
        ("scripts/update_benchmarks.py", 2_897),
        ("scripts/differential_oracle.py", 2_746),
        ("python/tests/test_framework_examples.py", 2_264),
        ("python/tests/test_phase1_forensics.py", 2_250),
    ];

    /// Resolves the workspace root directory from `CARGO_MANIFEST_DIR` (`crates/libtpu-types`).
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError::InvalidArgument`] if the workspace root parent chain cannot be resolved.
    fn workspace_root() -> LibTpuResult<PathBuf> {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        manifest_dir
            .parent()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .ok_or_else(|| LibTpuError::InvalidArgument {
                parameter: "CARGO_MANIFEST_DIR",
                reason: String::from("could not resolve workspace root from crates/libtpu-types"),
            })
    }

    /// Recursively collects files matching `extension` under `dir`, skipping cache/build directories.
    ///
    /// # Arguments
    ///
    /// * `dir` - Directory tree to walk recursively.
    /// * `extension` - File extension without leading dot (`"rs"` or `"py"`).
    /// * `out` - Output vector receiving discovered file paths.
    ///
    /// # Errors
    ///
    /// Returns [`LibTpuError`] if reading any directory entry fails.
    fn collect_files_with_extension(
        dir: &Path,
        extension: &str,
        out: &mut Vec<PathBuf>,
    ) -> LibTpuResult<()> {
        if !dir.is_dir() {
            return Ok(());
        }
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        entries.sort();
        for path in entries {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if matches!(
                name,
                "target" | ".git" | "__pycache__" | ".mypy_cache" | ".pytest_cache" | ".ruff_cache"
            ) {
                continue;
            }
            if path.is_dir() {
                collect_files_with_extension(&path, extension, out)?;
            } else if path.extension().and_then(|e| e.to_str()) == Some(extension) {
                out.push(path);
            }
        }
        Ok(())
    }

    /// Converts an absolute `file_path` under `root` to a normalized forward-slash relative path.
    ///
    /// # Arguments
    ///
    /// * `root` - Workspace root path.
    /// * `file_path` - Discovered source file path.
    fn relative_posix_path(root: &Path, file_path: &Path) -> String {
        let rel = file_path.strip_prefix(root).unwrap_or(file_path);
        rel.components()
            .filter_map(|c| c.as_os_str().to_str())
            .collect::<Vec<_>>()
            .join("/")
    }

    /// Looks up the maximum permitted line count for a repo-relative `.py` file path.
    ///
    /// # Arguments
    ///
    /// * `rel_posix` - Forward-slash relative path from workspace root.
    fn python_line_ceiling(rel_posix: &str) -> usize {
        for &(legacy_path, ceiling) in LEGACY_OVERSIZED_PYTHON_FILES {
            if legacy_path == rel_posix {
                return ceiling;
            }
        }
        MAX_PYTHON_FILE_LINES
    }

    /// Verifies that every `.rs` file in `crates/**` and `examples/**` has `<= 2,000` lines (`0` exceptions).
    #[test]
    fn test_all_workspace_rust_files_respect_2000_loc_limit() -> LibTpuResult<()> {
        let root = workspace_root()?;
        let mut rs_files = Vec::new();
        for dir_name in ["crates", "examples"] {
            collect_files_with_extension(&root.join(dir_name), "rs", &mut rs_files)?;
        }
        assert_ne!(rs_files.len(), 0);
        let mut violations = Vec::new();
        for path in rs_files {
            let text = std::fs::read_to_string(&path)?;
            let line_count = text.lines().count();
            if line_count > MAX_RUST_FILE_LINES {
                let rel = relative_posix_path(&root, &path);
                violations.push(format!(
                    "{rel}: {line_count} lines exceeds MAX_RUST_FILE_LINES ({MAX_RUST_FILE_LINES})"
                ));
            }
        }
        assert_eq!(violations, Vec::<String>::new());
        Ok(())
    }

    /// Verifies that every `.py` file in `python/**`, `scripts/**`, and `examples/**` respects `<= 2,000` lines
    /// (and that the 7 ratcheted legacy `.py` files never grow).
    #[test]
    fn test_all_workspace_python_files_respect_2000_loc_or_ratchet() -> LibTpuResult<()> {
        let root = workspace_root()?;
        let mut py_files = Vec::new();
        for dir_name in ["python", "scripts", "examples"] {
            collect_files_with_extension(&root.join(dir_name), "py", &mut py_files)?;
        }
        assert_ne!(py_files.len(), 0);
        let mut violations = Vec::new();
        for path in py_files {
            let rel = relative_posix_path(&root, &path);
            let text = std::fs::read_to_string(&path)?;
            let line_count = text.lines().count();
            let ceiling = python_line_ceiling(&rel);
            if line_count > ceiling {
                violations.push(format!(
                    "{rel}: {line_count} lines exceeds allowed ceiling ({ceiling})"
                ));
            }
        }
        assert_eq!(violations, Vec::<String>::new());
        Ok(())
    }

    /// Verifies the two-level `cpp/CMakeLists.txt` + `cpp/src/CMakeLists.txt` layout, zero stray
    /// C/C++ sources in `cpp/` root, and zero `git push` or `mise`/`fnm` commands in workflows/scripts.
    #[test]
    fn test_cpp_cmake_two_level_layout_and_zero_git_push_in_workflows_or_scripts()
    -> LibTpuResult<()> {
        let root = workspace_root()?;
        assert!(root.join("cpp/CMakeLists.txt").is_file());
        assert!(root.join("cpp/src/CMakeLists.txt").is_file());
        for entry in std::fs::read_dir(root.join("cpp"))? {
            let path = entry?.path();
            if path.is_file() {
                let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                assert!(!matches!(ext, "h" | "hpp" | "c" | "cpp"));
            }
        }

        let mut check_files = Vec::new();
        for ext in ["sh", "cmd", "py"] {
            collect_files_with_extension(&root.join("scripts"), ext, &mut check_files)?;
        }
        for ext in ["yml", "yaml"] {
            collect_files_with_extension(&root.join(".github/workflows"), ext, &mut check_files)?;
        }
        let banned_git_push = ["git", "push"].join(" ");
        for path in check_files {
            let rel = relative_posix_path(&root, &path);
            let body = std::fs::read_to_string(&path)?;
            if rel != "scripts/pre_commit.py" {
                assert!(
                    !body.contains(&banned_git_push),
                    "{rel} must never invoke git remote push"
                );
                for forbidden_mgr in ["mise use", "mise exec", "fnm use", "fnm exec"] {
                    assert!(
                        !body.contains(forbidden_mgr),
                        "{rel} must never invoke {forbidden_mgr}"
                    );
                }
            }
        }
        Ok(())
    }
}
