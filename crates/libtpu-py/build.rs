//! Build script configuring `PyO3` `cdylib` dynamic symbol lookup and minimal `PyInit_*`
//! export-list linker dead-symbol stripping across Linux, macOS, and Windows.

use std::io;
use std::path::{Path, PathBuf};

/// Canonical `CPython` PEP 489 module initialization symbols exported by `libtpu-py`.
const PYINIT_EXPORTS: &[&str] = &["PyInit__C", "PyInit_libtpu_py", "PyInit_sdk"];

/// Writes platform-native `PyInit_*` linker export manifests into `out_dir`.
///
/// # Arguments
///
/// * `out_dir` - Cargo `OUT_DIR` receiving the generated export manifests.
///
/// # Errors
///
/// Returns [`io::Error`] if writing any manifest file fails.
fn write_py_export_manifests(out_dir: &Path) -> io::Result<(PathBuf, PathBuf, PathBuf)> {
    let mut elf_map = String::from("{\n  global:\n");
    let mut macho_sym = String::new();
    let mut pe_def = String::from("EXPORTS\n");
    for sym in PYINIT_EXPORTS {
        elf_map.push_str("    ");
        elf_map.push_str(sym);
        elf_map.push_str(";\n");

        macho_sym.push('_');
        macho_sym.push_str(sym);
        macho_sym.push('\n');

        pe_def.push_str("    ");
        pe_def.push_str(sym);
        pe_def.push('\n');
    }
    elf_map.push_str("  local:\n    *;\n};\n");

    let map_path = out_dir.join("libtpu_py_exports.map");
    let sym_path = out_dir.join("libtpu_py_exports.sym");
    let def_path = out_dir.join("libtpu_py.def");
    std::fs::write(&map_path, elf_map)?;
    std::fs::write(&sym_path, macho_sym)?;
    std::fs::write(&def_path, pe_def)?;
    Ok((map_path, sym_path, def_path))
}

/// Emits platform linker flags for `libtpu-py` `cdylib` extension targets.
///
/// # Errors
///
/// Returns [`io::Error`] if writing `$OUT_DIR` export manifests fails.
fn main() -> io::Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_OS");
    println!("cargo:rerun-if-env-changed=CARGO_LLVM_COV");

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap_or_default());
    let (map_path, sym_path, def_path) = write_py_export_manifests(&out_dir)?;
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let under_llvm_cov = std::env::var_os("CARGO_LLVM_COV").is_some();

    if target_os == "linux" || target_os == "android" {
        if !under_llvm_cov {
            println!(
                "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
                map_path.display()
            );
            println!("cargo:rustc-cdylib-link-arg=-Wl,--gc-sections");
        }
    } else if target_os == "macos" {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-undefined,dynamic_lookup");
        if !under_llvm_cov {
            println!(
                "cargo:rustc-cdylib-link-arg=-Wl,-exported_symbols_list,{}",
                sym_path.display()
            );
            println!("cargo:rustc-cdylib-link-arg=-Wl,-dead_strip");
        }
    } else if target_os == "windows" && target_env == "msvc" && !under_llvm_cov {
        println!("cargo:rustc-cdylib-link-arg=/DEF:{}", def_path.display());
        println!("cargo:rustc-cdylib-link-arg=/OPT:REF,ICF");
    }
    Ok(())
}
