//! Build script for `libtpu-c-api` configuring drop-in dynamic linker metadata
//!
//! (`DT_SONAME = libtpu.so` on Linux/ELF, `LC_ID_DYLIB = @rpath/libtpu.dylib` on macOS) and
//! deterministic cross-platform symbol export lists (`--version-script`, `-exported_symbols_list`, `/DEF`).

use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};

/// Recursively collects all `.rs` source file paths under `dir` into `out`.
///
/// # Arguments
///
/// * `dir` - Root directory to traverse.
/// * `out` - Output vector receiving discovered `.rs` file paths.
///
/// # Errors
///
/// Returns [`io::Error`] if reading any directory entry fails.
fn collect_rs_sources(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_rs_sources(&path, out)?;
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

/// Extracts `#[unsafe(no_mangle)]` `extern "C" fn` identifiers from `source_text` into `symbols`.
///
/// # Arguments
///
/// * `source_text` - Rust source file contents.
/// * `symbols` - Ordered set receiving exported C symbol names.
fn extract_no_mangle_symbols(source_text: &str, symbols: &mut BTreeSet<String>) {
    let mut awaiting_extern_fn = false;
    for raw_line in source_text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("#[unsafe(no_mangle)]") {
            awaiting_extern_fn = true;
            continue;
        }
        if awaiting_extern_fn {
            if trimmed.starts_with('#') || trimmed.starts_with("//") || trimmed.is_empty() {
                continue;
            }
            if let Some((_, after_fn)) = trimmed.split_once("fn ") {
                let ident: String = after_fn
                    .chars()
                    .take_while(|ch| ch.is_ascii_alphanumeric() || *ch == '_')
                    .collect();
                if !ident.is_empty() {
                    symbols.insert(ident);
                }
            }
            awaiting_extern_fn = false;
        }
    }
}

/// Writes Linux/ELF (`libtpu_exports.map`), macOS/Mach-O (`libtpu_exports.sym`), and
/// Windows/PE-COFF (`tpu.def`) symbol export manifests into `out_dir`.
///
/// # Arguments
///
/// * `out_dir` - Cargo `OUT_DIR` receiving the generated linker export manifests.
/// * `symbols` - Deterministic ordered set of exported C ABI symbol names.
///
/// # Errors
///
/// Returns [`io::Error`] if writing any manifest file fails.
fn write_export_manifests(
    out_dir: &Path,
    symbols: &BTreeSet<String>,
) -> io::Result<(PathBuf, PathBuf, PathBuf)> {
    let mut elf_map = String::from("{\n  global:\n");
    let mut macho_sym = String::new();
    let mut pe_def = String::from("LIBRARY tpu\nEXPORTS\n");
    for sym in symbols {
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

    let map_path = out_dir.join("libtpu_exports.map");
    let sym_path = out_dir.join("libtpu_exports.sym");
    let def_path = out_dir.join("tpu.def");
    std::fs::write(&map_path, elf_map)?;
    std::fs::write(&sym_path, macho_sym)?;
    std::fs::write(&def_path, pe_def)?;
    Ok((map_path, sym_path, def_path))
}

/// Resolves `rustup`'s bundled `<sysroot>/lib/rustlib/<host>/bin/gcc-ld` directory containing
/// `ld.lld` when `/usr/bin/ld.lld` is not installed system-wide.
fn resolve_rustup_gcc_ld_dir() -> Option<PathBuf> {
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| String::from("rustc"));
    let host = std::env::var("HOST").ok()?;
    let output = std::process::Command::new(rustc)
        .args(["--print", "sysroot"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let sysroot = String::from_utf8(output.stdout).ok()?;
    let gcc_ld_dir = PathBuf::from(sysroot.trim())
        .join("lib")
        .join("rustlib")
        .join(host)
        .join("bin")
        .join("gcc-ld");
    gcc_ld_dir.join("ld.lld").is_file().then_some(gcc_ld_dir)
}

/// Entrypoint for `libtpu-c-api` `cargo` build script execution.
///
/// # Errors
///
/// Returns [`io::Error`] if scanning Rust sources or writing `$OUT_DIR` export manifests fails.
fn main() -> io::Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cbindgen.toml");
    println!("cargo:rerun-if-env-changed=CARGO_LLVM_COV");

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap_or_default());
    let src_dir = manifest_dir.join("src");

    let mut rs_files = Vec::new();
    collect_rs_sources(&src_dir, &mut rs_files)?;
    rs_files.sort();

    let mut symbols = BTreeSet::new();
    for rs_path in &rs_files {
        println!("cargo:rerun-if-changed={}", rs_path.display());
        let content = std::fs::read_to_string(rs_path)?;
        extract_no_mangle_symbols(&content, &mut symbols);
    }

    let (map_path, sym_path, def_path) = write_export_manifests(&out_dir, &symbols)?;
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_arch == "wasm32" {
        return Ok(());
    }
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let profile = std::env::var("PROFILE").unwrap_or_default();
    let under_llvm_cov = std::env::var_os("CARGO_LLVM_COV").is_some();

    if target_os == "linux" || target_os == "android" {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libtpu.so");
        if !under_llvm_cov && !symbols.is_empty() {
            println!(
                "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
                map_path.display()
            );
            println!("cargo:rustc-cdylib-link-arg=-Wl,--gc-sections");
            if profile == "release" {
                println!("cargo:rustc-cdylib-link-arg=-Wl,-O2");
                println!("cargo:rustc-cdylib-link-arg=-Wl,--strip-all");
                println!("cargo:rustc-cdylib-link-arg=-Wl,--exclude-libs,ALL");
                if Path::new("/usr/bin/ld.lld").is_file() {
                    println!("cargo:rustc-cdylib-link-arg=-fuse-ld=lld");
                    println!("cargo:rustc-cdylib-link-arg=-Wl,--icf=all");
                } else if let Some(gcc_ld_dir) = resolve_rustup_gcc_ld_dir() {
                    println!("cargo:rustc-cdylib-link-arg=-B{}", gcc_ld_dir.display());
                    println!("cargo:rustc-cdylib-link-arg=-fuse-ld=lld");
                    println!("cargo:rustc-cdylib-link-arg=-Wl,--icf=all");
                }
            }
        }
    } else if target_os == "macos" {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libtpu.dylib");
        if !under_llvm_cov && !symbols.is_empty() {
            println!(
                "cargo:rustc-cdylib-link-arg=-Wl,-exported_symbols_list,{}",
                sym_path.display()
            );
            println!("cargo:rustc-cdylib-link-arg=-Wl,-dead_strip");
        }
    } else if target_os == "windows"
        && target_env == "msvc"
        && !under_llvm_cov
        && !symbols.is_empty()
    {
        println!("cargo:rustc-cdylib-link-arg=/DEF:{}", def_path.display());
        println!("cargo:rustc-cdylib-link-arg=/OPT:REF,ICF");
    }
    Ok(())
}
