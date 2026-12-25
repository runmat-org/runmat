use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

const WASM_REGISTRY_ENV: &str = "RUNMAT_GENERATE_WASM_REGISTRY";
const WASM_REGISTRY_OUT_ENV: &str = "RUNMAT_WASM_REGISTRY_OUT";
const WASM_REGISTRY_RELATIVE_PATH: &str = "src/builtins/generated_wasm_registry.rs";
const WASM_REGISTRY_HELPER_MARKER: &str = "__runmat_wasm_register_builtin_";
const WASM_REGISTRY_ANY_HELPER_MARKER: &str = "__runmat_wasm_register_";

#[path = "build_support/unicode_case.rs"]
mod unicode_case;

fn split_list(value: &str) -> Vec<String> {
    value
        .split([';', ':', ',', ' '])
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_string())
        .collect()
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(runmat_generating_wasm_registry)");
    emit_surface_host_cfg();
    ensure_wasm_registry_state();
    write_unicode_decimal_ranges();
    write_ratio_lexicon();
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo should provide OUT_DIR"));
    unicode_case::write_simple_fold_table(&out.join("unicode_simple_case_fold.rs"));

    // Only act when BLAS/LAPACK feature is enabled
    if env::var("CARGO_FEATURE_BLAS_LAPACK").is_err() {
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    // macOS links Accelerate via #[link] in lib.rs
    if target_os == "macos" {
        return;
    }

    // Help the linker find and link LAPACK/BLAS on Windows and Linux when using system libs.
    // We honor standard envs often used by lapack-sys/blas-sys and vcpkg.

    let mut vcpkg_lib_path = None;

    // vcpkg paths
    if let Ok(vcpkg_root) = env::var("VCPKG_ROOT") {
        let triplet = env::var("VCPKGRS_TRIPLET")
            .ok()
            .or_else(|| env::var("VCPKG_DEFAULT_TRIPLET").ok())
            .unwrap_or_else(|| "x64-windows".to_string());
        let lib_path = format!("{vcpkg_root}/installed/{triplet}/lib");
        println!("cargo:rustc-link-search=native={lib_path}");
        vcpkg_lib_path = Some(PathBuf::from(lib_path));
        println!("cargo:rerun-if-env-changed=VCPKG_ROOT");
        println!("cargo:rerun-if-env-changed=VCPKGRS_TRIPLET");
        println!("cargo:rerun-if-env-changed=VCPKG_DEFAULT_TRIPLET");
    }

    // OPENBLAS_DIR typically points at vcpkg installed prefix
    if let Ok(openblas_dir) = env::var("OPENBLAS_DIR") {
        println!("cargo:rustc-link-search=native={openblas_dir}/lib");
        println!("cargo:rerun-if-env-changed=OPENBLAS_DIR");
    }

    // Explicit LAPACK hints
    println!("cargo:rerun-if-env-changed=LAPACK_LIB_DIR");
    println!("cargo:rerun-if-env-changed=LAPACK_LIBS");
    let lapack_lib_dir = env::var("LAPACK_LIB_DIR").ok();
    if let Some(ref lapack_lib_dir) = lapack_lib_dir {
        println!("cargo:rustc-link-search=native={lapack_lib_dir}");
    }
    // CLAPACK's lapack.lib depends on libf2c.lib. Probe only the selected
    // LAPACK provider directory, never an unrelated vcpkg installation.
    let f2c_lib_path = lapack_lib_dir
        .as_ref()
        .map(|dir| Path::new(dir).join("libf2c.lib"))
        .or_else(|| vcpkg_lib_path.as_ref().map(|dir| dir.join("libf2c.lib")));
    let lapack_has_f2c =
        target_os == "windows" && f2c_lib_path.as_ref().is_some_and(|path| path.exists());
    if let Ok(lapack_libs) = env::var("LAPACK_LIBS") {
        let libs = split_list(&lapack_libs);
        for lib in &libs {
            println!("cargo:rustc-link-lib={lib}");
        }
        if lapack_has_f2c
            && libs.iter().any(|lib| lib == "lapack")
            && !libs.iter().any(|lib| lib == "libf2c")
        {
            println!("cargo:rustc-link-lib=libf2c");
        }
    } else if target_os == "windows" {
        println!("cargo:rustc-link-lib=lapack");
        if lapack_has_f2c {
            println!("cargo:rustc-link-lib=libf2c");
        }
        println!("cargo:rustc-link-lib=openblas");
    }

    // Explicit BLAS hints
    if let Ok(blas_lib_dir) = env::var("BLAS_LIB_DIR") {
        println!("cargo:rustc-link-search=native={blas_lib_dir}");
        println!("cargo:rerun-if-env-changed=BLAS_LIB_DIR");
    }
    if let Ok(blas_libs) = env::var("BLAS_LIBS") {
        for lib in split_list(&blas_libs) {
            println!("cargo:rustc-link-lib={lib}");
        }
        println!("cargo:rerun-if-env-changed=BLAS_LIBS");
    } else {
        // Fallback for typical setups
        println!("cargo:rustc-link-lib=openblas");
    }
}

fn write_ratio_lexicon() {
    use std::fmt::Write;

    let asset = "src/builtins/strings/text_analytics/sentiment/assets/vader_lexicon.txt";
    println!("cargo:rerun-if-changed={asset}");
    let mut sorted = std::collections::BTreeMap::new();
    for line in fs::read_to_string(asset)
        .expect("pinned VADER lexicon")
        .lines()
    {
        if line.is_empty() {
            continue;
        }
        let mut fields = line.split('\t');
        let token = fields.next().expect("pinned VADER token").to_lowercase();
        let score: f64 = fields
            .next()
            .expect("pinned VADER score")
            .parse()
            .expect("numeric pinned VADER score");
        // Preserve the original runtime lexicon's last-row-wins projection.
        sorted.insert(token, score);
    }
    let mut output = String::from("&[\n");
    for (token, score) in sorted {
        writeln!(
            output,
            "    ({token:?}, f64::from_bits({})),",
            score.to_bits()
        )
        .expect("write VADER index");
    }
    output.push_str("]\n");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    fs::write(out.join("ratio_vader_index.rs"), output).expect("write pinned VADER index");
}

fn write_unicode_decimal_ranges() {
    use regex_syntax::hir::{Class, HirKind};
    use std::fmt::Write;

    let hir = regex_syntax::parse(r"\p{Nd}").expect("Nd is a Unicode general category");
    let HirKind::Class(Class::Unicode(decimal_digits)) = hir.kind() else {
        panic!("Nd must lower to a Unicode character class");
    };
    let mut source = String::from("const DECIMAL_NUMBER: &[(u32, u32)] = &[\n");
    for range in decimal_digits.ranges() {
        writeln!(
            source,
            "    (0x{:X}, 0x{:X}),",
            u32::from(range.start()),
            u32::from(range.end()),
        )
        .expect("write Unicode range to string");
    }
    source.push_str("];\n");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo should provide OUT_DIR"));
    fs::write(out.join("unicode_decimal_ranges.rs"), source)
        .expect("write generated Unicode decimal ranges");
}

/// Ensure the generated wasm registry is valid for wasm builds.
///
/// ORDERING CONSTRAINT: build.rs runs before this crate is compiled. The supported
/// regeneration flow writes a stub to a temporary file, lets the `#[runtime_builtin]`
/// proc-macros append helper calls while this crate compiles for wasm, then atomically
/// replaces the checked-in registry only after cargo succeeds. Normal wasm builds
/// validate that completed generated source rather than rewriting it.
///
/// Do NOT emit cargo:rerun-if-changed for the generated registry path. Proc-macros
/// modify that file during generation; adding rerun-if-changed would trigger build.rs
/// to re-run after every proc-macro write during generation, forcing repeated
/// runmat-runtime recompiles.
/// `runmat_surface_host` selects the selected-surface app host: the Figure
/// presenter, app surfaces, their input routes and editors. The browser build
/// (`wasm32` with `plot-web`) has it, and a native embedding host selects it
/// with `surface-host`. Code gated on it must stay free of browser-only APIs.
///
/// `runmat_native_gui` selects the CLI's native window path: `gui` on a
/// non-`wasm32` target without the surface host. When a native embedding
/// host selects the surface host, the surface host owns Figures and app
/// surfaces, so the native window path does not compile alongside it, even
/// when both features are on (as in `--all-features` builds).
fn emit_surface_host_cfg() {
    println!("cargo:rustc-check-cfg=cfg(runmat_surface_host)");
    println!("cargo:rustc-check-cfg=cfg(runmat_native_gui)");
    let wasm = env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|arch| arch == "wasm32");
    let surface_host = (wasm && env::var_os("CARGO_FEATURE_PLOT_WEB").is_some())
        || env::var_os("CARGO_FEATURE_SURFACE_HOST").is_some();
    if surface_host {
        println!("cargo:rustc-cfg=runmat_surface_host");
    }
    if !wasm && !surface_host && env::var_os("CARGO_FEATURE_GUI").is_some() {
        println!("cargo:rustc-cfg=runmat_native_gui");
    }
}

fn ensure_wasm_registry_state() {
    // Cargo may reuse this compiled build script across worktrees sharing a
    // target directory. Select the source root for this execution, not the
    // root embedded when the build-script executable was compiled.
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let generating = matches!(env::var(WASM_REGISTRY_ENV), Ok(value) if value == "1");
    println!("cargo:rerun-if-env-changed={WASM_REGISTRY_ENV}");
    println!("cargo:rerun-if-env-changed={WASM_REGISTRY_OUT_ENV}");

    if target_arch != "wasm32" {
        if generating {
            panic!("RunMat wasm builtin registry generation must target wasm32-unknown-unknown");
        }
        return;
    }

    let fingerprint_inputs = wasm_registry_fingerprint_inputs(&manifest_dir);
    for (_, input) in &fingerprint_inputs {
        println!("cargo:rerun-if-changed={}", input.display());
    }
    let fingerprint = wasm_registry_fingerprint(&fingerprint_inputs);
    let build_configuration = wasm_registry_build_configuration();
    let registry_path = manifest_dir.join(WASM_REGISTRY_RELATIVE_PATH);

    if generating {
        println!("cargo:rustc-cfg=runmat_generating_wasm_registry");
        let out_path = env::var(WASM_REGISTRY_OUT_ENV).unwrap_or_else(|_| {
            panic!(
                "{WASM_REGISTRY_ENV}=1 requires {WASM_REGISTRY_OUT_ENV}; use \
scripts/regenerate-wasm-registry.sh so partial generation never overwrites the checked-in registry"
            )
        });
        let path = PathBuf::from(out_path);
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(
            &path,
            wasm_registry_stub(&fingerprint, &build_configuration),
        )
        .expect("failed to initialize wasm registry file");
    } else {
        println!("cargo:rerun-if-changed={}", registry_path.display());
        let registry = fs::read_to_string(&registry_path).unwrap_or_default();
        let mut errors = validate_wasm_registry(&registry, &fingerprint, &build_configuration);
        if packaged_source_tree(&manifest_dir) {
            errors.retain(|error| error != WASM_REGISTRY_FINGERPRINT_ERROR);
        }
        if !errors.is_empty() {
            panic!(
                "RunMat wasm builtin registry is missing, incomplete, stale, or was generated \
for a different wasm runtime configuration:\n- {}\nRun scripts/regenerate-wasm-registry.sh \
before building runmat-wasm.",
                errors.join("\n- ")
            );
        }
    }
}

fn wasm_registry_stub(fingerprint: &str, build_configuration: &str) -> String {
    format!(
        "// @generated by `scripts/regenerate-wasm-registry.sh`\n\
         pub const REGISTRY_COMPLETE: bool = false;\n\
         pub const REGISTRY_SOURCE_FINGERPRINT: &str = \"{fingerprint}\";\n\n\
         pub const REGISTRY_BUILD_CONFIGURATION: &str = \"{build_configuration}\";\n\
         pub const REGISTRY_ENTRY_COUNT: usize = 0;\n\n\
         pub const REGISTRY_MANIFEST_DIGEST: &str = \"0000000000000000000000000000000000000000000000000000000000000000\";\n\
         pub const REGISTRY_BUILTIN_COUNT: usize = 0;\n\
         pub const REGISTRY_CONSTANT_COUNT: usize = 0;\n\
         pub const REGISTRY_GPU_SPEC_COUNT: usize = 0;\n\
         pub const REGISTRY_FUSION_SPEC_COUNT: usize = 0;\n\n\
         pub fn register_all() {{\n}}\n"
    )
}

const WASM_REGISTRY_FINGERPRINT_ERROR: &str =
    "source fingerprint does not match current builtin sources";

fn validate_wasm_registry(
    registry: &str,
    fingerprint: &str,
    build_configuration: &str,
) -> Vec<String> {
    let mut errors = Vec::new();
    let expected_fingerprint =
        format!("pub const REGISTRY_SOURCE_FINGERPRINT: &str = \"{fingerprint}\";");
    if !registry.contains(&expected_fingerprint) {
        errors.push(WASM_REGISTRY_FINGERPRINT_ERROR.to_string());
    }

    let expected_configuration =
        format!("pub const REGISTRY_BUILD_CONFIGURATION: &str = \"{build_configuration}\";");
    if !registry.contains(&expected_configuration) {
        errors.push(format!(
            "build configuration does not match current target/features ({build_configuration})"
        ));
    }

    if !registry.contains("pub const REGISTRY_COMPLETE: bool = true;") {
        errors
            .push("registry was not marked complete by the atomic regeneration script".to_string());
    }

    let entry_count = registry.matches(WASM_REGISTRY_ANY_HELPER_MARKER).count();
    let builtin_count = registry.matches(WASM_REGISTRY_HELPER_MARKER).count();
    if entry_count == 0 || builtin_count == 0 {
        errors.push("registry contains no builtin helper registrations".to_string());
    }
    let mut manifest_rows = registry
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("// @runmat-wasm-registration-v2\t"))
        .collect::<Vec<_>>();
    if manifest_rows.len() != entry_count {
        errors.push(
            "typed registration manifest does not exactly cover generated helpers".to_string(),
        );
    }
    let unique_rows = manifest_rows
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    if unique_rows.len() != manifest_rows.len() {
        errors.push("typed registration manifest contains duplicate rows".to_string());
    }
    let kinds = [
        ("builtin", "REGISTRY_BUILTIN_COUNT"),
        ("constant", "REGISTRY_CONSTANT_COUNT"),
        ("gpu_spec", "REGISTRY_GPU_SPEC_COUNT"),
        ("fusion_spec", "REGISTRY_FUSION_SPEC_COUNT"),
    ];
    for (kind, metadata) in kinds {
        let count = manifest_rows
            .iter()
            .filter(|row| row.split('\t').nth(1) == Some(kind))
            .count();
        let expected = format!("pub const {metadata}: usize = {count};");
        if !registry.contains(&expected) {
            errors.push(format!(
                "{kind} manifest count metadata does not match ({count})"
            ));
        }
    }

    manifest_rows.sort_unstable();
    let manifest_json = wasm_manifest_json(&manifest_rows, &mut errors);
    let digest = hex::encode(Sha256::digest(manifest_json.as_bytes()));
    let expected_digest = format!("pub const REGISTRY_MANIFEST_DIGEST: &str = \"{digest}\";");
    if !registry.contains(&expected_digest) {
        errors.push("typed registration manifest digest metadata does not match".to_string());
    }

    let expected_entry_count = format!("pub const REGISTRY_ENTRY_COUNT: usize = {entry_count};");
    if !registry.contains(&expected_entry_count) {
        errors.push(format!(
            "registry entry count metadata does not match generated helper calls ({entry_count})"
        ));
    }

    errors
}

fn wasm_manifest_json(rows: &[&str], errors: &mut Vec<String>) -> String {
    let mut values = Vec::with_capacity(rows.len());
    for row in rows {
        let fields = row.split('\t').collect::<Vec<_>>();
        if fields.len() != 6 {
            errors
                .push("typed registration manifest row has invalid field cardinality".to_string());
            continue;
        }
        let kind = fields[1];
        if !matches!(kind, "builtin" | "constant" | "gpu_spec" | "fusion_spec") {
            errors.push(format!(
                "typed registration manifest has unknown kind {kind}"
            ));
        }
        let variant = match fields[3] {
            "none" if fields[4].is_empty() => "null".to_string(),
            "some" => serde_json::to_string(fields[4]).expect("manifest field must serialize"),
            _ => {
                errors.push("typed registration manifest variant presence is invalid".to_string());
                "null".to_string()
            }
        };
        values.push(format!(
            "{{\"kind\":{},\"declaration\":{},\"variant\":{},\"builtin_path\":{}}}",
            serde_json::to_string(kind).expect("manifest kind must serialize"),
            serde_json::to_string(fields[2]).expect("manifest declaration must serialize"),
            variant,
            serde_json::to_string(fields[5]).expect("manifest path must serialize"),
        ));
    }
    format!("[{}]", values.join(","))
}

fn wasm_registry_build_configuration() -> String {
    let target = env::var("TARGET").unwrap_or_else(|_| "unknown-target".to_string());
    let mut features = env::vars()
        .filter_map(|(key, _)| {
            key.strip_prefix("CARGO_FEATURE_")
                .map(|feature| feature.to_ascii_lowercase().replace('_', "-"))
        })
        .collect::<Vec<_>>();
    // The OCCT host sidecar changes geometry import wiring, not builtin helper registration.
    features.retain(|feature| feature != "occt-wasm-host");
    features.sort();
    format!("target={target};features={}", features.join(","))
}

fn wasm_registry_fingerprint_inputs(manifest_dir: &Path) -> Vec<(String, PathBuf)> {
    let mut inputs = Vec::new();
    collect_registry_source_files(
        &manifest_dir.join("src").join("builtins"),
        Path::new("src/builtins"),
        &mut inputs,
    );
    // The macro crate is a sibling in the workspace. A published package of
    // this crate has no sibling, so the input is absent there; see
    // `packaged_source_tree` for how validation treats that case.
    let macros_lib = macros_lib_path(manifest_dir);
    if macros_lib.is_file() {
        inputs.push(("../runmat-macros/src/lib.rs".to_string(), macros_lib));
    }
    inputs.sort_by(|left, right| left.0.cmp(&right.0));
    inputs
}

fn macros_lib_path(manifest_dir: &Path) -> PathBuf {
    manifest_dir
        .parent()
        .expect("runtime crate should live under crates/")
        .join("runmat-macros")
        .join("src")
        .join("lib.rs")
}

/// True when this crate is built from a published package (crates.io), which
/// has no sibling `runmat-macros` source. The checked-in registry's fingerprint
/// covers that sibling, so it cannot be recomputed here; the registry was
/// checked against it in the repository before publication.
fn packaged_source_tree(manifest_dir: &Path) -> bool {
    !macros_lib_path(manifest_dir).is_file()
}

fn collect_registry_source_files(
    dir: &Path,
    label_dir: &Path,
    inputs: &mut Vec<(String, PathBuf)>,
) {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", dir.display()))
        .map(|entry| entry.expect("failed to read wasm registry source entry"))
        .collect();
    entries.sort_by_key(|entry| entry.path());

    for entry in entries {
        let path = entry.path();
        let label = label_dir.join(entry.file_name());
        // These unit-test sources are excluded from the published crate. They
        // do not register builtins in a normal Wasm build, so including them
        // would make the registry identity depend on repository-only files.
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name == "tests" || name == "tests.rs" || name.ends_with("_tests.rs") {
            continue;
        }
        if path.is_dir() {
            collect_registry_source_files(&path, &label, inputs);
            continue;
        }
        if path.extension().and_then(|ext| ext.to_str()) != Some("rs") {
            continue;
        }
        if path.file_name().and_then(|name| name.to_str()) == Some("generated_wasm_registry.rs") {
            continue;
        }
        inputs.push((label.to_string_lossy().replace('\\', "/"), path));
    }
}

fn wasm_registry_fingerprint(inputs: &[(String, PathBuf)]) -> String {
    let mut hash = Sha256::new();
    for (label, path) in inputs {
        hash.update((label.len() as u64).to_le_bytes());
        hash.update(label.as_bytes());
        let bytes =
            fs::read(path).unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    format!("sha256:{}", hex::encode(hash.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_identity_uses_production_sources_without_packaged_out_tests() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = env::temp_dir().join(format!("runmat-registry-{}-{unique}", std::process::id()));
        let runtime = root.join("runmat-runtime");
        let builtins = runtime.join("src/builtins");
        fs::create_dir_all(builtins.join("math/tests")).unwrap();
        fs::create_dir_all(root.join("runmat-macros/src")).unwrap();
        fs::write(root.join("runmat-macros/src/lib.rs"), "macro input").unwrap();
        fs::write(builtins.join("math/production.rs"), "production input").unwrap();
        let inputs = wasm_registry_fingerprint_inputs(&runtime);
        let fingerprint = wasm_registry_fingerprint(&inputs);
        for path in ["tests.rs", "math/owner_tests.rs", "math/tests/fixture.rs"] {
            fs::write(builtins.join(path), "repository-only test").unwrap();
        }
        fs::write(
            builtins.join("generated_wasm_registry.rs"),
            "generated output",
        )
        .unwrap();
        let packaged_inputs = wasm_registry_fingerprint_inputs(&runtime);
        assert_eq!(inputs, packaged_inputs);
        assert_eq!(fingerprint, wasm_registry_fingerprint(&packaged_inputs));
        fs::write(
            builtins.join("math/production.rs"),
            "changed production input",
        )
        .unwrap();
        assert_ne!(fingerprint, wasm_registry_fingerprint(&packaged_inputs));
        fs::remove_dir_all(root).unwrap();
    }
}
