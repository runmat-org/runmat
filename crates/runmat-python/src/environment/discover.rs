use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;

use super::{PythonDiscoveryRequest, PythonInstallation, PythonVersion};
use crate::PythonError;

const DISCOVERY_CODE: &str = r#"
import json
import os
import sys
import sysconfig

major, minor, patch = sys.version_info[:3]
prefix = os.path.realpath(sys.prefix)
base_prefix = os.path.realpath(getattr(sys, "base_prefix", sys.prefix))
# CPython recognizes a venv relative to its launcher, which may be a symlink
# to the base binary. Only the shared library and prefix use canonical paths.
executable = os.path.abspath(sys.executable) if sys.executable else ""

candidates = []
library_dir = sysconfig.get_config_var("LIBDIR")
# Runtime-only installations can omit the unversioned linker symlink.
for key in ("LDLIBRARY", "INSTSONAME"):
    library = sysconfig.get_config_var(key)
    if library and os.path.isabs(library):
        candidates.append(library)
    elif library and library_dir:
        candidates.append(os.path.join(library_dir, library))

framework = sysconfig.get_config_var("PYTHONFRAMEWORK")
framework_prefix = sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX")
if framework and framework_prefix:
    candidates.append(os.path.join(framework_prefix, framework + ".framework", "Versions", f"{major}.{minor}", framework))

# Some distributions link the launcher statically but also ship a
# matching shared runtime. Look only in the selected installation and
# preserve ABI flags (including the free-threaded suffix).
if os.name == "posix":
    stem = f"libpython{major}.{minor}{sys.abiflags}"
    suffixes = [".dylib"] if sys.platform == "darwin" else [".so.1.0", ".so"]
    for directory in (library_dir, os.path.join(base_prefix, "lib"), os.path.join(base_prefix, "lib64")):
        if directory and os.path.isabs(directory):
            candidates.extend(os.path.join(directory, stem + suffix) for suffix in suffixes)

if os.name == "nt":
    dll = f"python{major}{minor}.dll"
    candidates.extend([
        os.path.join(base_prefix, dll),
        os.path.join(prefix, dll),
        os.path.join(os.path.dirname(executable), dll),
    ])

resolved = ""
for candidate in candidates:
    candidate = os.path.realpath(candidate)
    if not candidate.lower().endswith((".a", ".lib")) and os.path.isfile(candidate):
        resolved = candidate
        break

print(json.dumps({
    "implementation": sys.implementation.name,
    "version": {"major": major, "minor": minor, "patch": patch},
    "abi_tag": sysconfig.get_config_var("SOABI") or sys.implementation.cache_tag or "",
    "platform_tag": sysconfig.get_platform(),
    "executable": executable,
    "library": resolved,
    "home": base_prefix,
    "prefix": prefix,
}, sort_keys=True))
"#;

#[derive(Debug, Deserialize)]
struct DiscoveryOutput {
    implementation: String,
    version: PythonVersion,
    abi_tag: String,
    platform_tag: String,
    executable: PathBuf,
    library: PathBuf,
    home: PathBuf,
    prefix: PathBuf,
}

pub fn discover_python(
    request: &PythonDiscoveryRequest,
) -> Result<PythonInstallation, PythonError> {
    validate_request(request)?;
    let candidates = executable_candidates(request);
    let mut failures = Vec::new();
    for candidate in candidates {
        match inspect_candidate(&candidate) {
            Ok(installation) if installation_matches(request, &installation) => {
                return Ok(installation);
            }
            Ok(installation) => failures.push(format!(
                "{} reports Python {}",
                candidate.display(),
                installation.version
            )),
            Err(error) => failures.push(format!("{}: {}", candidate.display(), error.message)),
        }
    }
    let requested = request
        .version
        .map(|(major, minor)| format!(" {major}.{minor}"))
        .unwrap_or_default();
    Err(PythonError::host(
        "PythonDiscoveryError",
        format!(
            "could not discover a supported CPython{requested} interpreter{}",
            if failures.is_empty() {
                String::new()
            } else {
                format!(": {}", failures.join("; "))
            }
        ),
    ))
}

fn validate_request(request: &PythonDiscoveryRequest) -> Result<(), PythonError> {
    if request.minimum_version.0 != 3 {
        return Err(PythonError::host(
            "PythonConfigurationError",
            "RunMat's Python adapter supports CPython 3.x",
        ));
    }
    if let Some(maximum) = request.maximum_version {
        if maximum < request.minimum_version {
            return Err(PythonError::host(
                "PythonConfigurationError",
                "maximum Python version precedes the minimum version",
            ));
        }
    }
    if let Some(version) = request.version {
        if version < request.minimum_version
            || request
                .maximum_version
                .is_some_and(|maximum| version > maximum)
        {
            return Err(PythonError::host(
                "PythonConfigurationError",
                format!(
                    "requested Python {}.{} is outside the configured version range",
                    version.0, version.1
                ),
            ));
        }
    }
    if let Some(exact) = request.exact_version {
        let pair = (exact.major, exact.minor);
        if exact.major != 3
            || request.version.is_some_and(|required| required != pair)
            || pair < request.minimum_version
            || request
                .maximum_version
                .is_some_and(|maximum| pair > maximum)
        {
            return Err(PythonError::host(
                "PythonConfigurationError",
                "exact Python environment version conflicts with the configured version range",
            ));
        }
    }
    if request
        .required_abi_tag
        .as_ref()
        .is_some_and(String::is_empty)
        || request
            .required_platform_tag
            .as_ref()
            .is_some_and(String::is_empty)
    {
        return Err(PythonError::host(
            "PythonConfigurationError",
            "exact Python environment tags must be non-empty",
        ));
    }
    Ok(())
}

fn executable_candidates(request: &PythonDiscoveryRequest) -> Vec<PathBuf> {
    if let Some(executable) = &request.executable {
        return vec![executable.clone()];
    }
    let mut names = Vec::<OsString>::new();
    if let Some((major, minor)) = request.version {
        names.push(format!("python{major}.{minor}").into());
        #[cfg(windows)]
        names.push(format!("python{major}{minor}.exe").into());
    }
    names.push("python3".into());
    #[cfg(windows)]
    names.push("python.exe".into());

    resolve_executables(names, std::env::var_os("PATH").as_deref())
}

fn resolve_executables(names: Vec<OsString>, paths: Option<&std::ffi::OsStr>) -> Vec<PathBuf> {
    // Follow PATH precedence, including an activated virtual environment.
    // Sorting candidate paths can silently select a different installation.
    let mut seen = BTreeSet::new();
    let mut resolved = Vec::new();
    for name in names {
        let path = PathBuf::from(&name);
        if path.components().count() > 1 {
            if seen.insert(path.clone()) {
                resolved.push(path);
            }
            continue;
        }
        if let Some(paths) = paths {
            for directory in std::env::split_paths(paths) {
                let candidate = directory.join(&name);
                if candidate.is_file() && seen.insert(candidate.clone()) {
                    resolved.push(candidate);
                }
            }
        }
    }
    resolved
}

fn inspect_candidate(executable: &Path) -> Result<PythonInstallation, PythonError> {
    let output = Command::new(executable)
        .args(["-I", "-c", DISCOVERY_CODE])
        // CPython path startup can honor an inherited launcher override even
        // under -I. The launched Python may supply its own platform value.
        .env_remove("PYTHONEXECUTABLE")
        .env_remove("__PYVENV_LAUNCHER__")
        .output()
        .map_err(|error| {
            PythonError::host(
                "PythonDiscoveryError",
                format!("could not launch interpreter: {error}"),
            )
        })?;
    if !output.status.success() {
        return Err(PythonError::host(
            "PythonDiscoveryError",
            format!(
                "interpreter probe exited with {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            ),
        ));
    }
    let discovered: DiscoveryOutput = serde_json::from_slice(&output.stdout).map_err(|error| {
        PythonError::host(
            "PythonDiscoveryError",
            format!("interpreter returned invalid discovery metadata: {error}"),
        )
    })?;
    if discovered.implementation != "cpython" || discovered.version.major != 3 {
        return Err(PythonError::host(
            "PythonDiscoveryError",
            format!("{} is not a CPython 3 interpreter", executable.display()),
        ));
    }
    if !discovered.executable.is_absolute() || !discovered.executable.is_file() {
        return Err(PythonError::host(
            "PythonDiscoveryError",
            "CPython did not report an absolute launcher path",
        ));
    }
    if discovered.library.as_os_str().is_empty() || !discovered.library.is_file() {
        return Err(PythonError::host(
            "PythonDiscoveryError",
            format!(
                "{} did not report a loadable CPython library",
                discovered.executable.display()
            ),
        ));
    }
    Ok(PythonInstallation {
        implementation: discovered.implementation,
        version: discovered.version,
        abi_tag: discovered.abi_tag,
        platform_tag: discovered.platform_tag,
        executable: discovered.executable,
        library: discovered.library,
        home: discovered.home,
        prefix: discovered.prefix,
    })
}

fn installation_matches(
    request: &PythonDiscoveryRequest,
    installation: &PythonInstallation,
) -> bool {
    let version = installation.version;
    let pair = (version.major, version.minor);
    request.version.is_none_or(|requested| requested == pair)
        && request
            .exact_version
            .is_none_or(|required| required == version)
        && request
            .required_abi_tag
            .as_ref()
            .is_none_or(|required| required == &installation.abi_tag)
        && request
            .required_platform_tag
            .as_ref()
            .is_none_or(|required| required == &installation.platform_tag)
        && pair >= request.minimum_version
        && request
            .maximum_version
            .is_none_or(|maximum| pair <= maximum)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_keeps_path_precedence_and_deduplicates_candidates() {
        let preferred = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let fallback = preferred.parent().unwrap().parent().unwrap().to_path_buf();
        let paths = std::env::join_paths([&preferred, &fallback, &preferred]).unwrap();
        let candidates = resolve_executables(vec!["Cargo.toml".into()], Some(&paths));
        assert_eq!(
            candidates,
            vec![preferred.join("Cargo.toml"), fallback.join("Cargo.toml")]
        );
    }

    #[test]
    fn rejects_an_impossible_version_range_without_launching_a_process() {
        let error = discover_python(&PythonDiscoveryRequest {
            minimum_version: (3, 12),
            maximum_version: Some((3, 11)),
            ..PythonDiscoveryRequest::default()
        })
        .unwrap_err();
        assert_eq!(error.type_name, "PythonConfigurationError");
    }

    #[test]
    fn explicit_current_interpreter_resolves_its_matching_library_when_available() {
        let Ok(default_installation) = discover_python(&PythonDiscoveryRequest::default()) else {
            return;
        };
        let installation = discover_python(&PythonDiscoveryRequest {
            executable: Some(default_installation.executable),
            ..PythonDiscoveryRequest::default()
        })
        .expect("installed CPython should report a loadable library");
        assert_eq!(installation.version.major, 3);
        assert!(installation.executable.is_file());
        assert!(installation.library.is_file());
        assert!(installation.home.is_dir());

        #[cfg(unix)]
        {
            // Reproduce static launcher metadata in a child process. A real
            // shared library is present alongside the advertised archive.
            let setup = r#"
import os, sys, sysconfig, tempfile
tmp = tempfile.TemporaryDirectory()
stem = "libpython%d.%d%s" % (*sys.version_info[:2], sys.abiflags)
archive = stem + ".a"
open(os.path.join(tmp.name, archive), "wb").close()
suffix = ".dylib" if sys.platform == "darwin" else ".so.1.0"
os.symlink(sys.argv[1], os.path.join(tmp.name, stem + suffix))
sysconfig.get_config_vars().update(LIBDIR=tmp.name, LDLIBRARY=archive,
    INSTSONAME=archive, Py_ENABLE_SHARED=0, PYTHONFRAMEWORK=None)
"#;
            let result = Command::new(&installation.executable)
                .args(["-I", "-c"])
                .arg(format!("{setup}{DISCOVERY_CODE}"))
                .arg(&installation.library)
                .output()
                .expect("run isolated CPython discovery");
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            let metadata: DiscoveryOutput = serde_json::from_slice(&result.stdout).unwrap();
            assert_eq!(metadata.library, installation.library);
        }
    }

    #[test]
    fn exact_environment_constraints_select_the_same_patch_abi_and_platform() {
        let Ok(expected) = discover_python(&PythonDiscoveryRequest::default()) else {
            return;
        };
        let actual = discover_python(&PythonDiscoveryRequest {
            version: Some((expected.version.major, expected.version.minor)),
            exact_version: Some(expected.version),
            required_abi_tag: Some(expected.abi_tag.clone()),
            required_platform_tag: Some(expected.platform_tag.clone()),
            ..PythonDiscoveryRequest::default()
        })
        .expect("exact discovered environment remains selectable");
        assert_eq!(actual.version, expected.version);
        assert_eq!(actual.abi_tag, expected.abi_tag);
        assert_eq!(actual.platform_tag, expected.platform_tag);
    }
}
