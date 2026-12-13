use std::{
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

use runmat_meshing_core::{CanonicalMeshingContract, SolverMeshArtifact};

thread_local! {
    static SCOPED_INPUT: std::cell::RefCell<Option<(std::path::PathBuf, SolverMeshArtifact)>> = const { std::cell::RefCell::new(None) };
    static SCOPED_LOCATIONS: std::cell::RefCell<Option<Arc<[runmat_value::FeaMeshLocation]>>> = const { std::cell::RefCell::new(None) };
}

/// Activate the study's already-issued location only while polling the
/// selected host operation. The physical path never enters its portable DTO.
pub(crate) async fn with_study_mesh_locations<T>(
    locations: Arc<[runmat_value::FeaMeshLocation]>,
    work: impl std::future::Future<Output = T>,
) -> T {
    let selected = (!locations.is_empty()).then_some(locations);
    struct Restore(Option<Arc<[runmat_value::FeaMeshLocation]>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED_LOCATIONS.with(|slot| slot.replace(self.0.take()));
        }
    }
    let mut work = std::pin::pin!(work);
    std::future::poll_fn(|cx| {
        let _restore = Restore(SCOPED_LOCATIONS.with(|slot| slot.replace(selected.clone())));
        std::future::Future::poll(work.as_mut(), cx)
    })
    .await
}

/// Install the owned input only while polling numerical work. An admission
/// wait restores the caller's input instead of leaving thread-local state live.
pub(super) async fn with_scoped_solver_mesh_future<T>(
    path: std::path::PathBuf,
    mesh: SolverMeshArtifact,
    work: impl std::future::Future<Output = T>,
) -> T {
    type Input = Option<(std::path::PathBuf, SolverMeshArtifact)>;
    struct Restore<'a>(&'a mut Input);
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            SCOPED_INPUT.with(|slot| std::mem::swap(&mut *slot.borrow_mut(), self.0));
        }
    }
    let mut input = Some((path, mesh));
    let mut work = std::pin::pin!(work);
    std::future::poll_fn(|cx| {
        SCOPED_INPUT.with(|slot| std::mem::swap(&mut *slot.borrow_mut(), &mut input));
        let _restore = Restore(&mut input);
        std::future::Future::poll(work.as_mut(), cx)
    })
    .await
}

#[derive(Debug)]
pub(super) enum SolverMeshArtifactLoadError {
    Read(std::io::Error),
    Invalid(runmat_meshing_core::MeshingContractError),
}

impl fmt::Display for SolverMeshArtifactLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read(error) => write!(f, "failed to read solver mesh artifact: {error}"),
            Self::Invalid(error) => write!(f, "solver mesh artifact is invalid: {error}"),
        }
    }
}

impl std::error::Error for SolverMeshArtifactLoadError {}

/// Read through the selected invocation before entering numerical work.
/// An artifact store's path prefix is not the selected filesystem authority:
/// two projects can both have the same logical result root.
pub(super) async fn load_solver_mesh_artifact_async(
    path: &Path,
) -> Result<SolverMeshArtifact, SolverMeshArtifactLoadError> {
    let (selection, resolved) = select_path(path).map_err(SolverMeshArtifactLoadError::Read)?;
    let maximum = SolverMeshArtifact::LIMITS.maximum_encoded_bytes as u64;
    let bytes = match expected_content_address(path) {
        Some(_) => selection
            .read_published_workspace(&resolved, maximum)
            .map_err(SolverMeshArtifactLoadError::Read)?,
        None => None,
    };
    let bytes = match bytes {
        Some(bytes) => bytes,
        None => selection
            .read(&resolved, maximum)
            .await
            .map_err(SolverMeshArtifactLoadError::Read)?,
    };
    let artifact = SolverMeshArtifact::canonical_decode_with_cancellation(&bytes, &selection)
        .map_err(SolverMeshArtifactLoadError::Invalid)?;
    selection
        .check()
        .map_err(SolverMeshArtifactLoadError::Read)?;
    validate_content_address(path, &artifact)?;
    Ok(artifact)
}

fn select_path(path: &Path) -> std::io::Result<(super::meshing::MeshFilesystemAuthority, PathBuf)> {
    let retained = SCOPED_LOCATIONS.with(|slot| {
        let locations = slot.borrow();
        let Some(locations) = locations.as_ref() else {
            return Ok(None);
        };
        let mut matches = locations
            .iter()
            .filter(|location| location.descriptor() == path);
        let Some(first) = matches.next() else {
            return Ok(None);
        };
        if matches.any(|location| !first.same_location(location)) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "the supplied mesh descriptor has conflicting study locations",
            ));
        }
        Ok(Some(first.clone()))
    })?;
    if let Some(retained) = retained {
        // Do not consult the later command's CWD for a retained native path.
        let (selection, _) = super::meshing::MeshFilesystemAuthority::capture(&[])?;
        let resolved = selection.select_native_location(&retained)?.to_owned();
        return Ok((selection, resolved));
    }
    let (selection, mut resolved) = super::meshing::MeshFilesystemAuthority::capture(&[path])?;
    Ok((selection, resolved.pop().expect("one selected mesh input")))
}

fn expected_content_address(path: &Path) -> Option<&str> {
    if path.parent()?.file_name()? != "meshes" {
        return None;
    }
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| {
            let stem = name.strip_suffix(".solver-mesh.cbor")?;
            (stem.len() == 64
                && stem
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f')))
            .then_some(stem)
        })
}

fn validate_content_address(
    path: &Path,
    artifact: &SolverMeshArtifact,
) -> Result<(), SolverMeshArtifactLoadError> {
    if let Some(expected) = expected_content_address(path) {
        let actual = super::meshing::encode_digest(artifact.canonical_digest.bytes());
        if expected != actual {
            return Err(SolverMeshArtifactLoadError::Invalid(
                runmat_meshing_core::MeshingContractError::invalid(
                    "solver mesh canonical bytes",
                    "payload does not match its content address",
                ),
            ));
        }
    }
    Ok(())
}

/// Reads and independently revalidates the canonical solver contract.
///
/// The canonical codec is the only accepted persisted representation. JSON payloads from
/// non-authoritative producers are rejected rather than inferred or upgraded.
pub(super) fn load_solver_mesh_artifact(
    path: &Path,
) -> Result<SolverMeshArtifact, SolverMeshArtifactLoadError> {
    if let Some(mesh) = SCOPED_INPUT.with(|slot| {
        slot.borrow()
            .as_ref()
            .filter(|(original, _)| original == path)
            .map(|(_, mesh)| mesh.clone())
    }) {
        mesh.validate_canonical()
            .map_err(SolverMeshArtifactLoadError::Invalid)?;
        return Ok(mesh);
    }
    // A content-addressed mesh is read through the filesystem selected for its
    // path. A provider that allows access only through a captured transaction
    // (a cloud project's result store) refuses that read; the mesh is then read
    // where it was published, through the result store's provider: from the
    // open artifact scope or a read-only snapshot.
    let maximum = SolverMeshArtifact::LIMITS.maximum_encoded_bytes as u64;
    let read_published =
        |error: std::io::Error| match super::storage::read_result_file(path, maximum) {
            Some(result) if error.kind() == std::io::ErrorKind::Unsupported => result,
            _ => Err(error),
        };
    let bytes = if expected_content_address(path).is_some() {
        let (selection, resolved) = select_path(path).map_err(SolverMeshArtifactLoadError::Read)?;
        let owned = selection
            .read_published_workspace(&resolved, maximum)
            .map_err(SolverMeshArtifactLoadError::Read)?;
        match owned {
            Some(bytes) => bytes,
            None => {
                use futures::FutureExt;
                selection
                    .read(&resolved, maximum)
                    .now_or_never()
                    .ok_or_else(|| {
                        SolverMeshArtifactLoadError::Read(std::io::Error::new(
                            std::io::ErrorKind::WouldBlock,
                            "selected mesh must be loaded asynchronously",
                        ))
                    })?
                    .or_else(read_published)
                    .map_err(SolverMeshArtifactLoadError::Read)?
            }
        }
    } else {
        match super::storage::read_result_file(path, maximum) {
            Some(result) => result,
            None => runmat_filesystem::read(path),
        }
        .map_err(SolverMeshArtifactLoadError::Read)?
    };
    let artifact = SolverMeshArtifact::canonical_decode(&bytes)
        .map_err(SolverMeshArtifactLoadError::Invalid)?;
    validate_content_address(path, &artifact)?;
    Ok(artifact)
}

/// Reads a saved run's solver mesh where the run published it: through the
/// result store's provider and root, the same filesystem its stored fields are
/// read from. A shared cloud project's store is not the process's installed
/// provider, so the path is not readable through it. A path outside the store
/// root (an owned session input, a mesh named by a local path) is read as
/// [`load_solver_mesh_artifact`] reads it.
pub(super) fn load_run_solver_mesh_artifact(
    path: &Path,
) -> Result<SolverMeshArtifact, SolverMeshArtifactLoadError> {
    let scoped = SCOPED_INPUT.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|(original, _)| original == path)
    });
    if scoped {
        return load_solver_mesh_artifact(path);
    }
    let maximum = SolverMeshArtifact::LIMITS.maximum_encoded_bytes as u64;
    let Some(bytes) = super::storage::read_result_file(path, maximum) else {
        return load_solver_mesh_artifact(path);
    };
    let bytes = bytes.map_err(SolverMeshArtifactLoadError::Read)?;
    let artifact = SolverMeshArtifact::canonical_decode(&bytes)
        .map_err(SolverMeshArtifactLoadError::Invalid)?;
    validate_content_address(path, &artifact)?;
    Ok(artifact)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_json_instead_of_guessing_an_obsolete_mesh_contract() {
        let _filesystem = runmat_filesystem::provider_override_lock();
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("mesh.json");
        runmat_filesystem::write(path.clone(), br#"{"mesh":{"nodes":[]}}"#).unwrap();

        assert!(matches!(
            load_solver_mesh_artifact(&path),
            Err(SolverMeshArtifactLoadError::Invalid(_))
        ));
    }
}
