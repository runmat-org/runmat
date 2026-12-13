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
/// The mesh is read from the places [`load_solver_mesh_artifact`] lists in
/// steps 2 to 4, in that order. A transaction-backed result store's read view
/// is captured without blocking the calling task.
pub(super) async fn load_solver_mesh_artifact_async(
    path: &Path,
) -> Result<SolverMeshArtifact, SolverMeshArtifactLoadError> {
    let maximum = SolverMeshArtifact::LIMITS.maximum_encoded_bytes as u64;
    let retained = retained_location(path).map_err(SolverMeshArtifactLoadError::Read)?;
    let stored = match retained {
        Some(_) => None,
        None => load_stored_async(path, maximum).await,
    };
    match stored {
        Some(Ok(artifact)) => Ok(artifact),
        Some(Err(stored)) => load_selected_async(path, maximum)
            .await
            .map_err(|selected| with_stored_error(selected, stored)),
        None => load_selected_async(path, maximum).await,
    }
}

/// The result store's copy of a path under its root, decoded and checked
/// against its content address. `None` for a path outside the store root.
async fn load_stored_async(
    path: &Path,
    maximum: u64,
) -> Option<Result<SolverMeshArtifact, SolverMeshArtifactLoadError>> {
    // Capture the invocation first, so cancellation and owner checks cover
    // the store read as they cover a selected read.
    let selection = match super::meshing::MeshFilesystemAuthority::capture(&[]) {
        Ok((selection, _)) => selection,
        Err(error) => return Some(Err(SolverMeshArtifactLoadError::Read(error))),
    };
    let bytes = super::storage::read_result_file_async(path, maximum).await?;
    Some(
        bytes
            .map_err(SolverMeshArtifactLoadError::Read)
            .and_then(|bytes| decode_selected(path, &bytes, &selection)),
    )
}

async fn load_selected_async(
    path: &Path,
    maximum: u64,
) -> Result<SolverMeshArtifact, SolverMeshArtifactLoadError> {
    let (selection, resolved) = select_path(path).map_err(SolverMeshArtifactLoadError::Read)?;
    let bytes = read_selected_async(&selection, &resolved, path, maximum).await?;
    decode_selected(path, &bytes, &selection)
}

fn decode_selected(
    path: &Path,
    bytes: &[u8],
    selection: &super::meshing::MeshFilesystemAuthority,
) -> Result<SolverMeshArtifact, SolverMeshArtifactLoadError> {
    let artifact = SolverMeshArtifact::canonical_decode_with_cancellation(bytes, selection)
        .map_err(SolverMeshArtifactLoadError::Invalid)?;
    selection
        .check()
        .map_err(SolverMeshArtifactLoadError::Read)?;
    validate_content_address(path, &artifact)?;
    Ok(artifact)
}

/// Both places failed: report the selected filesystem's error, which callers
/// classify, and keep the result store's error in its message.
fn with_stored_error(
    selected: SolverMeshArtifactLoadError,
    stored: SolverMeshArtifactLoadError,
) -> SolverMeshArtifactLoadError {
    match selected {
        SolverMeshArtifactLoadError::Read(error) => {
            SolverMeshArtifactLoadError::Read(std::io::Error::new(
                error.kind(),
                format!("{error}; the result store's copy: {stored}"),
            ))
        }
        invalid => invalid,
    }
}

async fn read_selected_async(
    selection: &super::meshing::MeshFilesystemAuthority,
    resolved: &Path,
    path: &Path,
    maximum: u64,
) -> Result<Vec<u8>, SolverMeshArtifactLoadError> {
    let bytes = match expected_content_address(path) {
        Some(_) => selection
            .read_published_workspace(resolved, maximum)
            .map_err(SolverMeshArtifactLoadError::Read)?,
        None => None,
    };
    match bytes {
        Some(bytes) => Ok(bytes),
        None => selection
            .read(resolved, maximum)
            .await
            .map_err(SolverMeshArtifactLoadError::Read),
    }
}

/// The study location already issued for this descriptor, if the selected
/// host operation holds one.
fn retained_location(path: &Path) -> std::io::Result<Option<runmat_value::FeaMeshLocation>> {
    SCOPED_LOCATIONS.with(|slot| {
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
    })
}

fn select_retained(
    retained: &runmat_value::FeaMeshLocation,
) -> std::io::Result<(super::meshing::MeshFilesystemAuthority, PathBuf)> {
    // Do not consult the later command's CWD for a retained native path.
    let (selection, _) = super::meshing::MeshFilesystemAuthority::capture(&[])?;
    let resolved = selection.select_native_location(retained)?.to_owned();
    Ok((selection, resolved))
}

fn select_path(path: &Path) -> std::io::Result<(super::meshing::MeshFilesystemAuthority, PathBuf)> {
    if let Some(retained) = retained_location(path)? {
        return select_retained(&retained);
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
///
/// The loader picks where to read the mesh from its path:
/// 1. the owned input installed for the running numerical work;
/// 2. the study location already issued for the descriptor;
/// 3. for a path under the result store's root, the result store's provider
///    and root, where a study run publishes its meshes. A cloud project's
///    store has its own transaction-backed provider, so the process's
///    installed provider cannot read the path;
/// 4. the filesystem selected for the path. A supplied mesh is published
///    there by the invocation that supplied it, and a path outside the store
///    root is read only there. When the result store's copy is missing or
///    fails its canonical or content-address check, the selected filesystem
///    is read before the load fails.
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
    let maximum = SolverMeshArtifact::LIMITS.maximum_encoded_bytes as u64;
    let retained = retained_location(path).map_err(SolverMeshArtifactLoadError::Read)?;
    let stored = match retained {
        Some(_) => None,
        None => super::storage::read_result_file(path, maximum).map(|bytes| {
            bytes
                .map_err(SolverMeshArtifactLoadError::Read)
                .and_then(|bytes| decode(path, &bytes))
        }),
    };
    match stored {
        Some(Ok(artifact)) => Ok(artifact),
        Some(Err(stored)) => {
            load_selected(path, maximum).map_err(|selected| with_stored_error(selected, stored))
        }
        None => load_selected(path, maximum),
    }
}

fn load_selected(
    path: &Path,
    maximum: u64,
) -> Result<SolverMeshArtifact, SolverMeshArtifactLoadError> {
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
                    .map_err(SolverMeshArtifactLoadError::Read)?
            }
        }
    } else {
        runmat_filesystem::read(path).map_err(SolverMeshArtifactLoadError::Read)?
    };
    decode(path, &bytes)
}

fn decode(path: &Path, bytes: &[u8]) -> Result<SolverMeshArtifact, SolverMeshArtifactLoadError> {
    let artifact = SolverMeshArtifact::canonical_decode(bytes)
        .map_err(SolverMeshArtifactLoadError::Invalid)?;
    validate_content_address(path, &artifact)?;
    Ok(artifact)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mesh under the result store's root is read through the store's own
    /// provider, which is not the installed provider (a cloud project). The
    /// installed provider serves supplied meshes and paths outside the root.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn routes_store_paths_through_the_result_store_provider() {
        use runmat_filesystem::MemoryFsProvider;
        let _guard = crate::analysis::tests::analysis_test_guard();
        let store = Arc::new(MemoryFsProvider::new());
        let root = PathBuf::from("/.artifacts");
        let previous = crate::analysis::replace_fea_runtime(crate::analysis::FeaRuntimeConfig {
            artifact_root: Some(root.clone()),
            study_artifact_root: Some(root.join("studies")),
            ..Default::default()
        })
        .unwrap();
        {
            let _store = runmat_filesystem::replace_provider(store.clone());
            super::super::storage::configure_artifact_store(
                super::super::storage::AnalysisArtifactStoreConfig::Filesystem {
                    root: root.clone(),
                },
            )
            .unwrap();
        }
        let installed = Arc::new(MemoryFsProvider::new());
        let _installed = runmat_filesystem::replace_provider(installed.clone());

        let mesh = runmat_meshing_core::fixtures::canonical_tetrahedron_solver_mesh(
            runmat_meshing_core::ElementOrder::Tet4,
        );
        let bytes = mesh.canonical_encode().unwrap();
        let name = format!(
            "{}.solver-mesh.cbor",
            super::super::meshing::encode_digest(mesh.canonical_digest.bytes())
        );
        let load_both = |path: &Path| {
            let sync = load_solver_mesh_artifact(path);
            let asynchronous = futures::executor::block_on(load_solver_mesh_artifact_async(path));
            (sync, asynchronous)
        };

        // Published by a study run: only the store's provider holds it.
        let stored = root.join("meshes").join(&name);
        store.write_project_path(&stored, &bytes).unwrap();
        assert!(installed.read_project_path(&stored).is_err());
        let (sync, asynchronous) = load_both(&stored);
        assert_eq!(sync.unwrap(), mesh);
        assert_eq!(asynchronous.unwrap(), mesh);

        // A stale store object fails its content-address check and is never
        // returned; with no other copy the load reports the selected read.
        store.write_project_path(&stored, b"stale").unwrap();
        let (sync, asynchronous) = load_both(&stored);
        for result in [sync, asynchronous] {
            assert!(matches!(
                result,
                Err(SolverMeshArtifactLoadError::Read(ref error))
                    if error.kind() == std::io::ErrorKind::NotFound
                        && error.to_string().contains("the result store's copy")
            ));
        }

        // A supplied mesh the invocation published through its own
        // filesystem, under the same logical root.
        installed.write_project_path(&stored, &bytes).unwrap();
        let (sync, asynchronous) = load_both(&stored);
        assert_eq!(sync.unwrap(), mesh);
        assert_eq!(asynchronous.unwrap(), mesh);

        // A path outside the store root is read through the installed provider.
        let outside = PathBuf::from("/project/meshes").join(&name);
        installed.write_project_path(&outside, &bytes).unwrap();
        store
            .write_project_path(&outside, b"not consulted")
            .unwrap();
        let (sync, asynchronous) = load_both(&outside);
        assert_eq!(sync.unwrap(), mesh);
        assert_eq!(asynchronous.unwrap(), mesh);

        // The owned input of running numerical work comes first.
        let owned = root.join("meshes").join("owned.solver-mesh.cbor");
        let scoped = futures::executor::block_on(with_scoped_solver_mesh_future(
            owned.clone(),
            mesh.clone(),
            async { load_solver_mesh_artifact(&owned) },
        ));
        assert_eq!(scoped.unwrap(), mesh);
        crate::analysis::replace_fea_runtime(previous).unwrap();
    }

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
