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
            super::super::storage::AnalysisArtifactStoreConfig::Filesystem { root: root.clone() },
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
