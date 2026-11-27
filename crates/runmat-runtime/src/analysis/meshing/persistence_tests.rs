use super::*;

/// Test objects are `<digest>:<payload>`; bytes without a `:` do not decode.
fn test_digest(bytes: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(bytes).ok()?;
    text.split_once(':').map(|(digest, _)| digest.to_owned())
}

fn object<'a>(path: &'a Path, bytes: &'a [u8], digest: &'a str) -> persistence::MeshObject<'a> {
    persistence::MeshObject {
        path,
        bytes,
        digest,
        identify: &test_digest,
    }
}

#[test]
fn an_in_memory_result_store_saves_meshes_on_the_host_filesystem() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    let provider = std::sync::Arc::new(runmat_filesystem::MemoryFsProvider::new());
    let _provider = runmat_filesystem::replace_provider(provider.clone());
    let path = Path::new("/immutable-mesh.cbor");
    persist_canonical(&object(path, b"d1:mesh", "d1")).unwrap();
    persist_canonical(&object(path, b"d1:mesh", "d1")).unwrap();
    // Same digest, different bytes: an encoder defect, named with both digests.
    let error = persist_canonical(&object(path, b"d1:other", "d1")).unwrap_err();
    assert!(error.contains("canonical digest d1"), "{error}");
    assert!(error.contains("stored sha256"), "{error}");
    assert_eq!(runmat_filesystem::read(path).unwrap(), b"d1:mesh");
    // A stale object (another digest) and a corrupt one are replaced.
    runmat_filesystem::write(path, b"d0:older encoding").unwrap();
    persist_canonical(&object(path, b"d1:mesh", "d1")).unwrap();
    assert_eq!(runmat_filesystem::read(path).unwrap(), b"d1:mesh");
    runmat_filesystem::write(path, b"truncated").unwrap();
    persist_canonical(&object(path, b"d1:mesh", "d1")).unwrap();
    assert_eq!(runmat_filesystem::read(path).unwrap(), b"d1:mesh");
}

#[test]
fn meshes_use_the_result_store_provider_not_the_installed_provider() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    let store_provider = std::sync::Arc::new(runmat_filesystem::MemoryFsProvider::new());
    let _store_provider = runmat_filesystem::replace_provider(store_provider.clone());
    let root = PathBuf::from("/.artifacts");
    let previous_config = crate::analysis::replace_fea_runtime(crate::analysis::FeaRuntimeConfig {
        artifact_root: Some(root.clone()),
        study_artifact_root: Some(root.join("studies")),
        publication_staging_cap_bytes: Some(crate::analysis::tests::TEST_ADMITTED_RUN_MEMORY_BYTES),
    })
    .unwrap();
    super::super::storage::configure_artifact_store(
        super::super::storage::AnalysisArtifactStoreConfig::Filesystem { root: root.clone() },
    )
    .unwrap();
    // The run installs a different provider (a pinned input snapshot in
    // Desktop). It already holds a stale mesh under the same name.
    let installed = std::sync::Arc::new(runmat_filesystem::MemoryFsProvider::new());
    let _installed = runmat_filesystem::replace_provider(installed.clone());
    let meshes = root.join("meshes");
    let artifact = meshes.join("d1.solver-mesh.cbor");
    installed
        .write_project_path(artifact.clone(), b"d0:stale")
        .unwrap();

    // Outside a result transaction, this store's provider refuses direct
    // access; the error says a transaction is required.
    let refused = persistence::MeshPersistence::capture(&meshes)
        .err()
        .expect("direct access refused");
    assert!(refused.contains("result transaction"), "{refused}");

    futures::executor::block_on(async {
        super::super::storage::with_artifact_access(true, |_| -> Result<(), String> {
            let access = persistence::MeshPersistence::capture(&meshes)?;
            access
                .persist_typed(&object(&artifact, b"d1:mesh", "d1"))
                .map_err(|error| error.to_string())?;
            access
                .persist_typed(&object(&artifact, b"d1:mesh", "d1"))
                .map_err(|error| error.to_string())
        })
        .await
        .unwrap()
        .unwrap();
    });
    assert_eq!(
        store_provider.read_project_path(artifact.clone()).unwrap(),
        b"d1:mesh"
    );
    // The installed provider was neither consulted nor changed.
    assert_eq!(
        installed.read_project_path(artifact.clone()).unwrap(),
        b"d0:stale"
    );
    crate::analysis::replace_fea_runtime(previous_config).unwrap();
}

#[test]
fn a_stale_mesh_in_the_result_store_is_replaced_inside_the_transaction() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    let provider = std::sync::Arc::new(runmat_filesystem::MemoryFsProvider::new());
    let _provider = runmat_filesystem::replace_provider(provider.clone());
    let root = PathBuf::from("/.artifacts");
    let previous_config = crate::analysis::replace_fea_runtime(crate::analysis::FeaRuntimeConfig {
        artifact_root: Some(root.clone()),
        study_artifact_root: Some(root.join("studies")),
        ..Default::default()
    })
    .unwrap();
    super::super::storage::configure_artifact_store(
        super::super::storage::AnalysisArtifactStoreConfig::Filesystem { root: root.clone() },
    )
    .unwrap();
    let meshes = root.join("meshes");
    let artifact = meshes.join("d1.solver-mesh.cbor");
    provider
        .write_project_path(artifact.clone(), b"d0:stale from an earlier failed run")
        .unwrap();
    futures::executor::block_on(async {
        // A failed operation discards the replacement with everything else.
        let failed = super::super::storage::with_artifact_access(true, |_| -> Result<(), String> {
            let access = persistence::MeshPersistence::capture(&meshes)?;
            access
                .persist_typed(&object(&artifact, b"d1:mesh", "d1"))
                .map_err(|error| error.to_string())?;
            Err("operation refused".into())
        })
        .await
        .unwrap();
        assert_eq!(failed.unwrap_err(), "operation refused");
        assert_eq!(
            provider.read_project_path(artifact.clone()).unwrap(),
            b"d0:stale from an earlier failed run"
        );
        super::super::storage::with_artifact_access(true, |_| -> Result<(), String> {
            let access = persistence::MeshPersistence::capture(&meshes)?;
            access
                .persist_typed(&object(&artifact, b"d1:mesh", "d1"))
                .map_err(|error| error.to_string())?;
            let error = access
                .persist_typed(&object(&artifact, b"d1:different bytes", "d1"))
                .unwrap_err()
                .to_string();
            assert!(error.contains("canonical digest d1"), "{error}");
            Ok(())
        })
        .await
        .unwrap()
        .unwrap();
    });
    assert_eq!(provider.read_project_path(artifact).unwrap(), b"d1:mesh");
    crate::analysis::replace_fea_runtime(previous_config).unwrap();
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn a_supplied_mesh_is_written_by_the_invocation_filesystem() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    let provider = std::sync::Arc::new(runmat_filesystem::MemoryFsProvider::new());
    let _provider = runmat_filesystem::replace_provider(provider.clone());
    let root = PathBuf::from("/.artifacts");
    let previous_config = crate::analysis::replace_fea_runtime(crate::analysis::FeaRuntimeConfig {
        artifact_root: Some(root.clone()),
        study_artifact_root: Some(root.join("studies")),
        ..Default::default()
    })
    .unwrap();
    super::super::storage::configure_artifact_store(
        super::super::storage::AnalysisArtifactStoreConfig::Filesystem { root: root.clone() },
    )
    .unwrap();
    let meshes = root.join("meshes");
    futures::executor::block_on(async {
        // The old result store retains its earlier provider. A supplied
        // mesh is written by the current invocation's filesystem instead.
        let selected = std::sync::Arc::new(runmat_filesystem::MemoryFsProvider::new());
        let _selected = runmat_filesystem::replace_provider(selected.clone());
        let mesh = runmat_meshing_core::fixtures::canonical_tetrahedron_solver_mesh(
            runmat_meshing_core::ElementOrder::Tet4,
        );
        let supplied = crate::meshing::MeshingExecutionOutput {
            evidence: runmat_meshing_core::fixtures::canonical_tetrahedron_meshing_evidence(&mesh),
            artifact: mesh,
        };
        let saved = persist_supplied_mesh(&supplied).await.unwrap();
        let mesh_path = PathBuf::from(saved.artifact_path.unwrap());
        let evidence_path = PathBuf::from(saved.evidence_path.unwrap());
        assert!(mesh_path.starts_with(&meshes));
        assert!(evidence_path.starts_with(&meshes));
        assert_eq!(
            selected.read_project_path(&mesh_path).unwrap(),
            supplied.artifact.canonical_encode().unwrap()
        );
        assert_eq!(
            selected.read_project_path(&evidence_path).unwrap(),
            supplied.evidence.canonical_encode().unwrap()
        );
        assert!(provider.read_project_path(&mesh_path).is_err());
        assert!(provider.read_project_path(&evidence_path).is_err());
        provider
            .write_project_path(&mesh_path, b"unselected artifact store")
            .unwrap();
        assert_eq!(
            super::super::solver_mesh_artifact::load_solver_mesh_artifact_async(&mesh_path)
                .await
                .unwrap(),
            supplied.artifact,
        );
        persist_supplied_mesh(&supplied).await.unwrap();
        // If the second file collides, the first write must stay private.
        selected.remove_project_path(&mesh_path, false).unwrap();
        let error = super::super::solver_mesh_artifact::load_solver_mesh_artifact_async(&mesh_path)
            .await
            .expect_err("the selected artifact no longer exists");
        assert!(matches!(
            error,
            super::super::solver_mesh_artifact::SolverMeshArtifactLoadError::Read(ref io)
                if io.kind() == std::io::ErrorKind::NotFound
        ));
        // A stored file that is not this pair's object is stale and is
        // replaced with both halves in one publication.
        selected
            .write_project_path(&evidence_path, b"foreign")
            .unwrap();
        persist_supplied_mesh(&supplied).await.unwrap();
        assert_eq!(
            selected.read_project_path(&mesh_path).unwrap(),
            supplied.artifact.canonical_encode().unwrap()
        );
        assert_eq!(
            selected.read_project_path(&evidence_path).unwrap(),
            supplied.evidence.canonical_encode().unwrap()
        );
        let readonly = runmat_filesystem::SelectedFsProvider::new(selected, true, false).unwrap();
        let _readonly = runmat_filesystem::replace_provider(std::sync::Arc::new(readonly));
        assert!(persist_supplied_mesh(&supplied).await.is_err());
    });
    crate::analysis::replace_fea_runtime(previous_config).unwrap();
}

#[test]
fn native_supplied_mesh_publishes_both_artifacts_together_and_replaces_a_stale_half() {
    use std::sync::Arc;
    let _guard = crate::analysis::tests::analysis_test_guard();
    let directory = tempfile::tempdir().unwrap();
    let mesh = runmat_meshing_core::fixtures::canonical_tetrahedron_solver_mesh(
        runmat_meshing_core::ElementOrder::Tet4,
    );
    let supplied = crate::meshing::MeshingExecutionOutput {
        evidence: runmat_meshing_core::fixtures::canonical_tetrahedron_meshing_evidence(&mesh),
        artifact: mesh,
    };
    let pair = EncodedMeshPair::new(
        &supplied.artifact,
        &supplied.evidence,
        &MeshPersistenceCancellation,
    )
    .unwrap();
    use runmat_filesystem::{FsProvider, NativeFsProvider, SandboxFsProvider};
    let providers: [(Arc<dyn FsProvider>, PathBuf); 2] = [
        (Arc::new(NativeFsProvider), directory.path().join("native")),
        (
            Arc::new(SandboxFsProvider::new(directory.path().join("sandbox")).unwrap()),
            PathBuf::from("/project"),
        ),
    ];
    for (provider, descriptor_root) in providers {
        let previous = crate::analysis::replace_fea_runtime(crate::analysis::FeaRuntimeConfig {
            artifact_root: Some(descriptor_root.clone()),
            publication_staging_cap_bytes: Some(
                crate::analysis::tests::TEST_ADMITTED_RUN_MEMORY_BYTES,
            ),
            ..Default::default()
        })
        .unwrap();
        let _provider = runmat_filesystem::replace_provider(provider.clone());
        let root = descriptor_root.join("meshes");
        let mesh = root.join(&pair.files[0].0);
        let evidence = root.join(&pair.files[1].0);
        futures::executor::block_on(async {
            provider.create_dir_all(&root).await.unwrap();
            provider
                .write(&evidence, b"different evidence")
                .await
                .unwrap();
            // A stored evidence file that is not this pair's evidence is stale:
            // both halves publish together and replace it.
            persist_supplied_mesh(&supplied).await.unwrap();
            assert_eq!(provider.read(&mesh).await.unwrap(), pair.files[0].1);
            assert_eq!(provider.read(&evidence).await.unwrap(), pair.files[1].1);
            provider.remove_file(&mesh).await.unwrap();
            provider.remove_file(&evidence).await.unwrap();
            persist_supplied_mesh(&supplied).await.unwrap();
            persist_supplied_mesh(&supplied).await.unwrap();
            assert_eq!(provider.read(&mesh).await.unwrap(), pair.files[0].1);
            assert_eq!(provider.read(&evidence).await.unwrap(), pair.files[1].1);
        });
        crate::analysis::replace_fea_runtime(previous).unwrap();
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn native_relative_supplied_mesh_readback_keeps_its_session_provider_after_cd() {
    use crate::analysis::solver_mesh_artifact::{
        load_solver_mesh_artifact, load_solver_mesh_artifact_async, with_study_mesh_locations,
        SolverMeshArtifactLoadError,
    };
    use runmat_filesystem::{CapturedReadScope, NativeFsProvider};
    use std::{rc::Rc, sync::Arc};

    let _guard = crate::analysis::tests::analysis_test_guard();
    let private = tempfile::tempdir().unwrap();
    let before = private.path().join("private-origin");
    let after = private.path().join("later-cwd");
    std::fs::create_dir(&before).unwrap();
    std::fs::create_dir(&after).unwrap();
    let _provider = runmat_filesystem::replace_provider(Arc::new(NativeFsProvider));
    let previous = crate::analysis::replace_fea_runtime(crate::analysis::FeaRuntimeConfig {
        artifact_root: Some(".mesh-fixture".into()),
        publication_staging_cap_bytes: Some(crate::analysis::tests::TEST_ADMITTED_RUN_MEMORY_BYTES),
        ..Default::default()
    })
    .unwrap();
    let runtime = crate::context::RuntimeContext::new(Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let _entry = runtime.enter();
    let mesh = runmat_meshing_core::fixtures::canonical_tetrahedron_solver_mesh(
        runmat_meshing_core::ElementOrder::Tet4,
    );
    let supplied = crate::meshing::MeshingExecutionOutput {
        evidence: runmat_meshing_core::fixtures::canonical_tetrahedron_meshing_evidence(&mesh),
        artifact: mesh,
    };
    futures::executor::block_on(async {
        let (captured, _) = CapturedReadScope::capture(&[], None).unwrap();
        let original = captured.isolated_execution_at(&before).await.unwrap();
        original
            .run(async {
                let saved = persist_supplied_mesh(&supplied).await.unwrap();
                let descriptor = PathBuf::from(saved.artifact_path.unwrap());
                assert!(!descriptor.is_absolute());
                assert!(!descriptor.to_string_lossy().contains("private-origin"));
                assert_eq!(saved.native_locations.len(), 2);
                let locations: Arc<[_]> = saved.native_locations.into();
                let study = runmat_value::Value::Object(
                    runmat_value::ObjectInstance::new("fea.Study")
                        .with_fea_mesh_locations(locations.clone()),
                );
                assert!(crate::execution::value_codec::encode_durable_value(&study).is_err());
                assert!(!format!("{study:?}").contains("private-origin"));

                runmat_filesystem::set_current_dir_async(&after)
                    .await
                    .unwrap();
                std::fs::create_dir_all(after.join(descriptor.parent().unwrap())).unwrap();
                std::fs::write(after.join(&descriptor), b"not the original mesh").unwrap();
                with_study_mesh_locations(locations.clone(), async {
                    assert_eq!(
                        load_solver_mesh_artifact(&descriptor).unwrap(),
                        supplied.artifact
                    );
                    assert_eq!(
                        load_solver_mesh_artifact_async(&descriptor).await.unwrap(),
                        supplied.artifact,
                    );
                    assert!(
                        with_study_mesh_locations(Arc::from([]), async {
                            load_solver_mesh_artifact_async(&descriptor).await
                        })
                        .await
                        .is_err(),
                        "an unrelated nested operation cannot inherit the attachment"
                    );
                })
                .await;

                let foreign_session = crate::context::RuntimeContext::new(Rc::new(
                    crate::execution::RuntimeExecutionService::new(),
                ));
                let _foreign = foreign_session.enter();
                let rejected = with_study_mesh_locations(
                    locations,
                    load_solver_mesh_artifact_async(&descriptor),
                )
                .await;
                assert!(
                    matches!(rejected, Err(SolverMeshArtifactLoadError::Read(ref error))
                if error.kind() == std::io::ErrorKind::PermissionDenied)
                );
            })
            .await
            .unwrap();
    });
    crate::analysis::replace_fea_runtime(previous).unwrap();
}

#[test]
fn an_existing_mesh_read_observes_cancellation_and_keeps_the_original() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("original.cbor");
    let mut original = b"d1:".to_vec();
    original.extend(vec![7_u8; 16385]);
    persist_canonical(&object(&path, &original, "d1")).unwrap();
    {
        let _interrupt = crate::interrupt::replace_interrupt(Some(
            runmat_execution::CancellationToken::from_shared(std::sync::Arc::new(
                std::sync::atomic::AtomicBool::new(true),
            )),
        ));
        assert!(persist_canonical(&object(&path, &original, "d1"))
            .unwrap_err()
            .contains("cancelled"));
    }
    assert_eq!(runmat_filesystem::read(&path).unwrap(), original);
    persist_canonical(&object(&path, &original, "d1")).unwrap();
}

#[test]
fn real_solver_meshes_identify_by_their_recomputed_canonical_digest() {
    use runmat_meshing_core::{fixtures::canonical_tetrahedron_solver_mesh, ElementOrder};
    let tet4 = canonical_tetrahedron_solver_mesh(ElementOrder::Tet4);
    let tet10 = canonical_tetrahedron_solver_mesh(ElementOrder::Tet10);
    let bytes = tet4.canonical_encode().unwrap();
    assert_eq!(
        solver_mesh_digest(&bytes).unwrap(),
        encode_digest(tet4.canonical_digest.bytes())
    );
    assert_ne!(
        solver_mesh_digest(&tet10.canonical_encode().unwrap()).unwrap(),
        encode_digest(tet4.canonical_digest.bytes())
    );
    assert!(solver_mesh_digest(&bytes[..bytes.len() - 1]).is_none());
    // One digest, one encoding: encoding twice gives the same bytes.
    assert_eq!(tet4.canonical_encode().unwrap(), bytes);
}

#[test]
fn borrowed_mesh_encoding_observes_runtime_cancellation_and_preserves_original() {
    use runmat_meshing_core::{fixtures::canonical_tetrahedron_solver_mesh, ElementOrder};
    let _guard = crate::analysis::tests::analysis_test_guard();
    for order in [ElementOrder::Tet4, ElementOrder::Tet10] {
        let mesh = canonical_tetrahedron_solver_mesh(order);
        let original = mesh.canonical_encode().unwrap();
        {
            let _interrupt = crate::interrupt::replace_interrupt(Some(
                runmat_execution::CancellationToken::from_shared(std::sync::Arc::new(
                    std::sync::atomic::AtomicBool::new(true),
                )),
            ));
            assert!(mesh
                .canonical_encode_with_cancellation(&MeshPersistenceCancellation)
                .is_err());
        }
        assert_eq!(
            mesh.canonical_encode_with_cancellation(&MeshPersistenceCancellation)
                .unwrap(),
            original
        );
    }
}

#[test]
fn mesh_and_study_evidence_publish_inside_a_pinned_execution() {
    use runmat_filesystem::pinned::{InputManifest, PinnedFsProvider};
    let _guard = crate::analysis::tests::analysis_test_guard();
    let base = std::sync::Arc::new(runmat_filesystem::MemoryFsProvider::new());
    let pinned = PinnedFsProvider::new(
        base.clone(),
        InputManifest {
            snapshot_id: "capture".into(),
            entries: Vec::new(),
        },
    )
    .unwrap();
    let pinned_provider = runmat_filesystem::replace_provider(std::sync::Arc::new(pinned));
    let mesh = Path::new("/fixture.solver-mesh.cbor");
    persist_canonical(&object(mesh, b"d1:mesh", "d1")).unwrap();
    persist_canonical(&object(mesh, b"d1:mesh", "d1")).unwrap();
    assert!(persist_canonical(&object(mesh, b"d1:mesk", "d1"))
        .unwrap_err()
        .contains("canonical digest d1"));
    let evidence = PathBuf::from("/study.json");
    atomic_write_bytes(&evidence, b"first").unwrap();
    atomic_write_bytes(&evidence, b"replacement").unwrap();
    drop(pinned_provider);
    let _base_provider = runmat_filesystem::replace_provider(base);
    assert_eq!(runmat_filesystem::read(mesh).unwrap(), b"d1:mesh");
    assert_eq!(runmat_filesystem::read(&evidence).unwrap(), b"replacement");
    let mut names: Vec<_> = runmat_filesystem::read_dir(Path::new("/"))
        .unwrap()
        .into_iter()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["fixture.solver-mesh.cbor", "study.json"]);
}
