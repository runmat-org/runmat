use super::*;
#[test]
fn immutable_mesh_collision_uses_the_installed_virtual_provider() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    let provider = std::sync::Arc::new(runmat_filesystem::MemoryFsProvider::new());
    let _provider = runmat_filesystem::replace_provider(provider.clone());
    let path = Path::new("/immutable-mesh.cbor");
    persist_canonical(path, b"original").unwrap();
    persist_canonical(path, b"original").unwrap();
    assert!(persist_canonical(path, b"different")
        .unwrap_err()
        .contains("collision"));
    assert_eq!(runmat_filesystem::read(path).unwrap(), b"original");

    // A captured publication keeps both mesh objects off the live provider
    // until its enclosing operation succeeds. An ordinary provider above still
    // supports direct writes without claiming coherent workspace access.
    let root = PathBuf::from("/.artifacts");
    let previous_config = crate::analysis::replace_fea_runtime(crate::analysis::FeaRuntimeConfig {
        artifact_root: Some(root.clone()),
        study_artifact_root: Some(root.join("studies")),
        publication_staging_bytes: Some(crate::analysis::tests::TEST_ADMITTED_RUN_MEMORY_BYTES),
        ..Default::default()
    })
    .unwrap();
    super::super::storage::configure_artifact_store(
        super::super::storage::AnalysisArtifactStoreConfig::Filesystem { root: root.clone() },
    )
    .unwrap();
    let meshes = root.join("meshes");
    let artifact = meshes.join("fixture.solver-mesh.cbor");
    let evidence = meshes.join("fixture.meshing-evidence.cbor");
    futures::executor::block_on(async {
        super::super::storage::with_artifact_access(true, |_| -> Result<(), String> {
            let access = persistence::MeshPersistence::capture(&meshes)?;
            access.persist(&artifact, b"mesh")?;
            access.persist(&evidence, b"evidence")?;
            access.persist(&artifact, b"mesh")?;
            assert!(access
                .persist(&artifact, b"collision")
                .unwrap_err()
                .contains("collision"));
            assert!(provider.read_project_path(artifact.clone()).is_err());
            assert!(provider.read_project_path(evidence.clone()).is_err());
            Ok(())
        })
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            provider.read_project_path(artifact.clone()).unwrap(),
            b"mesh"
        );
        assert_eq!(
            provider.read_project_path(evidence.clone()).unwrap(),
            b"evidence"
        );

        let abandoned = meshes.join("abandoned.solver-mesh.cbor");
        let abandoned_evidence = meshes.join("abandoned.meshing-evidence.cbor");
        let failed = super::super::storage::with_artifact_access(true, |_| -> Result<(), String> {
            let access = persistence::MeshPersistence::capture(&meshes)?;
            access.persist(&abandoned, b"discard mesh")?;
            access.persist(&abandoned_evidence, b"discard evidence")?;
            Err("operation refused".into())
        })
        .await
        .unwrap();
        assert_eq!(failed.unwrap_err(), "operation refused");
        assert!(provider.read_project_path(abandoned).is_err());
        assert!(provider.read_project_path(abandoned_evidence).is_err());
        assert_eq!(provider.read_project_path(artifact).unwrap(), b"mesh");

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
        selected
            .write_project_path(&evidence_path, b"foreign")
            .unwrap();
        assert!(persist_supplied_mesh(&supplied)
            .await
            .err()
            .expect("the evidence collision must reject the pair")
            .to_string()
            .contains("collision"));
        assert!(selected.read_project_path(&mesh_path).is_err());
        assert_eq!(
            selected.read_project_path(&evidence_path).unwrap(),
            b"foreign"
        );
        let readonly = runmat_filesystem::SelectedFsProvider::new(selected, true, false).unwrap();
        let _readonly = runmat_filesystem::replace_provider(std::sync::Arc::new(readonly));
        assert!(persist_supplied_mesh(&supplied).await.is_err());
    });
    crate::analysis::replace_fea_runtime(previous_config).unwrap();
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn native_supplied_mesh_admits_both_artifacts_before_publishing_either() {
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
            publication_staging_bytes: Some(crate::analysis::tests::TEST_ADMITTED_RUN_MEMORY_BYTES),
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
            assert!(persist_supplied_mesh(&supplied)
                .await
                .err()
                .unwrap()
                .to_string()
                .contains("collision"));
            assert_eq!(
                provider.metadata(&mesh).await.err().unwrap().kind(),
                std::io::ErrorKind::NotFound
            );
            assert_eq!(
                provider.read(&evidence).await.unwrap(),
                b"different evidence"
            );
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
        publication_staging_bytes: Some(crate::analysis::tests::TEST_ADMITTED_RUN_MEMORY_BYTES),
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
fn immutable_mesh_collision_comparison_handles_matches_changes_short_and_oversized_files() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("original.cbor");
    let original = vec![7_u8; 8193];
    persist_canonical(&path, &original).unwrap();
    persist_canonical(&path, &original).unwrap();
    assert_eq!(runmat_filesystem::read(&path).unwrap(), original);
    for incoming in [vec![8_u8; 8193], vec![7_u8; 8192], vec![7_u8; 8194]] {
        assert!(persist_canonical(&path, &incoming)
            .unwrap_err()
            .contains("collision"));
        assert_eq!(runmat_filesystem::read(&path).unwrap(), original);
    }
}

#[test]
fn immutable_mesh_collision_read_cancels_without_changing_original_or_later_replay() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("original.cbor");
    let original = vec![7_u8; 16385];
    persist_canonical(&path, &original).unwrap();
    {
        let _interrupt = crate::interrupt::replace_interrupt(Some(
            runmat_execution::CancellationToken::from_shared(std::sync::Arc::new(
                std::sync::atomic::AtomicBool::new(true),
            )),
        ));
        assert!(persist_canonical(&path, &original)
            .unwrap_err()
            .contains("cancelled"));
    }
    assert_eq!(runmat_filesystem::read(&path).unwrap(), original);
    persist_canonical(&path, &original).unwrap();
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
    persist_canonical(mesh, b"mesh").unwrap();
    persist_canonical(mesh, b"mesh").unwrap();
    assert!(persist_canonical(mesh, b"other")
        .unwrap_err()
        .contains("collision"));
    assert!(persist_canonical(mesh, b"mesk")
        .unwrap_err()
        .contains("collision"));
    let evidence = PathBuf::from("/study.json");
    atomic_write_bytes(&evidence, b"first").unwrap();
    atomic_write_bytes(&evidence, b"replacement").unwrap();
    drop(pinned_provider);
    let _base_provider = runmat_filesystem::replace_provider(base);
    assert_eq!(runmat_filesystem::read(mesh).unwrap(), b"mesh");
    assert_eq!(runmat_filesystem::read(&evidence).unwrap(), b"replacement");
    let mut names: Vec<_> = runmat_filesystem::read_dir(Path::new("/"))
        .unwrap()
        .into_iter()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["fixture.solver-mesh.cbor", "study.json"]);
}
