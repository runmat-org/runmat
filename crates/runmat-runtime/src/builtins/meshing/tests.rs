use super::*;

fn tetrahedron_mesh_value() -> Value {
    let artifact =
        runmat_meshing_core::fixtures::canonical_tetrahedron_solver_mesh(ElementOrder::Tet4);
    let evidence = runmat_meshing_core::fixtures::canonical_tetrahedron_meshing_evidence(&artifact);
    mesh_object(MeshPayload { artifact, evidence }).expect("fixture mesh object")
}

fn text_value(path: &std::path::Path) -> Value {
    Value::String(path.to_string_lossy().to_string().into())
}

#[test]
fn save_and_load_round_trip_only_the_canonical_artifacts() {
    let _serial = runmat_filesystem::provider_override_lock();
    let directory = tempfile::TempDir::new().expect("temporary directory");
    let mesh_path = directory.path().join("part.solver-mesh.cbor");
    let evidence_path = directory.path().join("part.meshing-evidence.cbor");
    let mesh = tetrahedron_mesh_value();
    let expected = payload_from_value(SAVE_NAME, &mesh).expect("payload");
    assert!(futures::executor::block_on(save_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            mesh.clone(),
            text_value(&mesh_path),
            text_value(&evidence_path),
        ])
    ))
    .expect("save"));
    // Region identity lives in the canonical mesh itself; no second file restates it.
    let mut written = std::fs::read_dir(directory.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    written.sort();
    assert_eq!(
        written,
        ["part.meshing-evidence.cbor", "part.solver-mesh.cbor"]
    );
    let loaded = futures::executor::block_on(load_builtin(
        mesh_path.to_string_lossy().to_string(),
        evidence_path.to_string_lossy().to_string(),
    ))
    .expect("load");
    assert_eq!(
        payload_from_value(LOAD_NAME, &loaded).expect("payload"),
        expected
    );
    // Existing destinations are protected without Force.
    let error = futures::executor::block_on(save_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            mesh,
            text_value(&mesh_path),
            text_value(&evidence_path),
        ]),
    ))
    .expect_err("protected");
    assert_eq!(error.identifier(), Some("RunMat:meshing:InvalidInput"));
}

#[test]
fn bindings_report_arity_with_the_meshing_identifier() {
    for result in [
        futures::executor::block_on(nodes_builtin(
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        )),
        futures::executor::block_on(quality_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                tetrahedron_mesh_value(),
                tetrahedron_mesh_value(),
            ]),
        )),
        futures::executor::block_on(load_binding(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
                "a".into(),
            )]),
        )),
        futures::executor::block_on(generate_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(1.0)]),
        )),
    ] {
        assert_eq!(
            result.expect_err("arity").identifier(),
            Some("RunMat:meshing:InvalidInput")
        );
    }
}

#[test]
fn quality_returns_aligned_exact_ids_and_summary_statistics() {
    let mesh = runmat_meshing_core::fixtures::canonical_tetrahedron_solver_mesh(ElementOrder::Tet4);
    let Value::Struct(quality) = quality_value(&mesh).expect("fixture quality") else {
        panic!("expected quality struct");
    };
    let Value::Tensor(ids) = quality.fields.get("element_ids").expect("element ids") else {
        panic!("expected integer id tensor");
    };

    assert!(
        matches!(ids.integer_storage(), Some(IntegerStorage::U64(values)) if values.as_slice() == [1])
    );
    let Some(Value::Num(total_volume)) = quality.fields.get("total_corner_volume_m3") else {
        panic!("expected total volume");
    };
    assert!((*total_volume - 1.0 / 6.0).abs() < 1.0e-15);
    assert!(quality.fields.contains_key("p05_corner_scaled_jacobian"));
    assert!(quality.fields.contains_key("p95_corner_aspect_ratio"));
}

#[test]
fn boundary_faces_preserve_topology_roles_adjacency_and_full_identity() {
    let Value::Struct(faces) = futures::executor::block_on(boundary_faces_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![tetrahedron_mesh_value()]),
    ))
    .expect("boundary faces") else {
        panic!("expected boundary face struct");
    };

    let Value::Cell(roles) = faces.fields.get("roles").expect("roles") else {
        panic!("expected role cell");
    };
    assert_eq!(roles.shape, [4, 1]);
    assert!(roles
        .data()
        .iter()
        .all(|role| role == &Value::String("exterior".to_string().into())));

    let Value::Cell(adjacency) = faces.fields.get("adjacent_element_ids").expect("adjacency")
    else {
        panic!("expected adjacency cell");
    };
    assert_eq!(adjacency.shape, [4, 1]);
    assert!(adjacency.data().iter().all(|ids| {
        matches!(
            ids,
            Value::Tensor(tensor)
                if matches!(
                    tensor.integer_storage(),
                    Some(IntegerStorage::U64(values)) if values.as_slice() == [1]
                )
        )
    }));

    let Value::Cell(provenance) = faces.fields.get("provenance").expect("provenance") else {
        panic!("expected provenance cell");
    };
    assert_eq!(provenance.shape, [4, 1]);
    let Value::Cell(first_face) = &provenance.data()[0] else {
        panic!("expected per-face provenance cell");
    };
    let Value::Struct(identity) = &first_face.data()[0] else {
        panic!("expected persistent identity struct");
    };
    assert_eq!(
        identity.fields.get("kind"),
        Some(&Value::String("face".into()))
    );
    assert_eq!(
        identity.fields.get("source_topology_id"),
        Some(&Value::String("face:0".into()))
    );
    assert!(identity.fields.contains_key("assembly_path"));
}

#[test]
fn regions_preserve_persistent_identity_components() {
    let Value::Cell(regions) = futures::executor::block_on(regions_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![tetrahedron_mesh_value()]),
    ))
    .expect("regions") else {
        panic!("expected region cell");
    };
    assert_eq!(regions.shape, [1, 1]);
    let Value::Struct(region) = &regions.data()[0] else {
        panic!("expected region struct");
    };
    assert_eq!(
        region.fields.get("id"),
        Some(&Value::String("region".into()))
    );
    assert_eq!(
        region.fields.get("kind"),
        Some(&Value::String("region".into()))
    );
    assert!(region.fields.contains_key("assembly_path"));
    assert_eq!(
        region.fields.get("element_count"),
        Some(&Value::Int(runmat_value::IntValue::U64(1)))
    );
}

#[cfg(feature = "plot-core")]
#[test]
fn solver_mesh_display_accepts_region_and_section_options() {
    let mesh = runmat_meshing_core::fixtures::canonical_tetrahedron_solver_mesh(ElementOrder::Tet4);
    let options = crate::meshing::SolverMeshFigureOptions {
        show_edges: true,
        regions: Some(["region".to_string()].into_iter().collect()),
        section_plane: Some([1.0, 0.0, 0.0, -0.25]),
    };

    let figure =
        crate::meshing::solver_mesh_figure(&mesh, "section", options).expect("section figure");
    assert_eq!(figure.title.as_deref(), Some("section"));
    assert_eq!(figure.len(), 2);
}

#[cfg(feature = "plot-core")]
#[test]
fn standard_mesh_dispatches_solver_meshes_through_object_protocol() {
    let handle = futures::executor::block_on(crate::call_builtin_async(
        "mesh",
        &[tetrahedron_mesh_value()],
    ))
    .expect("standard mesh should dispatch meshing.Mesh");
    assert!(matches!(handle.value(), Value::Num(value) if *value > 0.0));
}
