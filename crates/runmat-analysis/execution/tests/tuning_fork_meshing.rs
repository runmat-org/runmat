//! The tuning-fork example (docs/simulation/examples/geometry/tuning-fork.step, meshed with the
//! example's quadratic tetrahedra at 30 mm and 0.1 mm deviation) meshes through the
//! imported-source path under the bundled OCCT.
//!
//! The 0.7.3 CLI and Desktop failed this study at volume meshing with a shape target of 1.0. A
//! study resolves its mesh request while its run's usage ledger is installed, and that first
//! request derives the process-wide Tet10 shape floor. When the ledger refused the derivation's
//! work, the floor became 1.0 instead of about 3.2e-3. A flat element on the convex edge near a
//! tine tip, which the volume keeps at the real floor, then had no admissible repair. This test
//! derives the floor first under a refusing ledger, as that study did, and then meshes.
#![cfg(feature = "occt-native")]

use runmat_analysis_execution::{mesh_imported_source_serial, ImportedSourceMeshingRequest};
use runmat_execution_artifact::{
    cache::MemoryObjectStore, object::ObjectInventoryLimits, LogicalObject, ObjectNamespace,
};
use runmat_meshing_core::{
    ElementOrder, MeshingExecutionCeilings, NeverCancelled, PlatformBuildIdentity, StableDigest,
};
use runmat_meshing_execution::NoopMeshingProgress;
use runmat_simulation_usage::{OperationCount, UsageContext, UsageLedger};

const INVENTORY: ObjectInventoryLimits = ObjectInventoryLimits {
    max_objects: 100_000,
    max_object_bytes: 1 << 30,
    max_total_bytes: 4 << 30,
};

/// Elements of this mesh under the bundled OCCT 7.8.1 on Linux x86_64 and macOS arm64; the 0.7.3
/// release candidates, linked to OCCT 7.9.3, meshed the example to the same count.
const MEASURED_ELEMENTS: usize = 6_723;

#[test]
fn the_tuning_fork_example_meshes_after_a_refusing_ledger_derived_the_shape_floor() {
    // The first derivation of the Tet10 floor in this process runs under a ledger with no
    // grant; the floor must not depend on it.
    let refusing = UsageContext::new(std::sync::Arc::new(
        UsageLedger::new(OperationCount::from_operations(1), OperationCount::ZERO).unwrap(),
    ));
    let floor = refusing
        .run_sync(|| runmat_meshing_core::assembly_minimum_scaled_jacobian(ElementOrder::Tet10));

    let bytes = include_bytes!("../../../../docs/simulation/examples/geometry/tuning-fork.step");
    let source = LogicalObject::new(
        ObjectNamespace::InputValue,
        "input/exact-cad-source",
        "application/octet-stream",
        bytes.to_vec(),
    )
    .unwrap();
    let mut request: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/prism-imported-meshing-request.json")).unwrap();
    request["expected_source_digest"] = serde_json::to_value(source.descriptor.digest).unwrap();
    request["source"] = serde_json::to_value(&source).unwrap();
    request["source_name"] = "tuning-fork.step".into();
    let mut request: ImportedSourceMeshingRequest = serde_json::from_value(request).unwrap();
    request.import_options.source_units = Some(runmat_geometry_core::LengthUnit::Millimeter);
    request.import_options.source_units_authority =
        runmat_geometry_io::SourceUnitsAuthority::Authored;
    request.settings.element_order = ElementOrder::Tet10;
    request.settings.target_edge_length_m = runmat_types::physical::Length::new(0.03);
    request.settings.maximum_chordal_deviation_m = runmat_types::physical::Length::new(1.0e-4);
    let ceilings = MeshingExecutionCeilings::for_host(16 << 30, &request.settings.limits);
    let mut store = MemoryObjectStore::new(INVENTORY).unwrap();
    let result = mesh_imported_source_serial(
        request,
        &mut store,
        &runmat_geometry_io::GeometryImportContext::default(),
        ceilings,
        PlatformBuildIdentity {
            capability_cohort: "native-serial-occt-test".into(),
            target_triple: "native-test".into(),
            build_digest: StableDigest::from_bytes([1; 32]),
            exact_kernel_abi: runmat_geometry_io::native_exact_kernel_abi(),
        },
        INVENTORY,
        &NeverCancelled,
        &mut NoopMeshingProgress,
    )
    .unwrap_or_else(|error| {
        panic!("the tuning fork (Tet10 floor {floor}) failed to mesh: {error}")
    });
    assert!(floor < 1.0e-2, "Tet10 floor {floor}");
    let elements = result.artifact.topology.volume_elements.len();
    eprintln!(
        "{:?}: {} nodes, {elements} elements",
        runmat_geometry_io::native_exact_kernel_abi(),
        result.artifact.topology.nodes.len()
    );
    // A tenth either way admits ordinary sizing changes and catches a volume that over-refines
    // to meet a wrong shape target.
    assert!(
        (MEASURED_ELEMENTS * 9 / 10..=MEASURED_ELEMENTS * 11 / 10).contains(&elements),
        "{elements} elements, measured {MEASURED_ELEMENTS}"
    );
}
