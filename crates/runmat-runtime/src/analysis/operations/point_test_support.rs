//! Shared fixtures for the point-operation tests: a one-tetrahedron solver mesh saved to a file
//! and a run whose fields are chosen by the test.
use super::super::*;
use runmat_analysis_core::{AnalysisFieldLayout, FieldLocation, ObservationQuantity};
use runmat_meshing_core::{CanonicalMeshingContract, ElementOrder};

pub(super) struct PointFixture {
    pub(super) _host: super::super::tests::AnalysisTestHost,
    pub(super) directory: tempfile::TempDir,
    pub(super) mesh_path: String,
    pub(super) mesh: runmat_meshing_core::SolverMeshArtifact,
    pub(super) nodes: Vec<[f64; 3]>,
    pub(super) run: AnalysisRunResult,
}

/// A linear field in physical coordinates: f(x) = 2 + 3x - 5y + 7z.
pub(super) fn linear(p: [f64; 3]) -> f64 {
    2.0 + 3.0 * p[0] - 5.0 * p[1] + 7.0 * p[2]
}

pub(super) fn point_fixture(order: ElementOrder) -> PointFixture {
    let host = super::super::tests::analysis_test_guard();
    let directory = tempfile::tempdir().unwrap();
    let mesh = runmat_meshing_core::fixtures::canonical_tetrahedron_solver_mesh(order);
    let mesh_path = directory.path().join("mesh.cbor");
    runmat_filesystem::write(mesh_path.clone(), mesh.canonical_encode().unwrap()).unwrap();
    let nodes: Vec<[f64; 3]> = mesh
        .topology
        .nodes
        .iter()
        .map(|node| node.coordinates_m.canonical_value())
        .collect();
    let mut run = analysis_run_linear_static_with_options(
        &super::super::tests::sample_model(),
        ComputeBackend::Cpu,
        AnalysisRunOptions::default(),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    run.run_id = format!("run_point_fixture_{}", nodes.len());
    let node_count = nodes.len();
    run.run.fields = vec![
        AnalysisField::host_f64(
            "probe.temperature",
            AnalysisFieldLayout::scalar(ObservationQuantity::Temperature, FieldLocation::Node),
            vec![node_count],
            nodes.iter().map(|p| linear(*p)).collect(),
        ),
        AnalysisField::host_f64(
            "probe.displacement",
            AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
            vec![node_count, 3],
            nodes
                .iter()
                .flat_map(|p| [p[0], 2.0 * p[1], -p[2] + 1.0])
                .collect(),
        ),
        AnalysisField::host_f64(
            "probe.von_mises",
            AnalysisFieldLayout::scalar(
                ObservationQuantity::VonMisesStress,
                FieldLocation::Element,
            ),
            vec![1],
            vec![4.5e6],
        ),
        AnalysisField::host_f64(
            "probe.stress",
            AnalysisFieldLayout::symmetric_tensor3(
                ObservationQuantity::Stress,
                FieldLocation::Element,
            ),
            vec![1, 6],
            vec![1.0e6, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        AnalysisField::host_f64(
            "probe.six_components",
            AnalysisFieldLayout::symmetric_tensor3(
                ObservationQuantity::Stress,
                FieldLocation::Element,
            ),
            // The published order: xx, yy, zz, yz, xz, xy.
            vec![1, 6],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ),
        AnalysisField::host_f64(
            "probe.ip_von_mises",
            AnalysisFieldLayout::scalar(
                ObservationQuantity::VonMisesStress,
                FieldLocation::IntegrationPoint,
            ),
            vec![4],
            vec![1.0, 2.0, 3.0, 6.0],
        ),
    ];
    PointFixture {
        _host: host,
        directory,
        mesh_path: mesh_path.display().to_string(),
        mesh,
        nodes,
        run,
    }
}

impl PointFixture {
    /// Save the run in a filesystem result store and open that store.
    pub(super) fn save(&self) -> std::path::PathBuf {
        let root = self.directory.path().join("results");
        let store = storage::FilesystemAnalysisArtifactStore::new(root.clone());
        storage::AnalysisArtifactStore::persist_run(&store, &self.run).unwrap();
        self.reopen(&root);
        root
    }

    /// Open the saved store again, as a new session does.
    pub(super) fn reopen(&self, root: &std::path::Path) {
        storage::configure_artifact_store(storage::AnalysisArtifactStoreConfig::Filesystem {
            root: root.to_path_buf(),
        })
        .unwrap();
    }
}
