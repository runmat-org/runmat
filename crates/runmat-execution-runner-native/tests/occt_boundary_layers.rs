#![cfg(feature = "occt-native")]
//! Graded wall layers on a pipe: the meshing fixture's 1 m radius, 2 m long cylinder, read as
//! the fluid volume of a pipe whose curved face is the wall. A `boundary_layer` control on that
//! face asks for cells `first_height` tall against it, growing by `growth` for `layers` layers.

use std::collections::{BTreeMap, HashMap};

use runmat_execution::{Digest, ProgramEnvironment, ProgramRevision};
use runmat_execution_artifact::cache::{CacheExport, FilesystemObjectStore};
use runmat_execution_artifact::object::ObjectInventoryLimits;
use runmat_execution_artifact::ArtifactAccess;
use runmat_execution_runner_native::native_meshing_kernel_dispatcher;
use runmat_geometry_io::{
    import_exact_cad, ExactCadImportOptions, GeometryFormat, GeometryImportContext,
};
use runmat_meshing_core::{
    CacheAdmissionDecision, ElementOrder, MeshBoundaryLayerControl, MeshSizeControlTarget,
    MeshingChunkPolicy, MeshingRequestSettings, NamedRegionEntities, NeverCancelled,
    PersistentEntityId, PlatformBuildIdentity, SharedSolverMeshTopology, SolverMeshTopology,
    StableDigest,
};
use runmat_meshing_execution::{
    execute_exact_meshing_dag, prepare_exact_geometry_input, prepare_exact_geometry_objects,
    ExactMeshingDagRun, MeshingRunEvidenceContext, NoopMeshingProgress, SerialExactMeshingExecutor,
};

const CYLINDER: &[u8] =
    include_bytes!("../../runmat-geometry/io/tests/fixtures/meshing_cylinder.brep");
const RADIUS_M: f64 = 1.0;
const TARGET_M: f64 = 0.5;
const FIRST_HEIGHT_M: f64 = 0.08;
const GROWTH: f64 = 1.25;
const LAYERS: u32 = 4;

/// Tet4 elements of the layered pipe, measured on fea/075-flowmesh (mean first-cell height
/// 0.0818 m, layer growth 1.25 / 1.28 / 1.22).
const LAYERED_MEASURED_ELEMENTS: usize = 22_042;

#[test]
fn a_pipe_wall_takes_graded_layers_of_the_requested_first_height() {
    let plain = mesh_pipe(false, None);
    let layered = mesh_pipe(true, None);
    let wall = &layered.wall;
    let topology = &layered.topology;
    let stats = LayerStats::measure(topology, wall);
    eprintln!(
        "pipe: plain {} elements, layered {} elements; {stats:#?}",
        plain.topology.volume_elements.len(),
        topology.volume_elements.len()
    );
    stats.assert_consistent();
    // Cells standing on the wall are the requested height, on average.
    let height_error = stats.mean_wall_height_m / FIRST_HEIGHT_M - 1.0;
    assert!(
        height_error.abs() <= 0.2,
        "mean first-cell height {} m for a requested {FIRST_HEIGHT_M} m",
        stats.mean_wall_height_m
    );
    // Each layer's cells are `growth` times the size of the layer below (within 25 %).
    for (layer, ratio) in stats.layer_growth.iter().enumerate() {
        assert!(
            (ratio / GROWTH - 1.0).abs() <= 0.25,
            "layer {} grew by {ratio}, requested {GROWTH}",
            layer + 1
        );
    }
    assert!(stats.minimum_dihedral_degrees >= 5.0 - 1.0e-9);
    assert!(topology.volume_elements.len() > plain.topology.volume_elements.len());
    let ceiling = LAYERED_MEASURED_ELEMENTS * 5 / 4;
    assert!(
        topology.volume_elements.len() <= ceiling,
        "layered pipe meshed to {} elements, above {ceiling}",
        topology.volume_elements.len()
    );
}

/// The layered pipe with a 70 degree non-orthogonality cap: the repair lowers the worst faces
/// and keeps the dihedral floor; without a cap the mesh is the one pinned above.
#[test]
fn a_non_orthogonality_cap_repairs_the_layered_pipe() {
    let start = std::time::Instant::now();
    let base = mesh_pipe(true, None);
    let base_seconds = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    let capped = mesh_pipe(true, Some(70.0));
    let capped_seconds = start.elapsed().as_secs_f64();
    let report = |meshed: &Meshed| {
        let index = meshed
            .topology
            .nodes
            .iter()
            .enumerate()
            .map(|(position, node)| (node.node_id, position as u32))
            .collect::<HashMap<_, _>>();
        let points = meshed
            .topology
            .nodes
            .iter()
            .map(|node| node.coordinates_m.canonical_value())
            .collect::<Vec<_>>();
        let cells = meshed
            .topology
            .volume_elements
            .iter()
            .map(|element| std::array::from_fn(|corner| index[&element.node_ids[corner]]))
            .collect::<Vec<[u32; 4]>>();
        runmat_meshing_core::tetrahedron_face_orthogonality(&points, &cells)
    };
    let (before, after) = (report(&base), report(&capped));
    let layers = LayerStats::measure(&capped.topology, &capped.wall);
    eprintln!(
        "pipe cap 70: {} -> {} elements, {base_seconds:.1} s -> {capped_seconds:.1} s\nbefore {before:#?}\nafter {after:#?}\nlayers {layers:#?}",
        base.topology.volume_elements.len(),
        capped.topology.volume_elements.len(),
    );
    layers.assert_consistent();
    assert_eq!(
        base.topology.volume_elements.len(),
        capped.topology.volume_elements.len()
    );
    assert!(after.maximum_degrees <= before.maximum_degrees);
    assert!(after.faces_over_70_degrees < before.faces_over_70_degrees);
    assert!(layers.minimum_dihedral_degrees >= 5.0 - 1.0e-9);
}

struct Meshed {
    topology: SharedSolverMeshTopology,
    wall: PersistentEntityId,
}

fn mesh_pipe(layers: bool, cap: Option<f64>) -> Meshed {
    let imported = import_exact_cad(
        "meshing_cylinder.brep",
        CYLINDER,
        GeometryFormat::Brep,
        &ExactCadImportOptions {
            source_units: Some(runmat_geometry_core::LengthUnit::Meter),
            ..ExactCadImportOptions::default()
        },
        &GeometryImportContext::new(),
    )
    .unwrap();
    // The pipe wall is the cylinder's one periodic face; the two caps are the inlet and outlet.
    let walls = imported
        .topology
        .faces
        .iter()
        .filter(|face| face.periodic_u || face.periodic_v)
        .map(|face| face.id.clone())
        .collect::<Vec<_>>();
    assert_eq!(walls.len(), 1);
    let wall = walls[0].clone();
    let document = imported.geometry_document().unwrap();
    let limits = ObjectInventoryLimits::default();
    let access = ArtifactAccess {
        authorization_scope: "occt-boundary-layer-pipe".into(),
        encryption_context: Digest::sha256(b"occt-boundary-layer-pipe"),
    };
    let geometry_objects = prepare_exact_geometry_objects(
        document.clone(),
        imported.topology,
        imported.evaluators,
        Some(imported.representation),
        imported.healing_report,
        limits,
    )
    .unwrap();
    let geometry = prepare_exact_geometry_input(geometry_objects, access.clone(), limits).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let mut store = FilesystemObjectStore::open(directory.path().join("objects"), 2 << 30).unwrap();
    for object in &geometry.geometry_objects().objects {
        store.write_verified(object).unwrap();
    }
    let boundary_layers = if layers {
        vec![MeshBoundaryLayerControl {
            control_id: "wall".into(),
            region_id: "pipe_wall".into(),
            first_height_m: FIRST_HEIGHT_M,
            growth: GROWTH,
            layers: LAYERS,
        }]
    } else {
        Vec::new()
    };
    let request = runmat_meshing_core::resolve_meshing_request(
        document.tolerance,
        MeshingRequestSettings {
            element_order: ElementOrder::Tet4,
            deterministic_seed: 7,
            target_edge_length_m: runmat_types::physical::Length::new(TARGET_M),
            maximum_chordal_deviation_m: runmat_types::physical::Length::new(0.05),
            boundary_layers,
            maximum_non_orthogonality_degrees: cap,
            ..MeshingRequestSettings::default()
        },
    )
    .unwrap();
    let named_regions = BTreeMap::from([(
        "pipe_wall".to_string(),
        NamedRegionEntities {
            target: MeshSizeControlTarget::Face,
            entity_ids: vec![wall.clone()],
        },
    )]);
    let mut progress = NoopMeshingProgress;
    let mut executor = SerialExactMeshingExecutor {
        store: &mut store,
        kernel: &native_meshing_kernel_dispatcher(),
        cancellation: &NeverCancelled,
        progress: &mut progress,
        chunk_policy: MeshingChunkPolicy {
            maximum_chunk_bytes: 16 << 20,
            maximum_records_per_chunk: 65_536,
            maximum_total_encoded_bytes: 2 << 30,
        },
        inventory_limits: limits,
    };
    let result = execute_exact_meshing_dag(
        ExactMeshingDagRun {
            geometry: &geometry,
            ceilings: runmat_meshing_core::MeshingExecutionCeilings::PORTABLE_DEFAULT,
            request,
            artifact_access: access,
            capability_cohort: Some("occt-native-corpus".into()),
            program_revision: revision(),
            preferred_edges_per_partition: 64,
            preferred_faces_per_partition: 16,
            inventory_limits: limits,
            evidence: MeshingRunEvidenceContext {
                platform: PlatformBuildIdentity {
                    capability_cohort: "occt-native-corpus".into(),
                    target_triple: std::env::consts::ARCH.into(),
                    build_digest: StableDigest::from_bytes([73; 32]),
                    exact_kernel_abi: document.source.kernel_version.clone(),
                },
                sizing: Vec::new(),
                cache_admission: CacheAdmissionDecision::Admitted,
            },
            named_regions,
        },
        &mut executor,
    )
    .unwrap();
    Meshed {
        topology: result.artifact.topology,
        wall,
    }
}

type Point = [f64; 3];

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: Point) -> f64 {
    dot(a, a).sqrt()
}
fn centroid(points: &[Point]) -> Point {
    let n = points.len() as f64;
    std::array::from_fn(|axis| points.iter().map(|point| point[axis]).sum::<f64>() / n)
}
/// Distance from the pipe wall (the cylinder of radius `RADIUS_M` about the z axis).
fn wall_distance(point: Point) -> f64 {
    RADIUS_M - (point[0] * point[0] + point[1] * point[1]).sqrt()
}

#[derive(Debug)]
struct LayerStats {
    wall_cells: usize,
    mean_wall_height_m: f64,
    minimum_wall_height_m: f64,
    maximum_wall_height_m: f64,
    /// Mean edge length of the cells whose centroid lies in each layer.
    layer_mean_edge_m: Vec<f64>,
    /// Ratio of each layer's mean edge to the layer below.
    layer_growth: Vec<f64>,
    minimum_dihedral_degrees: f64,
    /// Faces between two cells inside the layers, and those over 60 and 70 degrees.
    layer_faces: usize,
    layer_faces_over_60: usize,
    layer_faces_over_70: usize,
    layer_maximum_non_orthogonality_degrees: f64,
}

impl LayerStats {
    /// Checks that the measured layer statistics describe one consistent layered mesh: cells
    /// stand on the wall with positive heights bracketing the mean, every layer has a mean edge
    /// and a growth ratio to the layer below, and the counts of steep layer faces nest.
    fn assert_consistent(&self) {
        assert!(self.wall_cells > 0, "no cells stand on the wall");
        assert!(
            0.0 < self.minimum_wall_height_m
                && self.minimum_wall_height_m <= self.mean_wall_height_m
                && self.mean_wall_height_m <= self.maximum_wall_height_m,
            "wall heights {} <= {} <= {} m",
            self.minimum_wall_height_m,
            self.mean_wall_height_m,
            self.maximum_wall_height_m
        );
        assert_eq!(self.layer_growth.len() + 1, self.layer_mean_edge_m.len());
        assert!(self.layer_mean_edge_m.iter().all(|edge| *edge > 0.0));
        assert!(self.layer_faces > 0, "no faces between two layer cells");
        assert!(self.layer_faces_over_70 <= self.layer_faces_over_60);
        assert!(self.layer_faces_over_60 <= self.layer_faces);
        assert!(
            (0.0..90.0).contains(&self.layer_maximum_non_orthogonality_degrees),
            "layer non-orthogonality {} degrees",
            self.layer_maximum_non_orthogonality_degrees
        );
    }

    fn measure(topology: &SolverMeshTopology, wall: &PersistentEntityId) -> Self {
        let position = topology
            .nodes
            .iter()
            .map(|node| (node.node_id, node.coordinates_m.canonical_value()))
            .collect::<HashMap<_, _>>();
        let cells = topology
            .volume_elements
            .iter()
            .map(|element| {
                let corners: [Point; 4] =
                    std::array::from_fn(|corner| position[&element.node_ids[corner]]);
                (
                    element.element_id,
                    (element.node_ids[..4].to_vec(), corners),
                )
            })
            .collect::<HashMap<_, _>>();
        // First-cell heights: the opposite corner's distance from each wall triangle's plane.
        let mut heights = Vec::new();
        for face in &topology.boundary_faces {
            if !face.provenance.contains(wall) {
                continue;
            }
            let triangle: [Point; 3] =
                std::array::from_fn(|corner| position[&face.node_ids[corner]]);
            let normal = cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0]));
            for element in &face.adjacent_volume_element_ids {
                let (nodes, corners) = &cells[element];
                let apex = nodes
                    .iter()
                    .position(|node| !face.node_ids[..3].contains(node))
                    .unwrap();
                heights.push(dot(sub(corners[apex], triangle[0]), normal).abs() / norm(normal));
            }
        }
        // Layer bounds: layer k spans first * (g^k - 1) / (g - 1) to the next.
        let bound = |k: u32| FIRST_HEIGHT_M * (GROWTH.powi(k as i32) - 1.0) / (GROWTH - 1.0);
        let mut sums = vec![(0.0, 0usize); LAYERS as usize];
        let mut minimum_dihedral = f64::INFINITY;
        for (_, corners) in cells.values() {
            minimum_dihedral = minimum_dihedral.min(minimum_dihedral_degrees(corners));
            let distance = wall_distance(centroid(corners));
            if let Some(layer) =
                (0..LAYERS).find(|k| distance >= bound(*k) && distance < bound(k + 1))
            {
                let mut edges = 0.0;
                for a in 0..4 {
                    for b in a + 1..4 {
                        edges += norm(sub(corners[a], corners[b]));
                    }
                }
                sums[layer as usize].0 += edges / 6.0;
                sums[layer as usize].1 += 1;
            }
        }
        let layer_mean_edge_m = sums
            .iter()
            .map(|(sum, count)| sum / (*count).max(1) as f64)
            .collect::<Vec<_>>();
        let layer_growth = layer_mean_edge_m
            .windows(2)
            .map(|pair| pair[1] / pair[0])
            .collect();
        // Face non-orthogonality between neighboring cells whose shared face lies in the layers.
        let mut faces = HashMap::<[u64; 3], Vec<u64>>::new();
        for (id, (nodes, _)) in &cells {
            for skip in 0..4 {
                let mut key = [0u64; 3];
                let mut slot = 0;
                for (index, node) in nodes.iter().enumerate() {
                    if index != skip {
                        key[slot] = *node;
                        slot += 1;
                    }
                }
                key.sort_unstable();
                faces.entry(key).or_default().push(*id);
            }
        }
        let thickness = bound(LAYERS);
        let (mut layer_faces, mut over_60, mut over_70, mut worst) = (0, 0, 0, 0.0_f64);
        for (key, owners) in &faces {
            let [left, right] = owners.as_slice() else {
                continue;
            };
            let triangle = key.map(|node| position[&node]);
            if wall_distance(centroid(&triangle)) > thickness {
                continue;
            }
            let normal = cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0]));
            let join = sub(centroid(&cells[right].1), centroid(&cells[left].1));
            let cosine = (dot(normal, join) / (norm(normal) * norm(join)))
                .abs()
                .min(1.0);
            let angle = cosine.acos().to_degrees();
            layer_faces += 1;
            over_60 += usize::from(angle > 60.0);
            over_70 += usize::from(angle > 70.0);
            worst = worst.max(angle);
        }
        Self {
            wall_cells: heights.len(),
            mean_wall_height_m: heights.iter().sum::<f64>() / heights.len().max(1) as f64,
            minimum_wall_height_m: heights.iter().copied().fold(f64::INFINITY, f64::min),
            maximum_wall_height_m: heights.iter().copied().fold(0.0, f64::max),
            layer_mean_edge_m,
            layer_growth,
            minimum_dihedral_degrees: minimum_dihedral,
            layer_faces,
            layer_faces_over_60: over_60,
            layer_faces_over_70: over_70,
            layer_maximum_non_orthogonality_degrees: worst,
        }
    }
}

/// Smallest interior dihedral angle of a tetrahedron.
fn minimum_dihedral_degrees(corners: &[Point; 4]) -> f64 {
    let mut minimum = f64::INFINITY;
    for a in 0..4 {
        for b in a + 1..4 {
            let others = (0..4).filter(|k| *k != a && *k != b).collect::<Vec<_>>();
            let axis = sub(corners[b], corners[a]);
            let project = |point: Point| {
                let offset = sub(point, corners[a]);
                let along = dot(offset, axis) / dot(axis, axis);
                sub(offset, axis.map(|value| value * along))
            };
            let (u, v) = (project(corners[others[0]]), project(corners[others[1]]));
            let cosine = (dot(u, v) / (norm(u) * norm(v))).clamp(-1.0, 1.0);
            minimum = minimum.min(cosine.acos().to_degrees());
        }
    }
    minimum
}

fn revision() -> ProgramRevision {
    ProgramRevision::new(
        Digest::sha256(b"occt-boundary-layer-graph"),
        Digest::sha256(b"occt-boundary-layer-source"),
        ProgramEnvironment::new(
            1,
            1,
            Digest::sha256(b"occt-boundary-layer-runtime"),
            Digest::sha256(b"occt-boundary-layer-catalog"),
            "matlab",
        )
        .unwrap(),
    )
    .unwrap()
}
