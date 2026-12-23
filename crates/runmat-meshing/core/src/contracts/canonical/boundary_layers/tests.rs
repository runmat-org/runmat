use super::*;
use crate::{resolve_meshing_request, CanonicalMeshingContract, MeshingRequestSettings};
use runmat_geometry_core::{GeometryTolerancePolicy, PersistentEntityId};

fn tolerance() -> GeometryTolerancePolicy {
    GeometryTolerancePolicy {
        source_tolerance_m: runmat_types::physical::Length::new(0.0),
        absolute_floor_m: runmat_types::physical::Length::new(1.0e-12),
        model_relative_term: 1.0e-12,
        requested_deviation_m: runmat_types::physical::Length::new(1.0e-4),
        maximum_healing_displacement_m: runmat_types::physical::Length::new(1.0e-6),
    }
}

fn face(name: &str) -> PersistentEntityId {
    PersistentEntityId::new(PersistentEntityKind::Face, name.into(), Vec::new())
}

fn control(
    name: &str,
    region: &str,
    first: f64,
    growth: f64,
    layers: u32,
) -> MeshBoundaryLayerControl {
    MeshBoundaryLayerControl {
        control_id: name.into(),
        region_id: region.into(),
        first_height_m: first,
        growth,
        layers,
    }
}

fn request(controls: Vec<MeshBoundaryLayerControl>) -> MeshingRequest {
    resolve_meshing_request(
        tolerance(),
        MeshingRequestSettings {
            boundary_layers: controls,
            ..MeshingRequestSettings::default()
        },
    )
    .unwrap()
}

/// The size controls' resolution needs a topology; wall layers read only the named regions.
fn topology() -> runmat_geometry_core::ExactBRepTopology {
    let entity = |kind, name: &str| {
        serde_json::to_value(PersistentEntityId::new(kind, name.into(), Vec::new())).unwrap()
    };
    serde_json::from_value(serde_json::json!({
        "schema_version": 1,
        "root_assembly_id": entity(PersistentEntityKind::Assembly, "root"),
        "assemblies": [], "instances": [], "bodies": [], "lumps": [], "solids": [],
        "regions": [], "shells": [], "faces": [], "wires": [], "coedges": [], "edges": [],
        "vertices": [],
    }))
    .unwrap()
}

fn faces(names: &[&str]) -> NamedRegionEntities {
    NamedRegionEntities {
        target: MeshSizeControlTarget::Face,
        entity_ids: names.iter().map(|name| face(name)).collect(),
    }
}

#[test]
fn requests_without_layers_keep_their_identity_and_layers_change_it() {
    let plain = request(Vec::new());
    let value = serde_json::to_value(&plain).unwrap();
    assert!(value.get("boundary_layers").is_none());
    assert!(value["metric"].get("wall_layers").is_none());
    let layered = request(vec![control("walls", "wetted", 1.0e-4, 1.2, 8)]);
    let thicker = request(vec![control("walls", "wetted", 2.0e-4, 1.2, 8)]);
    let digests = [
        plain.canonical_digest().unwrap(),
        layered.canonical_digest().unwrap(),
        thicker.canonical_digest().unwrap(),
    ];
    assert_ne!(digests[0], digests[1]);
    assert_ne!(digests[1], digests[2]);
    assert_eq!(
        request(Vec::new()).canonical_encode().unwrap(),
        plain.canonical_encode().unwrap()
    );
}

#[test]
fn controls_reject_bad_values_duplicates_and_disorder() {
    for bad in [
        control("a", "r", 0.0, 1.2, 4),
        control("a", "r", 1.0e-4, 0.5, 4),
        control("a", "r", 1.0e-4, 2.1, 4),
        control("a", "r", 1.0e-4, 1.2, 0),
        control("a", "r", 1.0e-4, 1.2, 65),
        control("", "r", 1.0e-4, 1.2, 4),
    ] {
        assert!(validate_boundary_layers(&[bad]).is_err());
    }
    let same_region = [
        control("a", "r", 1.0e-4, 1.2, 4),
        control("b", "r", 1.0e-4, 1.2, 4),
    ];
    assert!(validate_boundary_layers(&same_region).is_err());
    let disordered = [
        control("b", "r", 1.0e-4, 1.2, 4),
        control("a", "s", 1.0e-4, 1.2, 4),
    ];
    assert!(validate_boundary_layers(&disordered).is_err());
}

#[test]
fn controls_resolve_to_one_wall_layer_per_face_and_the_thinner_first_height_wins() {
    let request = request(vec![
        control("inner", "bore", 5.0e-5, 1.3, 6),
        control("walls", "wetted", 1.0e-4, 1.2, 8),
    ]);
    let regions = BTreeMap::from([
        ("bore".to_string(), faces(&["f2"])),
        ("wetted".to_string(), faces(&["f1", "f2", "f3"])),
    ]);
    let (resolved, applied) = request
        .resolve_size_controls(&regions, &topology())
        .unwrap();
    assert!(applied.is_empty());
    let layers = &resolved.metric.wall_layers;
    assert_eq!(
        layers
            .iter()
            .map(|layer| layer.entity_id.clone())
            .collect::<Vec<_>>(),
        vec![face("f1"), face("f2"), face("f3")]
    );
    assert_eq!(layers[1].first_height_m, 5.0e-5);
    assert_eq!(layers[1].layers, 6);
    assert_eq!(layers[0].first_height_m, 1.0e-4);
    // Resolution is idempotent.
    let (again, _) = resolved
        .resolve_size_controls(&regions, &topology())
        .unwrap();
    assert_eq!(again, resolved);
    // Unknown and non-face regions are refused.
    let mut missing = regions.clone();
    missing.remove("bore");
    assert!(request
        .resolve_size_controls(&missing, &topology())
        .is_err());
    let mut solid = regions.clone();
    solid.get_mut("bore").unwrap().target = MeshSizeControlTarget::Solid;
    assert!(request.resolve_size_controls(&solid, &topology()).is_err());
}
