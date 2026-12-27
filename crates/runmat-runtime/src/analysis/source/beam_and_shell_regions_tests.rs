use super::*;
use runmat_analysis_language::SourceDigest;
use runmat_geometry_core::{GeometryRegionCardinality, GeometryRegionRole};

fn region(
    id: &str,
    role: GeometryRegionRole,
    selector: GeometryRegionSelector,
) -> GeometryRegionDefinition {
    GeometryRegionDefinition {
        region_id: id.into(),
        role,
        selector,
        cardinality: GeometryRegionCardinality::OneOrMore,
    }
}

#[test]
fn regions_are_compared_by_the_names_in_the_file() {
    use GeometryRegionRole::{Edge, Face};
    let name = |name: &str| GeometryRegionSelector::Name(name.into());
    let ids = |ids: &[&str]| {
        GeometryRegionSelector::PersistentId(ids.iter().map(|id| id.to_string()).collect())
    };
    let definitions = [
        region("girder", Edge, name("Girder")),
        region("again", Edge, name("Girder")),
        region("top", Edge, name("Top")),
        region("ground", Edge, name("Ground")),
        region("plate", Face, name("Girder")),
        region("pair", Edge, ids(&["a", "b"])),
        region("one", Edge, ids(&["b"])),
        region("other", Edge, ids(&["c"])),
    ];
    let inspection = GeometryInspection {
        preview_extent_m: None,
        preview_measure: None,
        content_digest: SourceDigest([0; 32]),
        topology_digest: SourceDigest([0; 32]),
        capabilities: vec![GeometryInspectionCapability::AuthoredNames],
        exchange: None,
        resolved_units: None,
        unit_evidence: Default::default(),
        authored_names: Default::default(),
        shared_faces: Vec::new(),
        shared_names: vec![vec!["Girder".into(), "Top".into()]],
        closing_line_notice: None,
    };
    let known = Regions {
        definitions: &definitions,
        inspection: Some(&inspection),
    };
    for (first, second, shared) in [
        ("girder", "girder", Some(true)),
        ("girder", "again", Some(true)),
        ("girder", "top", Some(true)),
        ("girder", "ground", Some(false)),
        ("girder", "plate", Some(false)),
        ("pair", "one", Some(true)),
        ("one", "other", None),
        ("girder", "one", None),
        ("girder", "missing", None),
    ] {
        assert_eq!(
            known.share_an_entity(first, second),
            shared,
            "{first}, {second}"
        );
        assert_eq!(
            known.share_an_entity(second, first),
            shared,
            "{second}, {first}"
        );
    }
    // A host that can't read the names of the file doesn't decide by them.
    let unknown = Regions {
        definitions: &definitions,
        inspection: None,
    };
    assert_eq!(unknown.share_an_entity("girder", "ground"), None);
    assert_eq!(unknown.share_an_entity("girder", "again"), Some(true));
}
