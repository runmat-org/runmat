use super::*;
use crate::builtins::geometry::geometry_load_builtin;
use crate::execution::value_codec::{decode_inline_value, encode_inline_value};
use futures::executor::block_on;

fn asset() -> GeometryAsset {
    let tmp = tempfile::TempDir::new().unwrap();
    let path = tmp.path().join("fixture.stl");
    std::fs::write(
            &path,
            "solid fixture\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid fixture\n",
        )
        .unwrap();
    let value = block_on(geometry_load_builtin(
        Value::String(path.to_string_lossy().to_string().into()),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect("fixture geometry should load");
    let mut asset = geometry_asset_from_value_with_error(
        &value,
        GEOMETRY_REGION_NAME,
        &GEOMETRY_REGION_ERROR_INPUT,
    )
    .expect("fixture asset should decode");
    asset.geometry_id = "fixture".into();
    asset.revision = 7;
    asset.regions = vec![
        Region {
            region_id: "face:1".into(),
            name: "Base".into(),
            tag: Some("support".into()),
            cad_ownership: None,
        },
        Region {
            region_id: "face:2".into(),
            name: "Load".into(),
            tag: Some("pressure".into()),
            cad_ownership: None,
        },
    ];
    asset
}

#[test]
fn resolves_id_name_and_tag_to_a_revision_bound_value() {
    let asset = asset();
    for selector in ["face:1", "id:face:1", "name:Base", "tag:support"] {
        let region = resolve_region(&asset, selector).expect("region should resolve");
        assert_eq!(region.region_id, "face:1");
    }
    let value = region_to_value(&asset, &asset.regions[0]).expect("region value");
    let reference = region_ref_from_value(GEOMETRY_REGION_NAME, &value).expect("region ref");
    assert_eq!(reference.geometry_id, "fixture");
    assert_eq!(reference.geometry_revision, 7);
    assert_eq!(reference.region_id, "face:1");
    assert_eq!(reference.name, "Base");
    assert_eq!(reference.tag.as_deref(), Some("support"));
    assert_eq!(
        decode_inline_value(&encode_inline_value(&value).expect("encode")).expect("decode"),
        value
    );
}

#[test]
fn binding_reports_input_errors_with_the_region_identifier() {
    for args in [
        vec![Value::Num(1.0), Value::String("face:1".into())],
        vec![Value::String("only one argument".into())],
    ] {
        let error = block_on(geometry_region_binding(
            crate::builtins::common::test_support::builtin_arguments(args),
        ))
        .expect_err("invalid input");
        assert_eq!(
            error.identifier(),
            Some("RunMat:geometry:region:InvalidInput")
        );
    }
    let tmp = tempfile::TempDir::new().unwrap();
    let path = tmp.path().join("fixture.stl");
    std::fs::write(
            &path,
            "solid fixture\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid fixture\n",
        )
        .unwrap();
    let asset = block_on(geometry_load_builtin(
        Value::String(path.to_string_lossy().to_string().into()),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("fixture geometry should load");
    let error = block_on(geometry_region_binding(
        crate::builtins::common::test_support::builtin_arguments(vec![
            asset.clone(),
            Value::Num(3.0),
        ]),
    ))
    .expect_err("numeric selector");
    assert_eq!(
        error.identifier(),
        Some("RunMat:geometry:region:InvalidInput")
    );
    let region = block_on(geometry_region_binding(
        crate::builtins::common::test_support::builtin_arguments(vec![
            asset,
            Value::String("tag:mesh_default".into()),
        ]),
    ))
    .expect("tag selector");
    assert!(
        matches!(&region, Value::Object(object) if object.class_name().is(runmat_builtins::GEOMETRY_REGION_CLASS))
    );
}

#[test]
fn rejects_missing_ambiguous_and_unknown_prefixed_selectors() {
    let mut asset = asset();
    asset.regions[1].name = "Base".into();
    assert!(resolve_region(&asset, "Base")
        .unwrap_err()
        .message()
        .contains("matched 2 regions"));
    assert!(resolve_region(&asset, "missing").is_err());
    assert!(resolve_region(&asset, "label:Base").is_err());
}
