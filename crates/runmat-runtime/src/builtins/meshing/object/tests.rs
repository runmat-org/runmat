use runmat_meshing_core::{fixtures, ElementOrder};

use super::*;

fn payload() -> MeshPayload {
    let artifact = fixtures::canonical_tetrahedron_solver_mesh(ElementOrder::Tet4);
    let evidence = fixtures::canonical_tetrahedron_meshing_evidence(&artifact);
    MeshPayload { artifact, evidence }
}

#[test]
fn mesh_object_round_trips_canonical_contracts() {
    let expected = payload();
    let value = mesh_object(expected.clone()).expect("mesh object");
    let actual = payload_from_value("test", &value).expect("canonical payload");

    assert_eq!(actual, expected);
}

#[test]
fn mesh_object_rejects_corrupted_canonical_bytes() {
    let mut value = mesh_object(payload()).expect("mesh object");
    let Value::Object(object) = std::mem::replace(&mut value, Value::Num(0.0)) else {
        panic!("expected meshing.Mesh object");
    };
    let mut object = object
        .into_unbounded_builder()
        .expect("ordinary mesh object can enter an explicit edit");
    object.insert(
        ARTIFACT_PROPERTY.to_string(),
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U8(vec![0xff]), vec![1, 1])
                .expect("invalid canonical bytes tensor"),
        ),
    );
    value = Value::Object(object.finish());

    let error = payload_from_value("test", &value).expect_err("corrupt payload must fail");
    assert!(error.to_string().contains("test"));
}
