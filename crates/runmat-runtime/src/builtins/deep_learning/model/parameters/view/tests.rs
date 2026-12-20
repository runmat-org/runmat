use super::*;

#[test]
fn metadata_comparison_uses_keys_and_values_not_hash_map_iteration_order() {
    let mut left = ObjectInstance::new(DeepLearningLayerKind::FullyConnected.class().owned());
    left.replace_dl_property("Name", Value::String("dense".into()))
        .expect("fixture property");
    left.replace_dl_property("Description", Value::String("projection".into()))
        .expect("fixture property");
    left.replace_dl_property("OutputSize", Value::Num(2.0))
        .expect("fixture property");
    left.replace_dl_property("InputSize", Value::Num(3.0))
        .expect("fixture property");
    left.replace_dl_property("Weights", Value::Num(1.0))
        .expect("fixture property");
    for _ in 0..32 {
        let mut right = ObjectInstance::new(left.class_name().clone());
        for (name, value) in left.properties().iter() {
            right
                .replace_dl_property(name, value.clone())
                .expect("fixture property");
        }
        right
            .replace_dl_property("Weights", Value::Num(9.0))
            .expect("fixture property");
        assert!(layer_metadata_matches(&left, &right));
        right
            .replace_dl_property("OutputSize", Value::Num(4.0))
            .expect("fixture property");
        assert!(!layer_metadata_matches(&left, &right));
        right
            .remove_dl_property("OutputSize")
            .expect("fixture removal");
        assert!(!layer_metadata_matches(&left, &right));
    }
}
