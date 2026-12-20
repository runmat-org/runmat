use super::field_id_matches;

#[test]
fn matching_requires_an_exact_id_or_complete_dotted_suffix() {
    assert!(field_id_matches(
        "structural.displacement",
        "structural.displacement"
    ));
    assert!(field_id_matches("structural.displacement", "displacement"));
    assert!(!field_id_matches(
        "structural.nodal_displacement",
        "displacement"
    ));
    assert!(!field_id_matches("structural.displacement", "placement"));
    assert!(!field_id_matches("displacement", "structural.displacement"));
}
