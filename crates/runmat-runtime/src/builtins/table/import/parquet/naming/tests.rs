use super::*;

#[test]
fn modified_names_are_valid_and_fixed_by_physical_schema_order() {
    let long = "a".repeat(MATLAB_NAME_LENGTH_MAX);
    let long_invalid = format!("{long} one");
    let schema = [
        "a b",
        "a_b",
        "for",
        "keep_",
        "Properties",
        &long_invalid,
        &long,
    ];
    let choose = |selection: &[&str]| {
        project(
            schema.iter().copied(),
            &selection
                .iter()
                .map(|name| (*name).to_owned())
                .collect::<Vec<_>>(),
            ParquetVariableNamingRule::Modify,
        )
        .unwrap()
    };
    assert_eq!(
        choose(&["Properties", "a_b", "a b", "keep_", "for"]),
        ["x_Properties", "a_b", "a_b_2", "keep_", "x_for"],
    );
    assert_eq!(choose(&["a b"]), ["a_b_2"]);
    let long_selection = choose(&[&long_invalid, &long]);
    assert!(long_selection.iter().all(|name| is_valid_varname(name)));
    assert!(long_selection[0].ends_with("_2"));
    assert_eq!(long_selection[1], long);
    assert!(project(
        ["dup", "dup"].into_iter(),
        &["dup".to_owned()],
        ParquetVariableNamingRule::Preserve,
    )
    .is_err());
}
