use super::*;

#[test]
fn joins_with_the_platform_separator() {
    let separator = std::path::MAIN_SEPARATOR;
    assert_eq!(join(&["one", "two"]), format!("one{separator}two"));
}

#[test]
fn collapses_only_inner_separators_and_nonterminal_dots() {
    let separator = std::path::MAIN_SEPARATOR;
    let repeated = separator.to_string().repeat(2);
    assert_eq!(
        join(&["root", &format!("{repeated}folder{repeated}")]),
        format!("root{separator}folder{separator}")
    );
    assert_eq!(
        join(&[
            "root",
            &format!(".{separator}child"),
            &format!("..{separator}leaf{separator}.")
        ]),
        format!("root{separator}child{separator}..{separator}leaf{separator}.")
    );
    assert_eq!(
        join(&["root", &format!("{separator}child")]),
        format!("root{separator}child")
    );
    assert!(join(&[&format!("{repeated}server"), "share"]).starts_with(&repeated));
}
