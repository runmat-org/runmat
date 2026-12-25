use super::*;
use std::convert::TryFrom;

#[test]
fn directory_output_adds_one_platform_separator() {
    let path = Path::new("runmat_tempdir_unit_path");
    let value = character_directory(path).expect("directory output");
    let text = String::try_from(&value).expect("character row");
    assert!(text.ends_with(std::path::MAIN_SEPARATOR));
    assert_eq!(
        text.trim_end_matches(std::path::MAIN_SEPARATOR),
        path.to_string_lossy()
    );
}

#[test]
fn directory_output_rejects_an_empty_path() {
    assert!(character_directory(Path::new("")).is_none());
}
