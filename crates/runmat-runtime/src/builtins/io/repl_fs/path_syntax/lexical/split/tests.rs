use super::*;

#[test]
fn dotfiles_and_trailing_folders_split_lexically() {
    let separator = std::path::MAIN_SEPARATOR;
    assert_eq!(
        split(&format!("home{separator}.profile")),
        ("home".into(), "".into(), ".profile".into())
    );
    assert_eq!(
        split(&format!("home{separator}work{separator}")),
        (format!("home{separator}work"), "".into(), "".into())
    );
}

#[test]
fn filenames_split_at_the_last_extension_separator() {
    assert_eq!(
        split("archive.part.tar"),
        ("".into(), "archive.part".into(), ".tar".into())
    );
    assert_eq!(split("README"), ("".into(), "README".into(), "".into()));
    assert_eq!(split(""), ("".into(), "".into(), "".into()));
}

#[test]
fn root_is_preserved() {
    let separator = std::path::MAIN_SEPARATOR;
    assert_eq!(
        split(&separator.to_string()),
        (separator.to_string(), "".into(), "".into())
    );
}

#[cfg(not(windows))]
#[test]
fn backslash_is_a_filename_character_on_unix() {
    assert_eq!(
        split(r"folder\name.txt"),
        ("".into(), r"folder\name".into(), ".txt".into())
    );
}
