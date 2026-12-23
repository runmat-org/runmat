use super::*;

#[test]
fn wildcard_segments_match_names() {
    let matches = |pattern: &str, name: &str| {
        segment_matches(
            &pattern.chars().collect::<Vec<_>>(),
            &name.chars().collect::<Vec<_>>(),
        )
    };
    assert!(matches("*.m", "a.m"));
    assert!(matches("*.m", ".m"));
    assert!(!matches("*.m", "a.p"));
    assert!(matches("a?c*", "abcde"));
    assert!(!matches("a?c", "ac"));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn wildcards_expand_under_a_canonical_root() {
    // On Windows a canonical root has the verbatim `\\?\` prefix; its
    // `?` must not act as a wildcard.
    let folder = tempfile::tempdir().unwrap();
    let root = std::fs::canonicalize(folder.path()).unwrap();
    std::fs::create_dir_all(root.join("src").join("sub")).unwrap();
    for name in ["a.txt", "b.txt", "c.m"] {
        std::fs::write(root.join("src").join(name), "x").unwrap();
    }
    std::fs::write(root.join("src").join("sub").join("d.txt"), "x").unwrap();
    let expand = |pattern: &str| {
        futures::executor::block_on(expand_file_patterns(&root, &[pattern.to_owned()]))
    };
    assert_eq!(
        expand("src/*.txt"),
        [
            root.join("src").join("a.txt"),
            root.join("src").join("b.txt")
        ]
    );
    assert_eq!(
        expand("src/**/*.txt"),
        [
            root.join("src").join("a.txt"),
            root.join("src").join("b.txt"),
            root.join("src").join("sub").join("d.txt"),
        ]
    );
    assert_eq!(expand("src/c.m"), [root.join("src").join("c.m")]);
}

#[test]
fn participation_needs_paths_and_no_opt_out() {
    let mut declared = BuildTaskIncremental::default();
    assert!(!declared.participates());
    declared.outputs.push("out.txt".into());
    assert!(declared.participates());
    declared.disabled = true;
    assert!(!declared.participates());
}
