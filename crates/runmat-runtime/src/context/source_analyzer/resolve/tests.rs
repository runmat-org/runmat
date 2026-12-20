use super::*;

#[test]
fn bare_m_files_are_distinct_from_symbols_and_explicit_paths() {
    for name in ["source.m", "a.b.m", "a b.M"] {
        assert!(is_bare_m_filename(name), "{name}");
    }
    for name in [
        "source",
        "pkg.source",
        "./source.m",
        "sub/source.m",
        "C:\\source.m",
        "C:source.m",
        "~/source.m",
        "+pkg/source.m",
    ] {
        assert!(!is_bare_m_filename(name), "{name}");
    }
}
