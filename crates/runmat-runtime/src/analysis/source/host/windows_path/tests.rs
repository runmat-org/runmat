use super::*;

#[test]
fn source_containment_preserves_volume_share_and_directory_boundaries() {
    for (roots, paths) in [
        (
            [r"C:\project", r"\\?\C:\project"],
            [
                r"C:\project\models\main.fea",
                r"\\?\C:\project\models\main.fea",
            ],
        ),
        (
            [r"\\server\share\project", r"\\?\UNC\server\share\project"],
            [
                r"\\server\share\project\models\main.fea",
                r"\\?\UNC\server\share\project\models\main.fea",
            ],
        ),
    ] {
        for root in roots {
            for path in paths {
                assert_eq!(
                    strip_root(Path::new(path), Path::new(root)),
                    Some(Path::new(r"models\main.fea"))
                );
            }
        }
    }
    for path in [
        r"D:\project\main.fea",
        r"\\?\D:\project\main.fea",
        r"C:\project-other\main.fea",
        r"\\.\C:\project\main.fea",
    ] {
        assert!(
            strip_root(Path::new(path), Path::new(r"\\?\C:\project")).is_none(),
            "{path}"
        );
    }
    assert!(strip_root(
        Path::new(r"\\server\other\project\main.fea"),
        Path::new(r"\\?\UNC\server\share\project")
    )
    .is_none());
}
