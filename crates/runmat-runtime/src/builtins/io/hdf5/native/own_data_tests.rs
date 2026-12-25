use super::*;
use hdf5::Extent;
use std::path::Path;

/// A folder with `other.h5`, which `write` may name from `file.h5`.
fn folder(write: impl FnOnce(&File)) -> tempfile::TempDir {
    let folder = tempfile::tempdir().unwrap();
    let other = File::create(folder.path().join("other.h5")).unwrap();
    other
        .new_dataset_builder()
        .with_data(&[7.0, 8.0])
        .create("x")
        .unwrap();
    drop(other);
    write(&File::create(folder.path().join("file.h5")).unwrap());
    folder
}

fn check(folder: &Path) -> Result<()> {
    check_group(&File::open(folder.join("file.h5")).unwrap())
}

#[test]
fn a_file_with_its_own_data_is_read() {
    let folder = folder(|file| {
        let group = file.create_group("group").unwrap();
        let values = [1.0, 2.0];
        file.new_dataset_builder()
            .with_data(&values)
            .create("whole")
            .unwrap();
        let packed = group.new_dataset::<f64>().chunk(2).deflate(3).shape(2);
        packed.create("packed").unwrap().write(&values).unwrap();
        file.link_hard("/group/packed", "again").unwrap();
    });
    assert_eq!(check(folder.path()), Ok(()));
}

#[test]
fn a_file_that_names_other_files_is_refused() {
    let external = folder(|file| {
        let group = file.create_group("group").unwrap();
        group.link_external("other.h5", "/x", "x").unwrap();
    });
    let soft = folder(|file| {
        file.new_dataset_builder()
            .with_data(&[1.0])
            .create("x")
            .unwrap();
        file.link_soft("/x", "y").unwrap();
    });
    let stored = folder(|file| {
        let data = file
            .new_dataset::<f64>()
            .shape(2)
            .external("other.bin", 0, 16);
        data.create("x").unwrap();
    });
    let assembled = folder(|file| {
        let data = file.new_dataset::<f64>().shape(2);
        data.virtual_map("other.h5", "x", Extent::fixed(2), .., Extent::fixed(2), ..)
            .create("x")
            .unwrap();
    });
    for (kind, folder) in [
        ("link to another file", external),
        ("link by name", soft),
        ("external storage", stored),
        ("virtual dataset", assembled),
    ] {
        let refused = check(folder.path()).expect_err(kind);
        assert!(
            refused.contains("from other files or through links"),
            "{kind}: {refused}"
        );
    }
}

#[test]
fn groups_in_a_circle_are_refused() {
    let folder = folder(|file| {
        file.create_group("group").unwrap();
        file.link_hard("/", "group/root").unwrap();
    });
    let refused = check(folder.path()).unwrap_err();
    assert!(refused.contains("64 deep"), "{refused}");
}

/// Other sessions read what they always did.
#[test]
fn only_a_computation_only_session_asks() {
    let folder = folder(|file| file.link_external("other.h5", "/x", "x").unwrap());
    assert!(check_file(&File::open(folder.path().join("file.h5")).unwrap()).is_ok());
}

/// `file.h5` in `folder` with the one place that holds `text` changed by `change`, which gets the
/// file's bytes and that place.
fn rewrite(folder: &Path, text: &[u8], change: impl FnOnce(&mut [u8], usize)) {
    let path = folder.join("file.h5");
    let mut bytes = std::fs::read(&path).unwrap();
    let places: Vec<_> = (0..bytes.len())
        .filter(|at| bytes[*at..].starts_with(text))
        .collect();
    assert_eq!(places.len(), 1, "{}", String::from_utf8_lossy(text));
    change(&mut bytes, places[0]);
    std::fs::write(path, bytes).unwrap();
}

/// A file names its compression by a number. The library would look for a program that knows
/// the number.
#[test]
fn a_compression_that_isnt_built_in_is_refused() {
    let folder = folder(|file| {
        let packed = file.new_dataset::<f64>().chunk(2).deflate(3).shape(2);
        packed.create("packed").unwrap();
    });
    assert_eq!(check(folder.path()), Ok(()));
    // The number, the length of the name, two settings, then the name.
    rewrite(folder.path(), b"deflate\0", |bytes, name| {
        assert_eq!(bytes[name - 8..name - 6], 1u16.to_le_bytes());
        bytes[name - 8..name - 6].copy_from_slice(&300u16.to_le_bytes());
    });
    let refused = check(folder.path()).unwrap_err();
    assert!(refused.contains("uses a compression"), "{refused}");
}

/// The library reads such a name as a path through another group.
#[test]
fn a_name_with_a_slash_is_refused() {
    let folder = folder(|file| {
        file.create_group("one_two").unwrap();
    });
    assert_eq!(check(folder.path()), Ok(()));
    rewrite(folder.path(), b"one_two\0", |bytes, name| {
        bytes[name + 3] = b'/'
    });
    let refused = check(folder.path()).unwrap_err();
    assert!(refused.contains("or through links"), "{refused}");
}
