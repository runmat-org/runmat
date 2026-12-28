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
    assert!(refused.contains("contains itself"), "{refused}");
}

#[test]
fn groups_deeper_than_the_limit_are_refused() {
    let nested = |depth: usize| {
        folder(|file| {
            let path = vec!["g"; depth].join("/");
            file.create_group(&path).unwrap();
        })
    };
    assert_eq!(check(nested(MAX_DEPTH).path()), Ok(()));
    let refused = check(nested(MAX_DEPTH + 1).path()).unwrap_err();
    assert!(refused.contains("64 deep"), "{refused}");

    // Also when a link leads to the lower groups first, so that they are checked already.
    let both = folder(|file| {
        let path = ["g"; MAX_DEPTH + 1].join("/");
        file.create_group(&path).unwrap();
        file.link_hard(&["g"; 9].join("/"), "a").unwrap();
    });
    let refused = check(both.path()).unwrap_err();
    assert!(refused.contains("64 deep"), "{refused}");
}

/// Forty groups, each with two links to the next one: 2^40 ways to the last.
fn shared_groups() -> tempfile::TempDir {
    folder(|file| {
        let mut group = file.create_group("top").unwrap();
        for _ in 0..40 {
            let next = group.create_group("left").unwrap();
            group.link_hard("left", "right").unwrap();
            group = next;
        }
        let data = group.new_dataset_builder().with_data(&[1.0]);
        data.create("x").unwrap();
    })
}

#[test]
fn groups_that_share_their_subgroups_are_checked_once() {
    let folder = shared_groups();
    let (told, answer) = std::sync::mpsc::channel();
    let path = folder.path().to_owned();
    std::thread::spawn(move || told.send(check(&path)));
    let answer = answer.recv_timeout(std::time::Duration::from_secs(60));
    assert_eq!(answer, Ok(Ok(())));
}

#[test]
fn a_check_ends_when_the_calculation_is_stopped() {
    let folder = shared_groups();
    let stop = runmat_execution::cancellation::CancellationSource::new();
    let _running = crate::interrupt::replace_interrupt(Some(stop.token()));
    assert_eq!(check(folder.path()), Ok(()));
    stop.cancel(runmat_execution::CancellationReason::User);
    let stopped = check(folder.path()).unwrap_err();
    assert!(stopped.contains("stopped"), "{stopped}");
}

/// Other sessions read what they always did.
#[test]
fn only_a_computation_only_session_asks() {
    let folder = folder(|file| file.link_external("other.h5", "/x", "x").unwrap());
    assert!(check_file(&File::open(folder.path().join("file.h5")).unwrap()).is_ok());
}

/// `file.h5` with what `write` makes, in the file format that names every filter and ends every name
/// with a zero. HDF5 2.0 and later write a newer one unless asked. Both kinds can be read.
fn folder_in_the_first_format(write: impl FnOnce(&File)) -> tempfile::TempDir {
    let folder = tempfile::tempdir().unwrap();
    let mut options = File::with_options();
    options.with_fapl(|access| access.libver_earliest());
    write(&options.create(folder.path().join("file.h5")).unwrap());
    folder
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
    let folder = folder_in_the_first_format(|file| {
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

/// The same in the newer format. Python's h5py wrote the file, with a compression of its own:
/// `h5py.File(name, "w", libver="latest").create_dataset("x", data=[1.0, 2.0], chunks=(2,),
/// compression="lzf")`.
#[test]
fn a_compression_of_another_program_is_refused() {
    let folder = tempfile::tempdir().unwrap();
    let written = include_bytes!("tests/lzf.h5");
    std::fs::write(folder.path().join("file.h5"), written).unwrap();
    let refused = check(folder.path()).unwrap_err();
    assert!(refused.contains("uses a compression"), "{refused}");
}

/// The library reads such a name as a path through another group.
#[test]
fn a_name_with_a_slash_is_refused() {
    let folder = folder_in_the_first_format(|file| {
        file.create_group("one_two").unwrap();
    });
    assert_eq!(check(folder.path()), Ok(()));
    rewrite(folder.path(), b"one_two\0", |bytes, name| {
        bytes[name + 3] = b'/'
    });
    let refused = check(folder.path()).unwrap_err();
    assert!(refused.contains("or through links"), "{refused}");
}
