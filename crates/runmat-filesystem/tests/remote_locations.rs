//! Remote locations against local storage emulators.
//!
//! Each test runs when its emulator variable is set and returns early
//! otherwise:
//! - `RUNMAT_TEST_S3_ENDPOINT` (an `s3://` emulator with bucket `rmtest`),
//! - `RUNMAT_TEST_GS_ENDPOINT` (a `gs://` emulator with bucket `rmtest`),
//! - `RUNMAT_TEST_WASBS_ENDPOINT` (a `wasbs://` blob emulator: account
//!   `devstoreaccount1`, its key in `RUNMAT_TEST_WASBS_KEY`, container `rmtest`),
//! - `RUNMAT_TEST_HDFS` (a name node `host:port` with a writable `/data`).
#![cfg(not(target_arch = "wasm32"))]

use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::Path;

use runmat_filesystem::remote_location::credentials::set_remote_setting;
use runmat_filesystem::{self as vfs, OpenOptions};

fn unique(root: &str) -> String {
    format!("{root}/t{}-{}", std::process::id(), uuid_like())
}

fn uuid_like() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos()
}

/// The file contract every backend meets.
fn exercise(root: &str) {
    let base = unique(root);
    let file = format!("{base}/data/a.csv");

    // Missing objects report NotFound with the location in the message.
    let missing = vfs::read(&file).unwrap_err();
    assert_eq!(missing.kind(), ErrorKind::NotFound, "{missing}");
    assert!(missing.to_string().contains("a.csv"), "{missing}");

    // Whole-object write and read; parents need no creation.
    vfs::write(&file, b"x,y\n1,2\n").unwrap();
    assert_eq!(vfs::read(&file).unwrap(), b"x,y\n1,2\n");
    assert_eq!(vfs::read_to_string(&file).unwrap(), "x,y\n1,2\n");
    let meta = vfs::metadata(&file).unwrap();
    assert!(meta.is_file());
    assert_eq!(meta.len(), 8);

    // Folders are prefixes.
    let folder = format!("{base}/data");
    assert!(vfs::metadata(&folder).unwrap().is_dir());
    assert!(vfs::metadata(format!("{folder}/")).unwrap().is_dir());
    vfs::write(format!("{folder}/b.txt"), b"b").unwrap();
    vfs::create_dir_all(format!("{folder}/sub")).unwrap();
    let mut names: Vec<(String, bool)> = vfs::read_dir(&folder)
        .unwrap()
        .into_iter()
        .map(|entry| {
            let name = entry.file_name().to_string_lossy().to_string();
            let path = entry.path().to_string_lossy().to_string();
            assert_eq!(path, format!("{folder}/{name}"));
            (name, entry.file_type() == vfs::FsFileType::Directory)
        })
        .collect();
    names.sort();
    assert_eq!(
        names,
        vec![
            ("a.csv".to_string(), false),
            ("b.txt".to_string(), false),
            ("sub".to_string(), true)
        ]
    );
    assert!(vfs::metadata(format!("{folder}/sub")).unwrap().is_dir());

    // Handles: write in pieces, then read with seeks.
    let handle_path = format!("{base}/h.bin");
    {
        let mut out = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&handle_path)
            .unwrap();
        out.write_all(b"hello ").unwrap();
        out.write_all(b"world").unwrap();
    }
    {
        let mut out = OpenOptions::new().append(true).open(&handle_path).unwrap();
        out.write_all(b"!").unwrap();
        out.flush().unwrap();
    }
    let mut input = vfs::File::open(&handle_path).unwrap();
    input.seek(SeekFrom::Start(6)).unwrap();
    let mut rest = String::new();
    input.read_to_string(&mut rest).unwrap();
    assert_eq!(rest, "world!");

    // Large objects upload in parts and read back in blocks.
    let big: Vec<u8> = (0..(20 * 1024 * 1024 + 123))
        .map(|i| (i % 251) as u8)
        .collect();
    let big_path = format!("{base}/big.bin");
    vfs::write(&big_path, &big).unwrap();
    let mut input = vfs::File::open(&big_path).unwrap();
    input.seek(SeekFrom::Start(9 * 1024 * 1024 - 3)).unwrap();
    let mut window = vec![0u8; 16];
    input.read_exact(&mut window).unwrap();
    assert_eq!(window, big[9 * 1024 * 1024 - 3..9 * 1024 * 1024 + 13]);
    let mut all = Vec::new();
    vfs::File::open(&big_path)
        .unwrap()
        .read_to_end(&mut all)
        .unwrap();
    assert!(all == big);

    // Copies in both directions with a local file, and renames.
    let local = tempfile::tempdir().unwrap();
    let local_file = local.path().join("local.csv");
    std::fs::write(&local_file, b"local").unwrap();
    let uploaded = format!("{base}/up.csv");
    vfs::copy_file(&local_file, &uploaded).unwrap();
    assert_eq!(vfs::read(&uploaded).unwrap(), b"local");
    let back = local.path().join("back.csv");
    vfs::copy_file(&uploaded, &back).unwrap();
    assert_eq!(std::fs::read(&back).unwrap(), b"local");
    let renamed = format!("{base}/renamed.csv");
    vfs::rename(&uploaded, &renamed).unwrap();
    assert_eq!(vfs::read(&renamed).unwrap(), b"local");
    assert_eq!(
        vfs::metadata(&uploaded).unwrap_err().kind(),
        ErrorKind::NotFound
    );

    // Removal.
    vfs::remove_file(&renamed).unwrap();
    assert_eq!(
        vfs::metadata(&renamed).unwrap_err().kind(),
        ErrorKind::NotFound
    );
    futures::executor::block_on(vfs::remove_dir_all_async(&base)).unwrap();
    assert_eq!(
        vfs::metadata(&file).unwrap_err().kind(),
        ErrorKind::NotFound
    );

    // A relative current folder never applies to a remote location.
    assert!(runmat_filesystem::FsPathNamespace::NativeOs.is_absolute(Path::new(&file)));
}

/// The shared object contract (`remote_location::contract`), the same checks
/// the browser transports run in headless Chrome, through the native
/// transport. Native storage clients can pin every object (ETag, or time and
/// length on HDFS), so no pinned check may be skipped.
fn contract(root: &str) {
    let base = unique(root);
    let (provider, _) = runmat_filesystem::remote_location::route(Path::new(&base))
        .expect("a remote location")
        .expect("a backend");
    let skipped = futures::executor::block_on(runmat_filesystem::remote_location::contract::run(
        provider.as_ref(),
        &base,
    ))
    .unwrap_or_else(|failure| panic!("{root}: {failure}"));
    eprintln!("{root}: contract passed; skipped {skipped:?}");
    assert_eq!(skipped.pinned_reads, None, "{root}");
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

#[test]
fn s3_locations() {
    let Some(endpoint) = env("RUNMAT_TEST_S3_ENDPOINT") else {
        return;
    };
    set_remote_setting("AWS_ENDPOINT_URL", Some(endpoint));
    set_remote_setting("AWS_ACCESS_KEY_ID", Some("testing".into()));
    set_remote_setting("AWS_SECRET_ACCESS_KEY", Some("testing".into()));
    set_remote_setting("AWS_DEFAULT_REGION", Some("us-east-1".into()));
    exercise("s3://rmtest");
    contract("s3://rmtest");
}

#[test]
fn gs_locations() {
    let Some(endpoint) = env("RUNMAT_TEST_GS_ENDPOINT") else {
        return;
    };
    set_remote_setting("STORAGE_EMULATOR_HOST", Some(endpoint));
    exercise("gs://rmtest");
    contract("gs://rmtest");
}

#[test]
fn wasbs_locations() {
    let Some(endpoint) = env("RUNMAT_TEST_WASBS_ENDPOINT") else {
        return;
    };
    set_remote_setting("AZURE_STORAGE_BLOB_ENDPOINT", Some(endpoint));
    set_remote_setting("MW_WASB_SECRET_KEY", env("RUNMAT_TEST_WASBS_KEY"));
    exercise("wasbs://rmtest@devstoreaccount1");
    contract("wasbs://rmtest@devstoreaccount1");
}

#[test]
fn hdfs_locations() {
    let Some(name_node) = env("RUNMAT_TEST_HDFS") else {
        return;
    };
    exercise(&format!("hdfs://{name_node}/data"));
    contract(&format!("hdfs://{name_node}/data"));
}

#[path = "support/web_server.rs"]
mod web_server;

/// `https://` S3 object URLs, virtual-host and path style, name the same
/// objects as `s3://` (the endpoint setting points the client at the
/// emulator).
#[test]
fn s3_object_urls() {
    let Some(endpoint) = env("RUNMAT_TEST_S3_ENDPOINT") else {
        return;
    };
    set_remote_setting("AWS_ENDPOINT_URL", Some(endpoint));
    set_remote_setting("AWS_ACCESS_KEY_ID", Some("testing".into()));
    set_remote_setting("AWS_SECRET_ACCESS_KEY", Some("testing".into()));
    set_remote_setting("AWS_DEFAULT_REGION", Some("us-east-1".into()));
    let folder = unique("urls");
    for (index, url_base) in [
        "https://rmtest.s3.us-east-1.amazonaws.com",
        "https://rmtest.s3.amazonaws.com",
        "https://s3.us-east-1.amazonaws.com/rmtest",
        "https://s3-us-east-1.amazonaws.com/rmtest",
    ]
    .iter()
    .enumerate()
    {
        let url = format!("{url_base}/{folder}/f{index}.txt");
        let scheme = format!("s3://rmtest/{folder}/f{index}.txt");
        vfs::write(&url, format!("via {url_base}")).unwrap();
        assert_eq!(
            vfs::read_to_string(&scheme).unwrap(),
            format!("via {url_base}")
        );
        vfs::write(&scheme, b"back").unwrap();
        assert_eq!(vfs::read(&url).unwrap(), b"back");
        assert!(vfs::metadata(format!("{url_base}/{folder}"))
            .unwrap()
            .is_dir());
    }
    let names: Vec<String> = vfs::read_dir(format!("https://s3.amazonaws.com/rmtest/{folder}"))
        .unwrap()
        .into_iter()
        .map(|entry| entry.file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(names.len(), 4, "{names:?}");
    futures::executor::block_on(vfs::remove_dir_all_async(format!("s3://rmtest/{folder}")))
        .unwrap();
}

/// `https://account.blob.core.windows.net/container/path` names the same
/// blob as `wasbs://container@account.blob.core.windows.net/path`.
#[test]
fn azure_blob_object_urls() {
    let Some(endpoint) = env("RUNMAT_TEST_WASBS_ENDPOINT") else {
        return;
    };
    set_remote_setting("AZURE_STORAGE_BLOB_ENDPOINT", Some(endpoint));
    set_remote_setting("MW_WASB_SECRET_KEY", env("RUNMAT_TEST_WASBS_KEY"));
    let folder = unique("urls");
    let url = format!("https://devstoreaccount1.blob.core.windows.net/rmtest/{folder}/a.txt");
    let scheme = format!("wasbs://rmtest@devstoreaccount1.blob.core.windows.net/{folder}/a.txt");
    let short = format!("wasbs://rmtest@devstoreaccount1/{folder}/a.txt");
    vfs::write(&url, b"blob url").unwrap();
    assert_eq!(vfs::read(&scheme).unwrap(), b"blob url");
    assert_eq!(vfs::read(&short).unwrap(), b"blob url");
    vfs::write(&short, b"again").unwrap();
    assert_eq!(vfs::read(&url).unwrap(), b"again");
    vfs::remove_file(&url).unwrap();
    assert_eq!(vfs::read(&scheme).unwrap_err().kind(), ErrorKind::NotFound);
}

/// Internet locations: whole and ranged reads, metadata; writes, deletes
/// and listings are refused.
#[test]
fn internet_locations_are_read_only() {
    let files = web_server::Files::default();
    let body: Vec<u8> = (0..=255u8).cycle().take(100_000).collect();
    files
        .lock()
        .unwrap()
        .insert("/data/blob.bin".into(), body.clone());
    let base = web_server::serve(files);
    let url = format!("{base}/data/blob.bin");

    assert_eq!(vfs::read(&url).unwrap(), body);
    let meta = vfs::metadata(&url).unwrap();
    assert!(meta.is_file());
    assert_eq!(meta.len(), body.len() as u64);
    let mut file = OpenOptions::new().read(true).open(&url).unwrap();
    file.seek(SeekFrom::Start(70_000)).unwrap();
    let mut tail = Vec::new();
    file.read_to_end(&mut tail).unwrap();
    assert_eq!(tail, body[70_000..]);

    let missing = vfs::read(format!("{base}/data/none.bin")).unwrap_err();
    assert_eq!(missing.kind(), ErrorKind::NotFound, "{missing}");

    let write = vfs::write(&url, b"x").unwrap_err();
    assert_eq!(write.kind(), ErrorKind::PermissionDenied, "{write}");
    assert!(write.to_string().contains("read only"), "{write}");
    let delete = vfs::remove_file(&url).unwrap_err();
    assert_eq!(delete.kind(), ErrorKind::PermissionDenied, "{delete}");
    // A web server has no folders to list.
    assert!(vfs::read_dir(format!("{base}/data")).is_err());
}
