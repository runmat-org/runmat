//! The file contract of object storage, as tests run it against every
//! transport: in memory, the native storage clients on emulators (Linux)
//! and the browser's signed or SAS requests (headless Chrome).
//!
//! [`run`] exercises one provider below `base` (a fresh, unused location such
//! as `s3://rmtest/contract-<stamp>`) and removes what it wrote. It returns
//! the checks the storage does not support (atomic create where the service
//! cannot create only if absent; pinned reads where the ETag is not
//! readable), so callers can assert on them; any other difference is an
//! error naming the check.

use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::{AtomicCreateResult, FsFileType, FsProvider, OpenFlags};

/// What [`run`] skipped because the storage does not offer it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Skipped {
    /// The message of the refused atomic create.
    pub atomic_create: Option<String>,
    /// The message of the refused version lookup.
    pub pinned_reads: Option<String>,
}

fn path(text: &str) -> PathBuf {
    PathBuf::from(text)
}

fn expect_kind<T: std::fmt::Debug>(
    check: &str,
    outcome: io::Result<T>,
    kind: ErrorKind,
) -> Result<(), String> {
    match outcome {
        Err(err) if err.kind() == kind => Ok(()),
        Err(err) => Err(format!(
            "{check}: expected {kind:?}, got {:?}: {err}",
            err.kind()
        )),
        Ok(value) => Err(format!("{check}: expected {kind:?}, got Ok({value:?})")),
    }
}

fn ok<T>(check: &str, outcome: io::Result<T>) -> Result<T, String> {
    outcome.map_err(|err| format!("{check}: {err}"))
}

fn same<T: PartialEq + std::fmt::Debug>(check: &str, got: T, want: T) -> Result<(), String> {
    if got == want {
        Ok(())
    } else {
        Err(format!("{check}: got {got:?}, want {want:?}"))
    }
}

fn flags(configure: impl FnOnce(&mut OpenFlags)) -> OpenFlags {
    let mut flags = OpenFlags::default();
    configure(&mut flags);
    flags
}

/// Run the contract below `base` (no trailing `/`).
pub async fn run(fs: &dyn FsProvider, base: &str) -> Result<Skipped, String> {
    let mut skipped = Skipped::default();
    let file = path(&format!("{base}/data/a.csv"));
    let folder = path(&format!("{base}/data"));

    // Missing objects.
    expect_kind("read missing", fs.read(&file).await, ErrorKind::NotFound)?;
    expect_kind(
        "metadata missing",
        fs.metadata(&file).await,
        ErrorKind::NotFound,
    )?;
    expect_kind(
        "list missing",
        fs.read_dir(&folder).await,
        ErrorKind::NotFound,
    )?;

    // Whole-object write and read; parents need no creation.
    ok("write", fs.write(&file, b"x,y\n1,2\n").await)?;
    same(
        "read",
        ok("read", fs.read(&file).await)?,
        b"x,y\n1,2\n".to_vec(),
    )?;
    let meta = ok("metadata", fs.metadata(&file).await)?;
    same("metadata is file", meta.is_file(), true)?;
    same("metadata len", meta.len(), 8)?;

    // A folder is a prefix: it exists while anything is below it.
    same(
        "implicit folder",
        ok("folder metadata", fs.metadata(&folder).await)?.is_dir(),
        true,
    )?;
    expect_kind(
        "read a folder",
        fs.read(&folder).await,
        ErrorKind::IsADirectory,
    )?;
    expect_kind(
        "open a folder",
        fs.open(&folder, &flags(|f| f.read = true)).map(|_| ()),
        ErrorKind::IsADirectory,
    )?;
    expect_kind(
        "remove_file on a folder",
        fs.remove_file(&folder).await,
        ErrorKind::IsADirectory,
    )?;

    // mkdir writes a marker, so an empty folder exists and lists empty.
    let empty = path(&format!("{base}/data/empty"));
    ok("create_dir", fs.create_dir(&empty).await)?;
    same(
        "empty folder exists",
        ok("empty metadata", fs.metadata(&empty).await)?.is_dir(),
        true,
    )?;
    same(
        "empty folder lists empty",
        ok("list empty", fs.read_dir(&empty).await)?.len(),
        0,
    )?;
    expect_kind(
        "create_dir twice",
        fs.create_dir(&empty).await,
        ErrorKind::AlreadyExists,
    )?;
    ok("create_dir_all existing", fs.create_dir_all(&empty).await)?;
    expect_kind(
        "create_dir_all on a file",
        fs.create_dir_all(&file).await,
        ErrorKind::AlreadyExists,
    )?;
    ok(
        "create_dir_all nested",
        fs.create_dir_all(&path(&format!("{base}/data/deep/er")))
            .await,
    )?;

    // Listing: one level, files and folders, full paths.
    ok(
        "write b",
        fs.write(&path(&format!("{base}/data/b.txt")), b"b").await,
    )?;
    ok(
        "write nested",
        fs.write(&path(&format!("{base}/data/sub/x.txt")), b"x")
            .await,
    )?;
    let mut names: Vec<(String, bool)> = Vec::new();
    for entry in ok("list", fs.read_dir(&folder).await)? {
        let name = entry.file_name().to_string_lossy().to_string();
        same(
            "listed path",
            entry.path().to_string_lossy().to_string(),
            format!("{base}/data/{name}"),
        )?;
        names.push((name, entry.file_type() == FsFileType::Directory));
    }
    names.sort();
    same(
        "listing",
        names,
        vec![
            ("a.csv".to_string(), false),
            ("b.txt".to_string(), false),
            ("deep".to_string(), true),
            ("empty".to_string(), true),
            ("sub".to_string(), true),
        ],
    )?;
    expect_kind(
        "list a file",
        fs.read_dir(&file).await,
        ErrorKind::NotADirectory,
    )?;

    // rmdir: refused while anything is below; an empty folder goes away.
    expect_kind(
        "remove_dir non-empty",
        fs.remove_dir(&folder).await,
        ErrorKind::DirectoryNotEmpty,
    )?;
    ok("remove_dir empty", fs.remove_dir(&empty).await)?;
    expect_kind(
        "removed folder",
        fs.metadata(&empty).await,
        ErrorKind::NotFound,
    )?;

    // Rename moves a file; folders and other buckets are refused.
    let moved = path(&format!("{base}/data/sub/moved.txt"));
    ok(
        "rename",
        fs.rename(&path(&format!("{base}/data/b.txt")), &moved)
            .await,
    )?;
    same(
        "renamed bytes",
        ok("read moved", fs.read(&moved).await)?,
        b"b".to_vec(),
    )?;
    expect_kind(
        "rename source gone",
        fs.metadata(&path(&format!("{base}/data/b.txt"))).await,
        ErrorKind::NotFound,
    )?;
    expect_kind(
        "rename a folder",
        fs.rename(
            &path(&format!("{base}/data/sub")),
            &path(&format!("{base}/data/sub2")),
        )
        .await,
        ErrorKind::Unsupported,
    )?;
    let other = crate::remote_location::RemoteLocation::from_path(Path::new(base))
        .ok()
        .flatten()
        .ok_or_else(|| format!("'{base}' is not a remote location"))?;
    // Another storage service: a rename cannot leave its bucket.
    let elsewhere = if other.scheme == crate::remote_location::RemoteScheme::S3 {
        "gs://another-bucket/x.txt"
    } else {
        "s3://another-bucket/x.txt"
    };
    expect_kind(
        "rename across buckets",
        fs.rename(&moved, &path(elsewhere)).await,
        ErrorKind::CrossesDevices,
    )?;

    // Handles: write in pieces, append, read with seeks.
    let handle = path(&format!("{base}/h.bin"));
    {
        let mut out = ok(
            "open for write",
            fs.open(
                &handle,
                &flags(|f| {
                    f.write = true;
                    f.create = true;
                    f.truncate = true
                }),
            ),
        )?;
        ok("write piece", out.write_all(b"hello "))?;
        ok("write piece", out.write_all(b"world"))?;
    }
    {
        let mut out = ok(
            "open for append",
            fs.open(&handle, &flags(|f| f.append = true)),
        )?;
        ok("append", out.write_all(b"!"))?;
        ok("flush", out.flush())?;
    }
    {
        let mut input = ok("open for read", fs.open(&handle, &flags(|f| f.read = true)))?;
        ok("seek", input.seek(SeekFrom::Start(6)))?;
        let mut rest = String::new();
        ok("read rest", input.read_to_string(&mut rest))?;
        same("handle bytes", rest, "world!".to_string())?;
        expect_kind(
            "write a read handle",
            input.write(b"x"),
            ErrorKind::PermissionDenied,
        )?;
    }
    expect_kind(
        "create_new existing",
        fs.open(
            &handle,
            &flags(|f| {
                f.write = true;
                f.create_new = true
            }),
        )
        .map(|_| ()),
        ErrorKind::AlreadyExists,
    )?;
    expect_kind(
        "open missing without create",
        fs.open(
            &path(&format!("{base}/nope.bin")),
            &flags(|f| f.write = true),
        )
        .map(|_| ()),
        ErrorKind::NotFound,
    )?;

    // A staged replace publishes the whole object at once.
    let mut staged = ok("stage", fs.begin_staged_replace(&handle))?
        .ok_or_else(|| "stage: no staged output".to_string())?;
    ok("stage chunk", staged.write_chunk(b"new").await)?;
    same(
        "old bytes until publish",
        ok("read staged", fs.read(&handle).await)?,
        b"hello world!".to_vec(),
    )?;
    staged
        .publish()
        .await
        .map_err(|err| format!("publish: {err:?}"))?;
    same(
        "published bytes",
        ok("read published", fs.read(&handle).await)?,
        b"new".to_vec(),
    )?;

    // Create only if absent.
    let created = path(&format!("{base}/created.txt"));
    match fs.atomic_create_new(&created, b"first").await {
        Ok(AtomicCreateResult::Published { .. }) => {
            match ok(
                "atomic create existing",
                fs.atomic_create_new(&created, b"second").await,
            )? {
                AtomicCreateResult::Existing(bytes) => {
                    same("existing bytes", bytes, b"first".to_vec())?
                }
                _ => return Err("atomic create existing: published twice".into()),
            }
        }
        Ok(_) => return Err("atomic create: an absent object reported existing".into()),
        Err(err) if err.kind() == ErrorKind::Unsupported => {
            skipped.atomic_create = Some(err.to_string())
        }
        Err(err) => return Err(format!("atomic create: {err}")),
    }

    // Pinned reads return the recorded version or fail as changed.
    match fs.input_version(&file).await {
        Ok((version, size)) => {
            same("pinned size", size, 8)?;
            same(
                "pinned range",
                ok(
                    "read_version_range",
                    fs.read_version_range(&file, &version, size, "", 2, 3).await,
                )?,
                b"y\n1".to_vec(),
            )?;
            same(
                "pinned whole",
                ok(
                    "read_version",
                    fs.read_version(&file, &version, size, "").await,
                )?,
                b"x,y\n1,2\n".to_vec(),
            )?;
            let mut into = [0u8; 2];
            ok(
                "read_version_range_into",
                fs.read_version_range_into(&file, &version, size, "", 6, &mut into),
            )?;
            same("pinned into", into.to_vec(), b"2\n".to_vec())?;
            // A different length, so a version kept by time and length changes too.
            ok("rewrite", fs.write(&file, b"changed!!").await)?;
            let stale = fs.read_version(&file, &version, size, "").await;
            match stale {
                Err(err) if err.to_string().contains("changed after this run pinned it") => {}
                other => return Err(format!("pinned read after a change: {other:?}")),
            }
        }
        Err(err) if err.kind() == ErrorKind::Unsupported => {
            skipped.pinned_reads = Some(err.to_string())
        }
        Err(err) => return Err(format!("input_version: {err}")),
    }
    expect_kind(
        "input_version of a folder",
        fs.input_version(&folder).await,
        ErrorKind::IsADirectory,
    )?;

    // Removal.
    ok("remove_file", fs.remove_file(&handle).await)?;
    expect_kind(
        "removed file",
        fs.metadata(&handle).await,
        ErrorKind::NotFound,
    )?;
    expect_kind(
        "remove_dir_all on a file",
        fs.remove_dir_all(&file).await,
        ErrorKind::NotADirectory,
    )?;
    let root = other.with_key(String::new()).to_path();
    expect_kind(
        "remove_dir_all of the bucket",
        fs.remove_dir_all(&root).await,
        ErrorKind::PermissionDenied,
    )?;
    ok("remove_dir_all", fs.remove_dir_all(&path(base)).await)?;
    expect_kind(
        "removed tree",
        fs.metadata(&file).await,
        ErrorKind::NotFound,
    )?;
    expect_kind(
        "removed base",
        fs.metadata(&path(base)).await,
        ErrorKind::NotFound,
    )?;
    Ok(skipped)
}
