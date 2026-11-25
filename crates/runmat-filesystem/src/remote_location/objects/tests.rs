//! The shared file semantics over an in-memory bucket: the object contract
//! (the same one the native transport runs on emulators and the browser
//! transports run in headless Chrome) and the pinned-read variants.
use super::*;
use futures::executor::block_on;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::sync::Mutex;

#[derive(Default)]
struct MemoryBucket {
    objects: Mutex<BTreeMap<String, (Vec<u8>, u64)>>,
    generation: Mutex<u64>,
    /// Behave like a service that ignores `If-Match` on reads.
    ignore_if_match: bool,
    /// Behave like a service without conditional reads or ETags (HDFS):
    /// versions are modification times.
    no_etags: bool,
}

impl MemoryBucket {
    fn etag(generation: u64) -> String {
        format!("\"g{generation}\"")
    }
}

impl ObjectApi for MemoryBucket {
    fn head(&self, key: &str) -> io::Result<Option<ObjectHead>> {
        Ok(self
            .objects
            .lock()
            .unwrap()
            .get(key)
            .map(|(bytes, g)| ObjectHead {
                size: bytes.len() as u64,
                etag: (!self.no_etags).then(|| Self::etag(*g)),
                modified: Some(std::time::UNIX_EPOCH + std::time::Duration::from_secs(*g)),
                folder: false,
            }))
    }

    fn get(
        &self,
        key: &str,
        range: Option<Range<u64>>,
        if_match: Option<&str>,
    ) -> io::Result<Option<(Vec<u8>, Option<String>)>> {
        let objects = self.objects.lock().unwrap();
        let (bytes, g) = objects
            .get(key)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, key.to_string()))?;
        if !self.ignore_if_match && if_match.is_some_and(|tag| tag != Self::etag(*g)) {
            return Ok(None);
        }
        let range = range.unwrap_or(0..bytes.len() as u64);
        let end = (range.end as usize).min(bytes.len());
        Ok(Some((
            bytes[range.start as usize..end].to_vec(),
            Some(Self::etag(*g)),
        )))
    }

    fn put(&self, key: &str, bytes: &[u8], if_absent: bool) -> io::Result<bool> {
        let mut objects = self.objects.lock().unwrap();
        if if_absent && objects.contains_key(key) {
            return Ok(false);
        }
        let mut generation = self.generation.lock().unwrap();
        *generation += 1;
        objects.insert(key.to_string(), (bytes.to_vec(), *generation));
        Ok(true)
    }

    fn delete(&self, key: &str) -> io::Result<()> {
        self.objects.lock().unwrap().remove(key);
        Ok(())
    }

    fn list(&self, prefix: &str, delimited: bool, token: Option<&str>) -> io::Result<ListPage> {
        let objects = self.objects.lock().unwrap();
        let mut page = ListPage::default();
        // Pages of two entries, to exercise continuation.
        for (key, (bytes, _)) in objects.range(prefix.to_string()..) {
            if !key.starts_with(prefix) {
                break;
            }
            if token.is_some_and(|token| key.as_str() <= token) {
                continue;
            }
            let rest = &key[prefix.len()..];
            if delimited {
                if let Some(index) = rest.find('/') {
                    let folder = format!("{prefix}{}", &rest[..=index]);
                    if !page.prefixes.contains(&folder) {
                        page.prefixes.push(folder);
                    }
                    continue;
                }
            }
            if page.objects.len() == 2 {
                page.next = page.objects.last().map(|(key, _)| key.clone());
                break;
            }
            page.objects.push((key.clone(), bytes.len() as u64));
        }
        Ok(page)
    }

    fn conditional_reads(&self) -> bool {
        !self.no_etags
    }
}

fn provider() -> (ObjectFsProvider, Arc<MemoryBucket>) {
    let bucket = Arc::new(MemoryBucket::default());
    (
        ObjectFsProvider::new(Arc::clone(&bucket) as Arc<dyn ObjectApi>),
        bucket,
    )
}

#[test]
fn the_object_contract_holds_in_memory() {
    for scheme_root in ["s3://b", "gs://b", "wasbs://c@acct"] {
        let (fs, bucket) = provider();
        let skipped = block_on(crate::remote_location::contract::run(
            &fs,
            &format!("{scheme_root}/contract"),
        ))
        .unwrap();
        assert_eq!(skipped, Default::default());
        assert!(bucket.objects.lock().unwrap().is_empty());
    }
}

#[test]
fn the_object_contract_holds_with_time_versions() {
    let bucket = Arc::new(MemoryBucket {
        no_etags: true,
        ..Default::default()
    });
    let fs = ObjectFsProvider::new(Arc::clone(&bucket) as Arc<dyn ObjectApi>);
    let skipped = block_on(crate::remote_location::contract::run(
        &fs,
        "hdfs://nn:8020/contract",
    ))
    .unwrap();
    assert_eq!(skipped, Default::default());
    let path = p("hdfs://nn:8020/t.csv");
    block_on(fs.write(&path, b"abc")).unwrap();
    let (version, _) = block_on(fs.input_version(&path)).unwrap();
    assert!(version.starts_with("mtime:"), "{version}");
}

fn p(text: &str) -> PathBuf {
    RemoteLocation::parse(text).unwrap().unwrap().to_path()
}

#[test]
fn folders_files_and_listing() {
    let (fs, bucket) = provider();
    block_on(async {
        fs.create_dir(&p("s3://b/d")).await.unwrap();
        assert!(bucket.objects.lock().unwrap().contains_key("d/"));
        assert!(fs.metadata(&p("s3://b/d")).await.unwrap().is_dir());
        assert!(fs.read_dir(&p("s3://b/d")).await.unwrap().is_empty());
        for name in ["a.csv", "b.csv", "c.csv"] {
            fs.write(&p(&format!("s3://b/d/{name}")), name.as_bytes())
                .await
                .unwrap();
        }
        fs.write(&p("s3://b/d/sub/x.txt"), b"x").await.unwrap();
        let mut names: Vec<_> = fs
            .read_dir(&p("s3://b/d"))
            .await
            .unwrap()
            .into_iter()
            .map(|e| (e.file_name().to_string_lossy().to_string(), e.is_dir()))
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                ("a.csv".into(), false),
                ("b.csv".into(), false),
                ("c.csv".into(), false),
                ("sub".into(), true)
            ]
        );
        assert_eq!(fs.read(&p("s3://b/d/b.csv")).await.unwrap(), b"b.csv");
        assert_eq!(
            fs.read(&p("s3://b/d/zz")).await.unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        assert_eq!(
            fs.read(&p("s3://b/d/sub")).await.unwrap_err().kind(),
            io::ErrorKind::IsADirectory
        );
        assert_eq!(
            fs.read_dir(&p("s3://b/d/a.csv")).await.unwrap_err().kind(),
            io::ErrorKind::NotADirectory
        );
        assert_eq!(
            fs.remove_dir(&p("s3://b/d")).await.unwrap_err().kind(),
            io::ErrorKind::DirectoryNotEmpty
        );
        fs.rename(&p("s3://b/d/a.csv"), &p("s3://b/d/sub/a.csv"))
            .await
            .unwrap();
        assert_eq!(fs.read(&p("s3://b/d/sub/a.csv")).await.unwrap(), b"a.csv");
        fs.remove_dir_all(&p("s3://b/d")).await.unwrap();
        assert!(bucket.objects.lock().unwrap().is_empty());
        assert_eq!(
            fs.metadata(&p("s3://b/d")).await.unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
    });
}

#[test]
fn handles_append_and_staged_replace() {
    let (fs, _bucket) = provider();
    block_on(async {
        {
            let mut handle = fs
                .open(
                    &p("gs://b/f.txt"),
                    &OpenFlags {
                        write: true,
                        create: true,
                        truncate: true,
                        ..Default::default()
                    },
                )
                .unwrap();
            handle.write_all(b"hello").unwrap();
        }
        {
            let mut handle = fs
                .open(
                    &p("gs://b/f.txt"),
                    &OpenFlags {
                        append: true,
                        ..Default::default()
                    },
                )
                .unwrap();
            handle.write_all(b" world").unwrap();
        }
        let mut text = String::new();
        fs.open(
            &p("gs://b/f.txt"),
            &OpenFlags {
                read: true,
                ..Default::default()
            },
        )
        .unwrap()
        .read_to_string(&mut text)
        .unwrap();
        assert_eq!(text, "hello world");
        let mut staged = fs
            .begin_staged_replace(&p("gs://b/f.txt"))
            .unwrap()
            .unwrap();
        staged.write_chunk(b"new").await.unwrap();
        assert_eq!(fs.read(&p("gs://b/f.txt")).await.unwrap(), b"hello world");
        staged.publish().await.unwrap();
        assert_eq!(fs.read(&p("gs://b/f.txt")).await.unwrap(), b"new");
        match fs
            .atomic_create_new(&p("gs://b/f.txt"), b"x")
            .await
            .unwrap()
        {
            AtomicCreateResult::Existing(bytes) => assert_eq!(bytes, b"new"),
            _ => panic!("expected the existing object"),
        }
    });
}

#[test]
fn pinned_reads_fail_once_the_object_changes() {
    let (fs, _bucket) = provider();
    block_on(async {
        let path = p("wasbs://c@acct/data/t.csv");
        fs.write(&path, b"0123456789").await.unwrap();
        let (version, size) = fs.input_version(&path).await.unwrap();
        assert!(version.starts_with("etag:"));
        assert_eq!(size, 10);
        assert_eq!(
            fs.read_version_range(&path, &version, size, "", 2, 3)
                .await
                .unwrap(),
            b"234"
        );
        let mut into = [0u8; 4];
        fs.read_version_range_into(&path, &version, size, "", 6, &mut into)
            .unwrap();
        assert_eq!(&into, b"6789");
        fs.write(&path, b"changed!!!").await.unwrap();
        let err = fs
            .read_version(&path, &version, size, "")
            .await
            .unwrap_err();
        assert!(err.to_string().contains("changed after this run pinned it"));
        fs.remove_file(&path).await.unwrap();
        let err = fs
            .read_version_range(&path, &version, size, "", 0, 1)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("changed after this run pinned it"));
    });
}

#[test]
fn pinned_reads_check_the_returned_etag_when_if_match_is_ignored() {
    let bucket = Arc::new(MemoryBucket {
        ignore_if_match: true,
        ..Default::default()
    });
    let fs = ObjectFsProvider::new(Arc::clone(&bucket) as Arc<dyn ObjectApi>);
    block_on(async {
        let path = p("gs://b/t.csv");
        fs.write(&path, b"abcd").await.unwrap();
        let (version, size) = fs.input_version(&path).await.unwrap();
        assert_eq!(
            fs.read_version(&path, &version, size, "").await.unwrap(),
            b"abcd"
        );
        fs.write(&path, b"wxyz").await.unwrap();
        let err = fs
            .read_version(&path, &version, size, "")
            .await
            .unwrap_err();
        assert!(err.to_string().contains("changed after this run pinned it"));
    });
}
