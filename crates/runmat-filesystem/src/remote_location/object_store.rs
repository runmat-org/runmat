//! The native object transport (`s3://`, `gs://`, `wasbs://`, `hdfs://`):
//! one storage operator (the `opendal` crate) per resolved [`StoreConfig`],
//! offered to the shared file semantics in [`super::objects`] as an
//! [`ObjectApi`].
//!
//! Transport details stay here: large objects upload in parts, services with
//! real folders (HDFS) create them, server-side copy and rename where the
//! service has them, and errors keep their kind (`NotFound`,
//! `PermissionDenied`, ...) and name the location.

use std::io;
use std::ops::Range;

use once_cell::sync::Lazy;
use opendal::{ErrorKind as StoreErrorKind, Operator};

use super::objects::{ListPage, ObjectApi, ObjectFsProvider, ObjectHead, ReadOnlyApi};
use super::{RemoteLocation, RemoteScheme};

mod config;
pub use config::StoreConfig;

/// Upload part size.
const CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// The storage clients need an async I/O reactor. File calls arrive on
/// arbitrary threads and executors, so operations run on this runtime.
static RUNTIME: Lazy<tokio::runtime::Runtime> = Lazy::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_name("runmat-remote-storage")
        .enable_all()
        .build()
        .expect("remote storage runtime")
});

/// Run an operation from synchronous code. The caller may itself be inside
/// an executor, so wait on a channel rather than a nested executor.
fn block<T: Send + 'static>(
    future: impl std::future::Future<Output = io::Result<T>> + Send + 'static,
) -> io::Result<T> {
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    RUNTIME.spawn(async move {
        let _ = sender.send(future.await);
    });
    receiver
        .recv()
        .map_err(|_| io::Error::other("remote storage task failed"))?
}

fn store_error(location: &RemoteLocation, err: opendal::Error) -> io::Error {
    let kind = match err.kind() {
        StoreErrorKind::NotFound => io::ErrorKind::NotFound,
        StoreErrorKind::PermissionDenied => io::ErrorKind::PermissionDenied,
        StoreErrorKind::AlreadyExists | StoreErrorKind::ConditionNotMatch => {
            io::ErrorKind::AlreadyExists
        }
        StoreErrorKind::IsADirectory => io::ErrorKind::IsADirectory,
        StoreErrorKind::NotADirectory => io::ErrorKind::NotADirectory,
        StoreErrorKind::Unsupported => io::ErrorKind::Unsupported,
        StoreErrorKind::ConfigInvalid => io::ErrorKind::InvalidInput,
        _ => io::ErrorKind::Other,
    };
    let message = match kind {
        io::ErrorKind::NotFound => format!("'{location}' was not found"),
        io::ErrorKind::PermissionDenied => format!(
            "access to '{location}' was denied; check the credentials for {}:// ({err})",
            location.scheme.as_str()
        ),
        _ => format!("'{location}': {err}"),
    };
    io::Error::new(kind, message)
}

/// The provider of one resolved configuration: the shared semantics over
/// this configuration's operator.
pub(crate) fn provider(config: StoreConfig, base: RemoteLocation) -> io::Result<ObjectFsProvider> {
    // Building the HDFS client connects; do it on the storage runtime.
    let operator = block(async move { config.operator() })?;
    let api = OperatorApi {
        operator,
        base: base.with_key(String::new()),
    };
    Ok(ObjectFsProvider::new(match base.scheme {
        RemoteScheme::Web { .. } => std::sync::Arc::new(ReadOnlyApi::new(api, base)),
        _ => std::sync::Arc::new(api),
    }))
}

/// One operator, with the bucket (or container, or name node) it serves.
struct OperatorApi {
    operator: Operator,
    base: RemoteLocation,
}

impl OperatorApi {
    fn error(&self, key: &str, err: opendal::Error) -> io::Error {
        store_error(&self.base.with_key(key.trim_end_matches('/')), err)
    }
}

impl ObjectApi for OperatorApi {
    fn head(&self, key: &str) -> io::Result<Option<ObjectHead>> {
        let (op, owned) = (self.operator.clone(), key.to_owned());
        let stat = block(async move { Ok(op.stat(&owned).await) })?;
        match stat {
            Ok(meta) => Ok(Some(ObjectHead {
                size: meta.content_length(),
                etag: meta.etag().map(str::to_owned),
                modified: meta.last_modified().map(Into::into),
                folder: !meta.is_file(),
            })),
            Err(err) if err.kind() == StoreErrorKind::NotFound => Ok(None),
            Err(err) => Err(self.error(key, err)),
        }
    }

    fn get(
        &self,
        key: &str,
        range: Option<Range<u64>>,
        if_match: Option<&str>,
    ) -> io::Result<Option<(Vec<u8>, Option<String>)>> {
        let (op, owned) = (self.operator.clone(), key.to_owned());
        let if_match = if_match.map(str::to_owned);
        let read = block(async move {
            let mut read = op.read_with(&owned);
            if let Some(range) = range {
                read = read.range(range);
            }
            if let Some(etag) = if_match {
                read = read.if_match(&etag);
            }
            Ok(read.await.map(|buffer| buffer.to_vec()))
        })?;
        match read {
            Ok(bytes) => Ok(Some((bytes, None))),
            Err(err) if err.kind() == StoreErrorKind::ConditionNotMatch => Ok(None),
            Err(err) => Err(self.error(key, err)),
        }
    }

    fn put(&self, key: &str, bytes: &[u8], if_absent: bool) -> io::Result<bool> {
        let (op, owned, bytes) = (self.operator.clone(), key.to_owned(), bytes.to_vec());
        let gs = self.base.scheme == RemoteScheme::Gs;
        if if_absent && !op.info().full_capability().write_with_if_not_exists {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "'{}': this storage cannot create an object only if absent",
                    self.base.with_key(key)
                ),
            ));
        }
        let written = block(async move {
            Ok(async {
                if if_absent {
                    op.write_with(&owned, bytes).if_not_exists(true).await?;
                    return Ok(());
                }
                // `gs://` storage takes a whole object (up to 5 TiB) in one
                // media upload; the other services upload large objects in
                // parts.
                if bytes.len() <= CHUNK_BYTES || gs {
                    op.write(&owned, bytes).await?;
                    return Ok(());
                }
                let mut writer = op.writer_with(&owned).chunk(CHUNK_BYTES).await?;
                for chunk in bytes.chunks(CHUNK_BYTES) {
                    writer.write(chunk.to_vec()).await?;
                }
                writer.close().await?;
                Ok::<(), opendal::Error>(())
            }
            .await)
        })?;
        match written {
            Ok(()) => Ok(true),
            Err(err) if if_absent && err.kind() == StoreErrorKind::ConditionNotMatch => Ok(false),
            Err(err) => Err(self.error(key, err)),
        }
    }

    fn delete(&self, key: &str) -> io::Result<()> {
        let (op, owned) = (self.operator.clone(), key.to_owned());
        match block(async move { Ok(op.delete(&owned).await) })? {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == StoreErrorKind::NotFound => Ok(()),
            Err(err) => Err(self.error(key, err)),
        }
    }

    fn list(&self, prefix: &str, delimited: bool, _token: Option<&str>) -> io::Result<ListPage> {
        let (op, owned) = (self.operator.clone(), prefix.to_owned());
        let listed = block(async move { Ok(op.list_with(&owned).recursive(!delimited).await) })?;
        let entries = match listed {
            Ok(entries) => entries,
            // A prefix nothing is below (HDFS has no such folder).
            Err(err) if err.kind() == StoreErrorKind::NotFound => Vec::new(),
            Err(err) => return Err(self.error(prefix, err)),
        };
        let mut page = ListPage::default();
        for entry in entries {
            let key = entry.path().to_owned();
            if delimited && key.ends_with('/') && key != prefix {
                page.prefixes.push(key);
            } else {
                page.objects.push((key, entry.metadata().content_length()));
            }
        }
        Ok(page)
    }

    fn any_below(&self, prefix: &str) -> io::Result<bool> {
        let (op, owned) = (self.operator.clone(), prefix.to_owned());
        let found = block(async move {
            use futures::TryStreamExt;
            Ok(async {
                let mut lister = op.lister_with(&owned).await?;
                Ok::<bool, opendal::Error>(lister.try_next().await?.is_some())
            }
            .await)
        })?;
        match found {
            Ok(found) => Ok(found),
            Err(err) if err.kind() == StoreErrorKind::NotFound => Ok(false),
            Err(err) => Err(self.error(prefix, err)),
        }
    }

    fn make_dir(&self, dir_key: &str) -> io::Result<()> {
        if !self.operator.info().full_capability().create_dir {
            return self.put(dir_key, &[], false).map(|_| ());
        }
        let (op, owned) = (self.operator.clone(), dir_key.to_owned());
        block(async move { Ok(op.create_dir(&owned).await) })?
            .map_err(|err| self.error(dir_key, err))
    }

    fn copy(&self, from: &str, to: &str) -> io::Result<()> {
        if !self.operator.info().full_capability().copy {
            let Some((bytes, _)) = self.get(from, None, None)? else {
                return Err(io::Error::other(format!("'{from}' changed while copied")));
            };
            return self.put(to, &bytes, false).map(|_| ());
        }
        let (op, source, target) = (self.operator.clone(), from.to_owned(), to.to_owned());
        block(async move { Ok(op.copy(&source, &target).await) })?
            .map(|_| ())
            .map_err(|err| self.error(from, err))
    }

    fn rename(&self, from: &str, to: &str) -> io::Result<()> {
        if !self.operator.info().full_capability().rename {
            self.copy(from, to)?;
            return self.delete(from);
        }
        let (op, source, target) = (self.operator.clone(), from.to_owned(), to.to_owned());
        block(async move { Ok(op.rename(&source, &target).await) })?
            .map_err(|err| self.error(from, err))
    }

    fn conditional_reads(&self) -> bool {
        self.operator.info().full_capability().read_with_if_match
    }

    fn offload(&self, job: Box<dyn FnOnce() + Send>) {
        RUNTIME.spawn_blocking(job);
    }
}
