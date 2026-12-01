//! Internet locations (`https://host/path`): read only, with no listing.

use std::io;
use std::ops::Range;

use super::{ListPage, ObjectApi, ObjectHead};
use crate::remote_location::RemoteLocation;

/// An [`ObjectApi`] whose objects can be read but not written, deleted or
/// listed. A web server has no folders, so no key is a folder.
pub(crate) struct ReadOnlyApi<A> {
    inner: A,
    base: RemoteLocation,
}

impl<A: ObjectApi> ReadOnlyApi<A> {
    pub(crate) fn new(inner: A, base: RemoteLocation) -> Self {
        Self {
            inner,
            base: base.with_key(String::new()),
        }
    }

    fn refused(&self, key: &str, what: &str) -> io::Error {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "'{}' is an internet location; internet locations are read only ({what} is not available)",
                self.base.with_key(key.trim_end_matches('/'))
            ),
        )
    }
}

impl<A: ObjectApi> ObjectApi for ReadOnlyApi<A> {
    fn head(&self, key: &str) -> io::Result<Option<ObjectHead>> {
        if key.is_empty() || key.ends_with('/') {
            return Ok(None);
        }
        Ok(self.inner.head(key)?.map(|head| ObjectHead {
            folder: false,
            ..head
        }))
    }

    fn get(
        &self,
        key: &str,
        range: Option<Range<u64>>,
        if_match: Option<&str>,
    ) -> io::Result<Option<(Vec<u8>, Option<String>)>> {
        self.inner.get(key, range, if_match)
    }

    fn put(&self, key: &str, _bytes: &[u8], _if_absent: bool) -> io::Result<bool> {
        Err(self.refused(key, "writing"))
    }

    fn delete(&self, key: &str) -> io::Result<()> {
        Err(self.refused(key, "deleting"))
    }

    fn list(&self, prefix: &str, _delimited: bool, _token: Option<&str>) -> io::Result<ListPage> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "'{}' is an internet location; internet locations cannot be listed, so name each file",
                self.base.with_key(prefix.trim_end_matches('/'))
            ),
        ))
    }

    fn any_below(&self, _prefix: &str) -> io::Result<bool> {
        Ok(false)
    }

    fn make_dir(&self, dir_key: &str) -> io::Result<()> {
        Err(self.refused(dir_key, "creating a folder"))
    }

    fn copy(&self, _from: &str, to: &str) -> io::Result<()> {
        Err(self.refused(to, "writing"))
    }

    fn rename(&self, from: &str, _to: &str) -> io::Result<()> {
        Err(self.refused(from, "moving"))
    }

    fn conditional_reads(&self) -> bool {
        self.inner.conditional_reads()
    }

    fn missing_version_hint(&self) -> Option<&'static str> {
        Some("the web server sent no ETag for it")
    }

    fn offload(&self, job: Box<dyn FnOnce() + Send>) {
        self.inner.offload(job)
    }
}
