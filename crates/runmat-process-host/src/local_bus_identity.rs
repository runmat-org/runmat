//! Identity checks shared by the Linux desktop portal and private bus fixture.

use std::{
    ffi::OsStr,
    fs,
    os::unix::fs::{FileTypeExt, MetadataExt},
    path::Path,
};

pub(crate) fn owned_runtime_directory(path: &Path, uid: u32) -> Option<(u64, u64)> {
    let metadata = fs::symlink_metadata(path).ok()?;
    (metadata.is_dir() && metadata.uid() == uid && metadata.mode() & 0o077 == 0)
        .then(|| (metadata.dev(), metadata.ino()))
}

pub(crate) fn owned_socket_identity(path: &Path, uid: Option<u32>) -> Option<(u64, u64)> {
    let metadata = fs::symlink_metadata(path).ok()?;
    (metadata.file_type().is_socket() && uid.is_none_or(|uid| metadata.uid() == uid))
        .then(|| (metadata.dev(), metadata.ino()))
}

pub(crate) fn selected_guid<'a>(
    advertised: Option<&'a OsStr>,
    expected: &str,
) -> Option<Option<&'a str>> {
    let Some(value) = advertised else {
        return Some(None);
    };
    let value = value.to_str()?;
    if value == expected {
        return Some(None);
    }
    let guid = value.strip_prefix(expected)?.strip_prefix(",guid=")?;
    (guid.len() == 32 && guid.bytes().all(|byte| byte.is_ascii_hexdigit())).then_some(Some(guid))
}
