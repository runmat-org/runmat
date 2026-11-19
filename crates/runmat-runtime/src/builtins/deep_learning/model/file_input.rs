//! Read model files through the shared selected input owner.
use crate::context::selected_file_input::CapturedFileInput;
use std::{io, path::Path};

pub(in crate::builtins) async fn read_model_file(
    path: &Path,
    maximum: usize,
    format: &'static str,
) -> io::Result<Vec<u8>> {
    CapturedFileInput::capture(path, format)?
        .read(maximum, false)
        .await
}

/// Keep one provider, resolved root and lease for known relative members.
/// Each read snapshots its file, without claiming an atomic directory snapshot.
pub(super) struct ModelFolderInput(CapturedFileInput);

impl ModelFolderInput {
    pub(super) fn capture(path: &Path, format: &'static str) -> io::Result<Self> {
        CapturedFileInput::capture(path, format).map(Self)
    }

    pub(super) async fn read(&self, member: &'static str, maximum: usize) -> io::Result<Vec<u8>> {
        self.0.read_member(Path::new(member), maximum).await
    }

    pub(super) fn check(&self) -> io::Result<()> {
        self.0.check()
    }
}
