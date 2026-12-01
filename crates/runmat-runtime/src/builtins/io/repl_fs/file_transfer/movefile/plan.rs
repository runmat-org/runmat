use std::io;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy)]
pub(super) enum DestinationPolicy {
    New,
    ReplaceCompatible,
}

#[derive(Debug, Clone)]
pub(super) struct MovePlanEntry {
    pub(super) source: PathBuf,
    pub(super) source_display: String,
    pub(super) target: PathBuf,
    pub(super) target_display: String,
    pub(super) destination_policy: DestinationPolicy,
}

pub(super) struct MoveFailure {
    pub(super) source: String,
    pub(super) target: String,
    pub(super) error: io::Error,
}

pub(super) async fn execute(
    fs: &mut super::super::authority::TransferFilesystem,
    entries: &[MovePlanEntry],
) -> crate::BuiltinResult<Result<(), MoveFailure>> {
    for entry in entries {
        fs.checkpoint().await?;
        if fs.same_path(&entry.source, &entry.target).await {
            continue;
        }
        if fs.is_descendant(&entry.source, &entry.target).await {
            return Ok(Err(failure(
                entry,
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "cannot move a directory into its own descendant",
                ),
            )));
        }
        let result = match entry.destination_policy {
            DestinationPolicy::New => fs.rename(&entry.source, &entry.target).await,
            DestinationPolicy::ReplaceCompatible => {
                fs.rename_replace(&entry.source, &entry.target).await
            }
        };
        let result = match result {
            Err(error) if moves_by_copy(&error, entry) => move_by_copy(fs, entry).await?,
            other => other,
        };
        if let Err(error) = result {
            // The provider may complete at the same instant cancellation wins.
            // Resolve invocation cancellation before converting an ordinary
            // filesystem failure into movefile's status-zero result.
            fs.checkpoint().await?;
            return Ok(Err(failure(entry, error)));
        }
    }
    Ok(Ok(()))
}

/// A rename cannot cross storage locations (a local folder and a remote
/// location, two buckets, or two drives), and object stores cannot rename a
/// folder. movefile then copies the source to the destination and removes
/// the source.
fn moves_by_copy(error: &io::Error, entry: &MovePlanEntry) -> bool {
    match error.kind() {
        io::ErrorKind::CrossesDevices => true,
        io::ErrorKind::Unsupported => [&entry.source, &entry.target]
            .iter()
            .any(|path| runmat_filesystem::remote_location::is_remote_location(path)),
        _ => false,
    }
}

async fn move_by_copy(
    fs: &mut super::super::authority::TransferFilesystem,
    entry: &MovePlanEntry,
) -> crate::BuiltinResult<io::Result<()>> {
    let directory = match fs.metadata(&entry.source).await {
        Ok(metadata) => metadata.is_dir(),
        Err(error) => return Ok(Err(error)),
    };
    if matches!(
        entry.destination_policy,
        DestinationPolicy::ReplaceCompatible
    ) {
        if let Err(error) = fs.remove_existing(&entry.target, directory).await {
            return Ok(Err(error));
        }
    }
    let copied =
        super::super::copyfile::filesystem::copy(fs, &entry.source, &entry.target, directory).await;
    match copied {
        Ok(()) => {}
        Err(super::super::authority::CopyOperationError::Filesystem(error)) => {
            return Ok(Err(error))
        }
        Err(super::super::authority::CopyOperationError::Execution(error)) => {
            // Cancellation or a spent budget ends the invocation.
            fs.checkpoint().await?;
            return Ok(Err(io::Error::other(error.to_string())));
        }
    }
    Ok(if directory {
        fs.remove_dir_all(&entry.source).await
    } else {
        fs.remove_file(&entry.source).await
    })
}

fn failure(entry: &MovePlanEntry, error: io::Error) -> MoveFailure {
    MoveFailure {
        source: entry.source_display.clone(),
        target: entry.target_display.clone(),
        error,
    }
}
