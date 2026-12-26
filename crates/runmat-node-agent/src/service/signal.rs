//! A driver knows when the server has something for this node, and says so with an empty file. The
//! file carries no authority and is not read: the node agent only asks the server earlier than
//! with its next heartbeat. The code of a run can write such files too, so the service limits how
//! often it follows them.

use std::path::Path;

use crate::allocation::DriverClockScope;

/// What the drivers of this node wait for. Several signals for the same count as one.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct Signals {
    /// The end of a clock observation is demanded.
    pub(super) clock_end: bool,
    /// Workers are placed.
    pub(super) workers: bool,
}

/// Take the signals of the drivers. Each is taken before the server is asked, so that one that
/// comes meanwhile counts for the next time.
pub(super) fn take(scopes: &[DriverClockScope]) -> Signals {
    let mut signals = Signals::default();
    for scope in scopes {
        signals.clock_end |= taken(&scope.signal_directory, "clock-end");
        signals.workers |= taken(&scope.signal_directory, "workers");
    }
    signals
}

fn taken(directory: &Path, name: &str) -> bool {
    let path = directory.join(name);
    let (Ok(parent), Ok(file)) = (
        std::fs::symlink_metadata(directory),
        std::fs::symlink_metadata(&path),
    ) else {
        return false;
    };
    // What cannot be removed is no signal, because it would be there again each time.
    parent.is_dir()
        && file.is_file()
        && same_owner(&parent, &file)
        && std::fs::remove_file(path).is_ok()
}

/// The node agent has made the directory itself.
#[cfg(unix)]
fn same_owner(directory: &std::fs::Metadata, file: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    directory.uid() == file.uid()
}

#[cfg(not(unix))]
fn same_owner(_: &std::fs::Metadata, _: &std::fs::Metadata) -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_regular_file_is_a_signal_and_it_counts_once() {
        let root = tempfile::tempdir().unwrap();
        let scope = |name: &str| {
            let signal_directory = root.path().join(name);
            std::fs::create_dir(&signal_directory).unwrap();
            DriverClockScope {
                run_id: "run".into(),
                allocation_lease_id: name.into(),
                allocation_fence: 1,
                process_launch_nonce: [1; 16],
                clock_domain_nonce: [2; 16],
                request_directory: root.path().into(),
                receipt_directory: root.path().into(),
                signal_directory,
            }
        };
        let scopes = [scope("one"), scope("two")];
        assert_eq!(take(&scopes), Signals::default());
        for scope in &scopes {
            std::fs::write(scope.signal_directory.join("clock-end"), "any").unwrap();
        }
        let expected = Signals {
            clock_end: true,
            workers: false,
        };
        assert_eq!(take(&scopes), expected);
        assert_eq!(take(&scopes), Signals::default());

        let directory = &scopes[0].signal_directory;
        std::fs::create_dir(directory.join("clock-end")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(root.path(), directory.join("workers")).unwrap();
        std::fs::write(directory.join("other"), "").unwrap();
        assert_eq!(take(&scopes), Signals::default());
    }
}
