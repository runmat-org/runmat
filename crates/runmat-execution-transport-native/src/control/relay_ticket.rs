//! How a cluster worker gets a new relay ticket from the agent of its node.
//!
//! A ticket opens one connection. When a connection ends, the worker writes a
//! request into a folder of its allocation and the node agent answers with a
//! ticket in the same folder.
//!
//! The folder decides the allocation, never the content of a request. The
//! programs of a run work under the same account as the worker and can write
//! requests or read a ticket. That gives them nothing beyond their own
//! allocation, which they already have. Tickets never appear in a message:
//! errors name only the request.

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Names the folder in the worker's environment.
pub const RELAY_TICKET_DIRECTORY: &str = "RUNMAT_EXECUTION_RELAY_TICKET_DIRECTORY";
pub const RELAY_TICKET_FOLDER: &str = "relay-tickets";
const SCHEMA_VERSION: u16 = 1;
const MAX_FILE_BYTES: u64 = 4096;
/// More files than this are never looked at.
const MAX_FILES: usize = 64;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct TicketRequest {
    schema_version: u16,
    request: u64,
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RelayTicket {
    pub relay_path: String,
    pub relay_protocol: String,
    pub relay_ticket: String,
}

impl std::fmt::Debug for RelayTicket {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("RelayTicket { .. }")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RelayTicketAnswer {
    Ticket(RelayTicket),
    /// The server refuses this allocation; another request is pointless.
    Refused(String),
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AnswerFile {
    schema_version: u16,
    request: u64,
    answer: RelayTicketAnswer,
}

/// The folder of one allocation.
#[derive(Debug, Clone)]
pub struct RelayTicketFolder(PathBuf);

impl RelayTicketFolder {
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        Self(directory.into())
    }

    /// Creates the folder of a new worker, readable by its owner only.
    pub fn create(sandbox: &Path) -> std::io::Result<Self> {
        let directory = sandbox.join(RELAY_TICKET_FOLDER);
        std::fs::create_dir(&directory)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o700))?;
        }
        Ok(Self(directory))
    }

    pub fn path(&self) -> &Path {
        &self.0
    }

    /// Worker: asks for a ticket. Numbers rise with every request.
    pub fn request(&self, request: u64) -> std::io::Result<()> {
        let _ = std::fs::remove_file(self.ticket_path(request));
        self.publish(
            &self.request_path(request),
            &serde_json::to_vec(&TicketRequest {
                schema_version: SCHEMA_VERSION,
                request,
            })?,
        )
    }

    /// Worker: gives up a request, or tidies up after its answer.
    pub fn withdraw(&self, request: u64) {
        let _ = std::fs::remove_file(self.request_path(request));
        let _ = std::fs::remove_file(self.ticket_path(request));
    }

    /// Worker: the answer, once it is there. Reading deletes it.
    pub fn take_answer(&self, request: u64) -> std::io::Result<Option<RelayTicketAnswer>> {
        let path = self.ticket_path(request);
        let bytes = match read_owned(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        };
        std::fs::remove_file(&path)?;
        // The parser's own message could quote the content.
        let file: AnswerFile =
            serde_json::from_slice(&bytes).map_err(|_| invalid("the answer is malformed"))?;
        if file.schema_version != SCHEMA_VERSION || file.request != request {
            return Err(invalid("the answer belongs to another request"));
        }
        Ok(Some(file.answer))
    }

    /// Agent: the newest request above `answered`. The name says everything, so
    /// the file isn't opened: a program could put a pipe in its place, and the
    /// agent would wait for it. Older and foreign files are
    /// removed; the last problem found is returned with the request.
    pub fn newest_request(
        &self,
        answered: u64,
    ) -> std::io::Result<(Option<u64>, Option<std::io::Error>)> {
        let mut newest = None;
        let mut problem = None;
        for entry in std::fs::read_dir(&self.0)?.take(MAX_FILES) {
            let entry = entry?;
            let name = entry.file_name();
            let Some(number) = name
                .to_str()
                .and_then(|name| name.strip_prefix("request-"))
                .and_then(|name| name.strip_suffix(".json"))
            else {
                continue;
            };
            let valid = number
                .parse::<u64>()
                .ok()
                .filter(|parsed| parsed.to_string() == number && *parsed > answered)
                .ok_or_else(|| invalid("a ticket request has a number that was already used"))
                .and_then(|parsed| check_owned(&entry.path()).map(|()| parsed));
            match valid {
                Ok(number) => newest = newest.max(Some(number)),
                // The worker has just withdrawn it.
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    let _ = std::fs::remove_file(entry.path());
                    problem = Some(error);
                }
            }
        }
        Ok((newest, problem))
    }

    /// Agent: whether the worker still waits.
    pub fn is_requested(&self, request: u64) -> bool {
        std::fs::symlink_metadata(self.request_path(request)).is_ok()
    }

    /// Agent: writes the answer and removes the request.
    pub fn answer(&self, request: u64, answer: RelayTicketAnswer) -> std::io::Result<()> {
        self.publish(
            &self.ticket_path(request),
            &serde_json::to_vec(&AnswerFile {
                schema_version: SCHEMA_VERSION,
                request,
                answer,
            })?,
        )?;
        let _ = std::fs::remove_file(self.request_path(request));
        Ok(())
    }

    /// Agent: the process has ended, so nothing in the folder is needed.
    pub fn clear(&self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }

    fn request_path(&self, request: u64) -> PathBuf {
        self.0.join(format!("request-{request}.json"))
    }

    fn ticket_path(&self, request: u64) -> PathBuf {
        self.0.join(format!("ticket-{request}.json"))
    }

    fn publish(&self, destination: &Path, bytes: &[u8]) -> std::io::Result<()> {
        let name = destination
            .file_name()
            .expect("the names of this module are files")
            .to_string_lossy();
        let staged = self.0.join(format!(".{name}.pending"));
        match std::fs::remove_file(&staged) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error),
            _ => {}
        }
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = options.open(&staged)?;
        file.write_all(bytes)?;
        drop(file);
        std::fs::rename(&staged, destination)
    }
}

/// A small regular file of this account. A link is refused.
fn check_owned(path: &Path) -> std::io::Result<()> {
    let metadata = std::fs::symlink_metadata(path)?;
    if !metadata.file_type().is_file() || metadata.len() > MAX_FILE_BYTES {
        return Err(invalid("a ticket file is not a small regular file"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        // The folder belongs to the account that uses it.
        let folder = std::fs::symlink_metadata(path.parent().unwrap_or(path))?;
        if metadata.uid() != folder.uid() {
            return Err(invalid("a ticket file belongs to another account"));
        }
    }
    Ok(())
}

fn read_owned(path: &Path) -> std::io::Result<Vec<u8>> {
    check_owned(path)?;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_FILE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(invalid("a ticket file is not a small regular file"));
    }
    Ok(bytes)
}

fn invalid(message: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests;
