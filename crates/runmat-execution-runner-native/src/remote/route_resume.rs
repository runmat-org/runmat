//! How a worker tells its driver that it can restore a lost connection.
//!
//! The protocol's envelopes refuse unknown fields, and a higher version would
//! refuse every pair of an old and a new program. A driver ignores progress of
//! a request it doesn't know, so the worker sends one such message, and only a
//! driver that knows it answers with a greeting on the route.

use serde::{Deserialize, Serialize};

use super::protocol::{RemoteWorkerOutcome, RemoteWorkerReply, REMOTE_WORKER_PROTOCOL_VERSION};
use crate::ProgramProgress;

const CORRELATION: &str = "route-resume-v1";
const MEDIA_TYPE: &str = "application/vnd.runmat.route-resume+json";
const VALUE_SCHEMA: &str = "runmat.route-resume.v1";

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Announcement {
    schema_version: u16,
}

pub(super) fn announcement() -> RemoteWorkerReply {
    RemoteWorkerReply {
        schema_version: REMOTE_WORKER_PROTOCOL_VERSION,
        correlation_id: CORRELATION.into(),
        outcome: RemoteWorkerOutcome::Progress {
            attempt_id: runmat_execution::identity::AttemptId::derive(&[CORRELATION.as_bytes()]),
            progress: ProgramProgress {
                schema_version: crate::protocol::NATIVE_WORKER_MESSAGE_SCHEMA_V2,
                sequence: 1,
                media_type: MEDIA_TYPE.into(),
                value_schema: VALUE_SCHEMA.into(),
                payload: serde_json::to_vec(&Announcement { schema_version: 1 })
                    .expect("a number is valid JSON"),
            },
        },
    }
}

/// `progress` has passed its own validation.
pub(super) fn is_announcement(correlation_id: &str, progress: &ProgramProgress) -> bool {
    correlation_id == CORRELATION
        && progress.media_type == MEDIA_TYPE
        && progress.value_schema == VALUE_SCHEMA
        && serde_json::from_slice::<Announcement>(&progress.payload)
            .is_ok_and(|announcement| announcement.schema_version == 1)
}
