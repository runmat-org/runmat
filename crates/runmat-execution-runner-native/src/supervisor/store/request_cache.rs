//! Retain only a bounded set of already validated, self-contained Graph requests.
//! File contents, never timestamps or path identity alone, authenticate a hit.

use super::{JobId, JobStore, RequestSnapshot};
use runmat_execution::Digest;
use std::collections::VecDeque;

const MAX_CACHED_REQUESTS: usize = 8;
const MAX_CACHED_WIRE_BYTES: u64 = 2 * super::super::filesystem::MAX_PERSISTED_JSON_BYTES;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct GraphRequestIdentity {
    digest: Digest,
    wire_bytes: u64,
}

impl GraphRequestIdentity {
    pub(super) fn new(bytes: &[u8]) -> Self {
        Self {
            digest: Digest::sha256(bytes),
            wire_bytes: bytes.len() as u64,
        }
    }
}

#[derive(Default)]
pub(super) struct GraphRequestCache {
    ordered: VecDeque<(GraphRequestIdentity, RequestSnapshot)>,
    wire_bytes: u64,
}

impl GraphRequestCache {
    fn retain(&mut self, identity: GraphRequestIdentity, snapshot: &RequestSnapshot) {
        if identity.wire_bytes > MAX_CACHED_WIRE_BYTES {
            return;
        }
        if let Some(index) = self
            .ordered
            .iter()
            .position(|(_, cached)| cached.0.handle.id == snapshot.0.handle.id)
        {
            if let Some((old, _)) = self.ordered.remove(index) {
                self.wire_bytes -= old.wire_bytes;
            }
        }
        while self.ordered.len() >= MAX_CACHED_REQUESTS
            || self.wire_bytes + identity.wire_bytes > MAX_CACHED_WIRE_BYTES
        {
            let (old, _) = self
                .ordered
                .pop_front()
                .expect("cache accounting agrees with retained entries");
            self.wire_bytes -= old.wire_bytes;
        }
        self.ordered.push_back((identity, snapshot.clone()));
        self.wire_bytes += identity.wire_bytes;
    }
}

impl JobStore {
    pub(in crate::supervisor) fn cached_graph_request(&self, id: JobId) -> Option<RequestSnapshot> {
        self.graph_requests
            .lock()
            .expect("graph request cache poisoned")
            .ordered
            .iter()
            .find(|(_, snapshot)| snapshot.0.handle.id == id)
            .map(|(_, snapshot)| snapshot.clone())
    }

    pub(super) fn remember_graph_request(&self, snapshot: &RequestSnapshot) {
        if let Some(identity) = snapshot.1 {
            self.graph_requests
                .lock()
                .expect("graph request cache poisoned")
                .retain(identity, snapshot);
        }
    }
}
