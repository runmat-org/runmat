//! A frame route that survives the end of its connection.
//!
//! The route numbers, keeps and repeats frames below the application's
//! encryption. The protocol above it doesn't notice a new connection: worker,
//! attempts, leases and pending requests all stay.
//!
//! # Why no key and nonce pair is used twice
//!
//! Every frame has its own key and nonce, derived from the run key, a random
//! 32-byte salt and a context with run, session, direction, frame kind,
//! sequence, key epoch, and digest and length of the plaintext.
//!
//! - A repeated data frame is the stored [`WireFrame`], byte for byte. The
//!   route has neither the run key nor the data session, so it can't encrypt
//!   data at all.
//! - Position messages have two sessions of their own, with directions no data
//!   frame uses ([`position::PositionSession`]). Their contexts differ from
//!   those of the data even at equal sequences.
//! - Both position sessions live as long as the route and are never created
//!   anew for a new connection, so their sequences only rise. A position
//!   message is sealed freshly each time and is never written twice.
//! - A new process with the same run and allocation starts at sequence 0
//!   again. Its salts are new random values, and a session refuses to use a
//!   salt a second time.
//!
//! # Why an old position message has no effect
//!
//! A confirmation counts only if it repeats the random instance and the
//! current connection number of the side that reads it. A recorded message
//! can't contain either.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use runmat_execution_transport_native::frame::{FrameKind, WireFrame};
use tokio::sync::{watch, Notify};
use tokio::time::Instant;

use super::route::RemoteFrameRoute;
use crate::{NativeExecutionError, NativeExecutionResult};

mod link;
mod position;
mod task;

pub(crate) use link::{connect_failure, connect_relay, ConnectFailure, FrameLink, RouteConnector};
pub(crate) use position::{PositionSession, RouteSide};

/// Bounds of a route. Tests shorten the times.
#[derive(Clone, Debug)]
pub(crate) struct RouteLimits {
    /// Frames kept until the other side has taken them over.
    pub buffer_bytes: usize,
    /// Part of the buffer that only small frames may use, so that a cancel
    /// never waits for a large transfer.
    pub small_frame_reserve_bytes: usize,
    pub small_frame_bytes: usize,
    /// Kept for a peer that hasn't said yet whether it can resume.
    pub unknown_peer_bytes: usize,
    pub confirm_bytes: usize,
    pub confirm_frames: u64,
    pub confirm_after: Duration,
    pub sign_of_life: Duration,
    /// Without an authenticated frame for this long the connection is lost.
    pub silence: Duration,
    /// Counted from the last authenticated frame of the other side.
    pub restore_within: Duration,
    pub retry_pauses: Vec<Duration>,
    pub connect_timeout: Duration,
    pub greeting_repeat: Duration,
    /// Frames unconfirmed for this long, while the other side is heard, are
    /// repeated.
    pub repeat_after: Duration,
    /// Unconfirmed frames on the way at once. The relay ends a connection
    /// whose reader falls 64 frames behind.
    pub window_frames: u64,
    pub window_bytes: usize,
    pub close_within: Duration,
}

impl Default for RouteLimits {
    fn default() -> Self {
        const MIB: usize = 1024 * 1024;
        Self {
            buffer_bytes: 32 * MIB,
            small_frame_reserve_bytes: MIB,
            small_frame_bytes: 64 * 1024,
            unknown_peer_bytes: 8 * MIB,
            confirm_bytes: 4 * MIB,
            confirm_frames: 16,
            confirm_after: Duration::from_secs(1),
            sign_of_life: Duration::from_secs(20),
            silence: Duration::from_secs(60),
            restore_within: Duration::from_secs(300),
            retry_pauses: [1, 2, 4, 8, 10].map(Duration::from_secs).to_vec(),
            connect_timeout: Duration::from_secs(45),
            greeting_repeat: Duration::from_secs(5),
            repeat_after: Duration::from_secs(40),
            window_frames: 32,
            window_bytes: 8 * MIB,
            close_within: Duration::from_secs(5),
        }
    }
}

/// What a caller with a time limit needs to know about its route.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RouteHealth {
    pub open: bool,
    /// When the current connection became usable.
    pub opened_at: Instant,
    /// The other side sends signs of life, so its silence means something.
    pub proves_life: bool,
    pub heard_at: Instant,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PeerSupport {
    Unknown,
    Resumes,
    /// The other side can't resume, or frames it would need are gone.
    Never,
}

struct State {
    /// Frames from sequence `confirmed` up to `next_sequence`.
    queued: VecDeque<Arc<WireFrame>>,
    confirmed: u64,
    next_to_write: u64,
    next_sequence: u64,
    buffered_bytes: usize,
    reserved_bytes: usize,
    delivered: VecDeque<WireFrame>,
    delivered_bytes: usize,
    next_delivery: u64,
    /// The first sequence the reader hasn't authenticated.
    taken: u64,
    unreported_frames: u64,
    unreported_bytes: usize,
    first_unreported: Option<Instant>,
    heard_at: Instant,
    peer: PeerSupport,
    restorable: bool,
    closing: Option<Instant>,
    ended: Option<String>,
}

struct Shared {
    state: Mutex<State>,
    /// Wakes the route's task.
    work: Notify,
    room: Notify,
    inbound: Notify,
    done: Notify,
    health: watch::Sender<RouteHealth>,
    limits: RouteLimits,
}

impl Shared {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("resumable route poisoned")
    }

    fn release(&self, bytes: usize) {
        self.state().reserved_bytes -= bytes;
        self.room.notify_waiters();
    }

    fn end(&self, reason: String) {
        {
            let mut state = self.state();
            state.ended.get_or_insert(reason);
            state.queued.clear();
            state.buffered_bytes = 0;
        }
        self.health.send_modify(|health| health.open = false);
        self.room.notify_waiters();
        self.inbound.notify_waiters();
        self.done.notify_waiters();
    }

    fn close(&self) {
        self.state().closing.get_or_insert_with(Instant::now);
        self.work.notify_one();
    }
}

/// Room in the route's buffer for one frame.
pub(crate) struct SendPermit {
    shared: Arc<Shared>,
    bytes: usize,
}

impl SendPermit {
    /// Queues the frame without waiting, so frames sealed under one lock keep
    /// their order.
    pub(crate) fn send(self, frame: WireFrame) -> NativeExecutionResult<()> {
        {
            let mut state = self.shared.state();
            if let Some(reason) = &state.ended {
                return Err(ended(reason));
            }
            if frame.sequence != state.next_sequence {
                return Err(ended("frames were sealed and queued in different orders"));
            }
            state.next_sequence += 1;
            state.buffered_bytes += frame.payload.len();
            state.queued.push_back(Arc::new(frame));
        }
        self.shared.work.notify_one();
        Ok(())
    }
}

impl Drop for SendPermit {
    fn drop(&mut self) {
        self.shared.release(self.bytes);
    }
}

pub(crate) struct ResumableRoute {
    shared: Arc<Shared>,
    task: tokio::task::AbortHandle,
}

impl ResumableRoute {
    /// Starts on an open connection. Without a connector the route ends with
    /// its first connection.
    pub(crate) fn start(
        link: Arc<dyn FrameLink>,
        connector: Option<Box<dyn RouteConnector>>,
        session: PositionSession,
        limits: RouteLimits,
    ) -> Self {
        let now = Instant::now();
        let (health, _) = watch::channel(RouteHealth {
            open: true,
            opened_at: now,
            proves_life: false,
            heard_at: now,
        });
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                queued: VecDeque::new(),
                confirmed: 0,
                next_to_write: 0,
                next_sequence: 0,
                buffered_bytes: 0,
                reserved_bytes: 0,
                delivered: VecDeque::new(),
                delivered_bytes: 0,
                next_delivery: 0,
                taken: 0,
                unreported_frames: 0,
                unreported_bytes: 0,
                first_unreported: None,
                heard_at: now,
                peer: if connector.is_some() {
                    PeerSupport::Unknown
                } else {
                    PeerSupport::Never
                },
                restorable: true,
                closing: None,
                ended: None,
            }),
            work: Notify::new(),
            room: Notify::new(),
            inbound: Notify::new(),
            done: Notify::new(),
            health,
            limits,
        });
        let task = tokio::spawn(task::run(Arc::clone(&shared), link, connector, session));
        Self {
            shared,
            task: task.abort_handle(),
        }
    }
}

impl Drop for ResumableRoute {
    fn drop(&mut self) {
        // The task writes what is queued and ends within `close_within`.
        self.shared.close();
    }
}

#[async_trait]
impl RemoteFrameRoute for ResumableRoute {
    async fn reserve(&self, plaintext_bytes: usize) -> NativeExecutionResult<Option<SendPermit>> {
        let limits = &self.shared.limits;
        // Salt, digest, authentication tag and encoding need far less.
        let bytes = plaintext_bytes.saturating_add(1024);
        let bound = if bytes <= limits.small_frame_bytes {
            limits.buffer_bytes
        } else {
            limits.buffer_bytes - limits.small_frame_reserve_bytes
        };
        loop {
            let room = self.shared.room.notified();
            tokio::pin!(room);
            room.as_mut().enable();
            {
                let mut state = self.shared.state();
                if let Some(reason) = &state.ended {
                    return Err(ended(reason));
                }
                let used = state.buffered_bytes + state.reserved_bytes;
                // A frame above the whole bound is refused when it is sealed.
                if used == 0 || used.saturating_add(bytes) <= bound {
                    state.reserved_bytes += bytes;
                    return Ok(Some(SendPermit {
                        shared: Arc::clone(&self.shared),
                        bytes,
                    }));
                }
            }
            room.await;
        }
    }

    async fn send(&self, _frame: WireFrame) -> NativeExecutionResult<()> {
        Err(ended("a resumable route takes frames through a permit"))
    }

    async fn receive(&self) -> NativeExecutionResult<WireFrame> {
        loop {
            let inbound = self.shared.inbound.notified();
            tokio::pin!(inbound);
            inbound.as_mut().enable();
            {
                let mut state = self.shared.state();
                if let Some(frame) = state.delivered.pop_front() {
                    state.delivered_bytes -= frame.payload.len();
                    state.unreported_bytes += frame.payload.len();
                    drop(state);
                    self.shared.work.notify_one();
                    return Ok(frame);
                }
                if let Some(reason) = &state.ended {
                    return Err(ended(reason));
                }
            }
            inbound.await;
        }
    }

    fn taken(&self, sequence: u64) {
        let mut state = self.shared.state();
        state.taken = state.taken.max(sequence.saturating_add(1));
        state.heard_at = Instant::now();
        let first = state.first_unreported.is_none();
        state.first_unreported.get_or_insert_with(Instant::now);
        state.unreported_frames += 1;
        let due = state.unreported_frames >= self.shared.limits.confirm_frames
            || state.unreported_bytes >= self.shared.limits.confirm_bytes;
        let wake = state.peer == PeerSupport::Resumes && (first || due);
        drop(state);
        if wake {
            self.shared.work.notify_one();
        }
    }

    fn peer_can_resume(&self) {
        let mut state = self.shared.state();
        if state.peer == PeerSupport::Unknown {
            state.peer = PeerSupport::Resumes;
            drop(state);
            self.shared.work.notify_one();
        }
    }

    fn health(&self) -> Option<watch::Receiver<RouteHealth>> {
        Some(self.shared.health.subscribe())
    }

    fn stop_restoring(&self) {
        self.shared.state().restorable = false;
        self.shared.work.notify_one();
    }

    fn close(&self) {
        self.shared.close();
    }

    async fn finish(&self) {
        self.shared.close();
        while !self.task.is_finished() {
            let done = self.shared.done.notified();
            tokio::pin!(done);
            done.as_mut().enable();
            if self.shared.state().ended.is_some() {
                break;
            }
            done.await;
        }
    }
}

/// Position frames never reach the reader, so a data reader may rely on this.
fn is_data(frame: &WireFrame) -> bool {
    frame.kind != FrameKind::Position
}

fn ended(reason: &str) -> NativeExecutionError {
    NativeExecutionError::Protocol(reason.to_string())
}

#[cfg(test)]
mod tests;
