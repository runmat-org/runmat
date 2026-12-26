//! The one task that owns a route's connection and moves its frames.

use rand::{Rng as _, RngCore as _};

use super::position::{PositionKind, PositionMessage};
use super::*;

const CANT_RESTORE: &str = "the connection between the main program and the worker ended, and the other side can't restore it; update RunMat on both machines";

/// Why one connection is over.
enum Ending {
    /// Another connection can continue the route.
    Lost(String),
    /// The route is over.
    Ended(String),
    /// Everything is written and this side is done.
    Closed,
}

struct Task {
    shared: Arc<Shared>,
    connector: Option<Box<dyn RouteConnector>>,
    session: PositionSession,
    instance: [u8; 16],
    connection: u64,
    /// The peer's instance and connection number as last received.
    peer: Option<([u8; 16], u64)>,
    /// The highest position sequence of a peer that has answered to this
    /// instance. From then on the peer's instance can't change.
    pinned: Option<u64>,
    /// Failed or short connections in a row.
    attempts: usize,
}

/// State of the current connection.
struct Connection {
    /// Data may flow. False until the peer has answered the greeting.
    open: bool,
    opened_at: Instant,
    hello_due: bool,
    position_due: bool,
    last_hello: Option<Instant>,
    last_position: Instant,
    /// The oldest unconfirmed frame and since when it has been that.
    waiting: Option<(u64, Instant)>,
    end_sent: bool,
}

pub(super) async fn run(
    shared: Arc<Shared>,
    first: Arc<dyn FrameLink>,
    connector: Option<Box<dyn RouteConnector>>,
    session: PositionSession,
) {
    let mut instance = [0_u8; 16];
    rand::rngs::OsRng.fill_bytes(&mut instance);
    let mut task = Task {
        shared,
        connector,
        session,
        instance,
        connection: 1,
        peer: None,
        pinned: None,
        attempts: 0,
    };
    let reason = task.serve_all(first).await;
    task.shared.end(reason);
}

impl Task {
    async fn serve_all(&mut self, first: Arc<dyn FrameLink>) -> String {
        let mut link = first;
        let mut greeted = true;
        loop {
            let reason = match self.serve(&link, greeted).await {
                Ending::Closed => {
                    let within = self.shared.limits.close_within;
                    if tokio::time::timeout(within, link.finish()).await.is_err() {
                        link.abort();
                    }
                    return "the route is closed".into();
                }
                Ending::Ended(reason) => {
                    link.abort();
                    return reason;
                }
                Ending::Lost(reason) => {
                    link.abort();
                    reason
                }
            };
            self.shared.health.send_modify(|health| health.open = false);
            link = match self.reconnect(reason).await {
                Ok(link) => link,
                Err(reason) => return reason,
            };
            greeted = false;
        }
    }

    /// Why a lost connection stays lost, if it does.
    fn final_loss(&self, reason: &str) -> Option<String> {
        let state = self.shared.state();
        if state.closing.is_some() || !state.restorable {
            return Some(reason.to_string());
        }
        if self.connector.is_none() {
            return Some(reason.to_string());
        }
        if state.peer != PeerSupport::Resumes {
            return Some(format!("{CANT_RESTORE}: {reason}"));
        }
        if state.heard_at.elapsed() >= self.shared.limits.restore_within {
            return Some(self.restore_expired(reason));
        }
        None
    }

    fn restore_expired(&self, reason: &str) -> String {
        let limit = self.shared.limits.restore_within;
        let limit = if limit.as_secs() >= 60 && limit.as_secs().is_multiple_of(60) {
            format!("{} minutes", limit.as_secs() / 60)
        } else {
            format!("{} seconds", limit.as_secs_f64())
        };
        format!(
            "the connection between the main program and the worker was lost and couldn't be restored within {limit}: {reason}"
        )
    }

    async fn reconnect(&mut self, mut reason: String) -> Result<Arc<dyn FrameLink>, String> {
        loop {
            if let Some(end) = self.final_loss(&reason) {
                return Err(end);
            }
            let deadline = self.shared.state().heard_at + self.shared.limits.restore_within;
            if self.attempts > 0 {
                let pauses = &self.shared.limits.retry_pauses;
                let pause = pauses
                    .get(self.attempts - 1)
                    .or(pauses.last())
                    .copied()
                    .unwrap_or_default();
                let pause = pause.mul_f64(rand::thread_rng().gen_range(1.0..1.25));
                let until = (Instant::now() + pause).min(deadline);
                loop {
                    tokio::select! {
                        () = tokio::time::sleep_until(until) => break,
                        () = self.shared.work.notified() => {
                            if let Some(end) = self.final_loss(&reason) {
                                return Err(end);
                            }
                        }
                    }
                }
                if Instant::now() >= deadline {
                    continue;
                }
            }
            self.attempts += 1;
            self.connection += 1;
            let connection = self.connection;
            let connector = self.connector.as_ref().expect("checked by final_loss");
            let connecting = tokio::time::timeout_at(
                (Instant::now() + self.shared.limits.connect_timeout).min(deadline),
                connector.connect(connection),
            );
            tokio::pin!(connecting);
            let result = loop {
                tokio::select! {
                    result = &mut connecting => break result,
                    () = self.shared.work.notified() => {
                        if let Some(end) = self.final_loss(&reason) {
                            return Err(end);
                        }
                    }
                }
            };
            match result {
                Ok(Ok(link)) => return Ok(link),
                Ok(Err(ConnectFailure::Final(refusal))) => {
                    return Err(format!(
                        "the connection between the main program and the worker was lost and can't be restored: {refusal}"
                    ));
                }
                Ok(Err(ConnectFailure::Retry(failure))) => reason = failure,
                Err(_) => reason = "the server didn't answer the connection request".into(),
            }
        }
    }

    async fn serve(&mut self, link: &Arc<dyn FrameLink>, greeted: bool) -> Ending {
        let now = Instant::now();
        let mut connection = Connection {
            open: greeted,
            opened_at: now,
            hello_due: !greeted,
            position_due: false,
            last_hello: None,
            last_position: now,
            waiting: None,
            end_sent: false,
        };
        let mut sending: Option<futures::future::BoxFuture<'static, Result<(), String>>> = None;
        loop {
            if let Some(ending) = self.time_limits(&mut connection) {
                return ending;
            }
            if sending.is_none() {
                match self.next_frame(&mut connection) {
                    Ok(Some(frame)) => {
                        let link = Arc::clone(link);
                        sending = Some(Box::pin(async move { link.send(frame).await }));
                    }
                    Ok(None) => {}
                    Err(ending) => return ending,
                }
            }
            let readable = self.readable();
            let wake = self.next_wake(&connection);
            tokio::select! {
                result = async { sending.as_mut().expect("guarded").await }, if sending.is_some() => {
                    sending = None;
                    if let Err(reason) = result {
                        return Ending::Lost(reason);
                    }
                }
                frame = link.receive(), if readable => match frame {
                    Ok(frame) => {
                        if let Some(ending) = self.received(&mut connection, frame) {
                            return ending;
                        }
                    }
                    Err(reason) => return Ending::Lost(reason),
                },
                () = self.shared.work.notified() => {}
                () = tokio::time::sleep_until(wake) => {}
            }
        }
    }

    /// Stops reading only when the reader above is far behind. A resuming
    /// peer has at most its own buffer on the way.
    fn readable(&self) -> bool {
        let state = self.shared.state();
        match state.peer {
            PeerSupport::Resumes => {
                state.delivered_bytes <= self.shared.limits.buffer_bytes.saturating_mul(2)
            }
            _ => state.delivered.len() < 64,
        }
    }

    fn next_frame(
        &mut self,
        connection: &mut Connection,
    ) -> Result<Option<Arc<WireFrame>>, Ending> {
        // The driver learns from the worker's announcement that it can resume,
        // and greets it on the running connection.
        let resumes = self.shared.state().peer == PeerSupport::Resumes;
        if resumes && self.pinned.is_none() && connection.last_hello.is_none() {
            connection.hello_due = true;
        }
        let kind = if connection.hello_due {
            Some(PositionKind::Hello)
        } else if connection.position_due {
            Some(PositionKind::Position)
        } else {
            None
        };
        if let Some(kind) = kind {
            return self.seal_position(connection, kind).map(Some);
        }
        let frame = {
            let mut state = self.shared.state();
            let state = &mut *state;
            if connection.open && state.next_to_write < state.next_sequence {
                let index = (state.next_to_write - state.confirmed) as usize;
                let window_full = state.peer == PeerSupport::Resumes && index > 0 && {
                    let bytes: usize = state
                        .queued
                        .iter()
                        .take(index)
                        .map(|frame| frame.payload.len())
                        .sum();
                    index as u64 >= self.shared.limits.window_frames
                        || bytes >= self.shared.limits.window_bytes
                };
                if window_full {
                    None
                } else {
                    let frame = Arc::clone(&state.queued[index]);
                    state.next_to_write += 1;
                    if state.peer == PeerSupport::Unknown
                        && state.buffered_bytes > self.shared.limits.unknown_peer_bytes
                    {
                        state.peer = PeerSupport::Never;
                    }
                    if state.peer == PeerSupport::Never {
                        // Nobody will ask for these frames again.
                        let written = state.next_to_write;
                        state.confirm(written);
                        self.shared.room.notify_waiters();
                    }
                    Some(frame)
                }
            } else {
                None
            }
        };
        if frame.is_some() {
            return Ok(frame);
        }
        let (closing, all_written) = {
            let state = self.shared.state();
            (
                state.closing.is_some(),
                state.next_to_write == state.next_sequence,
            )
        };
        if closing && (all_written || !connection.open) {
            if self.pinned.is_some() && connection.open && !connection.end_sent {
                connection.end_sent = true;
                return self.seal_position(connection, PositionKind::End).map(Some);
            }
            return Err(Ending::Closed);
        }
        Ok(None)
    }

    fn seal_position(
        &mut self,
        connection: &mut Connection,
        kind: PositionKind,
    ) -> Result<Arc<WireFrame>, Ending> {
        let next_expected = {
            let mut state = self.shared.state();
            state.unreported_frames = 0;
            state.unreported_bytes = 0;
            state.first_unreported = None;
            state.taken
        };
        let now = Instant::now();
        connection.last_position = now;
        connection.position_due = false;
        if kind == PositionKind::Hello {
            connection.hello_due = false;
            connection.last_hello = Some(now);
        }
        self.session
            .seal(&PositionMessage {
                schema_version: PositionMessage::SCHEMA_VERSION,
                kind,
                instance: self.instance,
                connection: self.connection,
                peer_instance: self.peer.map(|(instance, _)| instance),
                peer_connection: self.peer.map(|(_, connection)| connection),
                next_expected,
            })
            .map(Arc::new)
            .map_err(Ending::Ended)
    }

    fn received(&mut self, connection: &mut Connection, frame: WireFrame) -> Option<Ending> {
        if !is_data(&frame) {
            return self.position_received(connection, &frame);
        }
        let mut state = self.shared.state();
        if state.peer == PeerSupport::Resumes {
            if frame.sequence > state.next_delivery {
                // Frames are missing: ask for them, at most once a second.
                if connection
                    .last_hello
                    .is_none_or(|at| at.elapsed() >= self.shared.limits.confirm_after)
                {
                    connection.hello_due = true;
                }
                return None;
            }
            if frame.sequence < state.next_delivery {
                return None;
            }
        }
        // An older peer can write frames out of order. They pass as they come
        // and the reader's replay window decides, as on every other route.
        state.next_delivery = state.next_delivery.max(frame.sequence.saturating_add(1));
        state.delivered_bytes += frame.payload.len();
        state.delivered.push_back(frame);
        drop(state);
        self.shared.inbound.notify_waiters();
        None
    }

    fn position_received(
        &mut self,
        connection: &mut Connection,
        frame: &WireFrame,
    ) -> Option<Ending> {
        self.connector.as_ref()?;
        let message = self.session.open(frame)?;
        let echoed = message.peer_instance == Some(self.instance)
            && message.peer_connection == Some(self.connection);
        if let (Some(highest), Some((instance, number))) = (self.pinned, self.peer) {
            if message.instance != instance {
                // Only a live process can know the current echo.
                return echoed.then(|| {
                    Ending::Ended("another process has taken over the connection".into())
                });
            }
            if frame.sequence <= highest || message.connection < number {
                return None;
            }
            self.pinned = Some(frame.sequence);
        }
        let renewed = self.peer != Some((message.instance, message.connection));
        self.peer = Some((message.instance, message.connection));
        if message.kind == PositionKind::Hello {
            connection.position_due = true;
        }
        let mut state = self.shared.state();
        if state.peer == PeerSupport::Unknown {
            state.peer = PeerSupport::Resumes;
        }
        if state.peer == PeerSupport::Never {
            // Frames this side would have to repeat are gone.
            connection.position_due = false;
            return None;
        }
        let now = Instant::now();
        if echoed || self.pinned.is_some() {
            state.heard_at = now;
        }
        if !echoed {
            return None;
        }
        if self.pinned.is_none() {
            // The other side learns the same from the answer.
            connection.position_due = true;
        }
        self.pinned = Some(frame.sequence);
        let expected = message.next_expected;
        if expected < state.confirmed || expected > state.next_sequence {
            return Some(Ending::Ended(format!(
                "the other side expects frame {expected}, but only frames {} to {} can follow",
                state.confirmed, state.next_sequence
            )));
        }
        state.confirm(expected);
        let unconfirmed = expected < state.next_to_write;
        let stalled = match connection.waiting {
            Some((oldest, since)) if unconfirmed && oldest == expected => {
                since.elapsed() >= self.shared.limits.repeat_after
            }
            _ => {
                connection.waiting = unconfirmed.then_some((expected, now));
                false
            }
        };
        let opening = !connection.open;
        // Frames written before the other side's present connection can be lost.
        let reconnected = renewed && message.connection > 1;
        if message.kind == PositionKind::Hello || reconnected || opening || stalled {
            state.next_to_write = expected;
            connection.waiting = None;
        }
        drop(state);
        self.shared.room.notify_waiters();
        if opening {
            connection.open = true;
            connection.opened_at = now;
            connection.position_due = true;
        }
        self.shared.health.send_modify(|health| {
            if !health.open || renewed {
                health.opened_at = now;
            }
            health.open = true;
            health.proves_life = true;
            health.heard_at = now;
        });
        (message.kind == PositionKind::End)
            .then(|| Ending::Ended("the other side has closed the connection".into()))
    }

    /// Acts on every limit that has passed.
    fn time_limits(&mut self, connection: &mut Connection) -> Option<Ending> {
        let limits = &self.shared.limits;
        let state = self.shared.state();
        let now = Instant::now();
        if state
            .closing
            .is_some_and(|since| now >= since + limits.close_within)
        {
            return Some(Ending::Closed);
        }
        if self.connection > 1 && !connection.open && !state.restorable {
            return Some(Ending::Ended(
                "the connection was lost and is no longer needed".into(),
            ));
        }
        if state.peer != PeerSupport::Resumes {
            return None;
        }
        if self.connection > 1 && now >= state.heard_at + limits.restore_within {
            drop(state);
            return Some(Ending::Ended(
                self.restore_expired("the other side didn't come back"),
            ));
        }
        if self.pinned.is_some() && now >= state.heard_at.max(connection.opened_at) + limits.silence
        {
            return Some(Ending::Lost(format!(
                "no sign of life for {} seconds",
                limits.silence.as_secs_f64()
            )));
        }
        // Also on the first connection a greeting can get lost.
        if (!connection.open || self.pinned.is_none())
            && connection
                .last_hello
                .is_some_and(|at| now >= at + limits.greeting_repeat)
        {
            connection.hello_due = true;
        }
        let report = state.unreported_frames >= limits.confirm_frames
            || state.unreported_bytes >= limits.confirm_bytes
            || state
                .first_unreported
                .is_some_and(|since| now >= since + limits.confirm_after);
        if self.pinned.is_some()
            && (report || now >= connection.last_position + limits.sign_of_life)
        {
            connection.position_due = true;
        }
        if connection.open
            && self.attempts > 0
            && now >= connection.opened_at + limits.confirm_after * 10
        {
            self.attempts = 0;
        }
        None
    }

    fn next_wake(&self, connection: &Connection) -> Instant {
        let limits = &self.shared.limits;
        let state = self.shared.state();
        let mut wake = Instant::now() + limits.sign_of_life;
        let mut by = |at: Instant| wake = wake.min(at);
        if let Some(since) = state.closing {
            by(since + limits.close_within);
        }
        if state.peer == PeerSupport::Resumes {
            by(connection.last_position + limits.sign_of_life);
            if self.connection > 1 {
                by(state.heard_at + limits.restore_within);
            }
            if self.pinned.is_some() {
                by(state.heard_at.max(connection.opened_at) + limits.silence);
                if let Some(since) = state.first_unreported {
                    by(since + limits.confirm_after);
                }
            }
            if !connection.open || self.pinned.is_none() {
                if let Some(at) = connection.last_hello {
                    by(at + limits.greeting_repeat);
                }
            }
        }
        // A limit that has passed but isn't due yet must not spin.
        wake.max(Instant::now() + Duration::from_millis(10))
    }
}

impl State {
    /// The other side has taken over every frame below `next`.
    fn confirm(&mut self, next: u64) {
        while self.confirmed < next {
            let Some(frame) = self.queued.pop_front() else {
                break;
            };
            self.buffered_bytes -= frame.payload.len();
            self.confirmed += 1;
        }
        self.next_to_write = self.next_to_write.max(self.confirmed);
    }
}
