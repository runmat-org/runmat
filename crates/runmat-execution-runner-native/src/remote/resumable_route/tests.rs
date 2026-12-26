use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use runmat_execution_artifact::encryption::RunKeyMaterial;
use runmat_execution_transport_native::frame::{EncryptedFrameSession, FrameLimits};
use tokio::sync::{mpsc, Mutex as AsyncMutex};

use super::position::{PositionKind, PositionMessage};
use super::*;
use crate::remote::route::{seal_and_send, SealedSendError};

const DRIVER: usize = 0;
const WORKER: usize = 1;
const RUN: &str = "resumable-route";
const SESSION: [u8; 16] = [41; 16];

type Inbound = Result<WireFrame, String>;
/// The connection that holds a place, and where its frames go.
type Place = Option<(u64, mpsc::UnboundedSender<Inbound>)>;
type Filter = Box<dyn FnMut(usize, &WireFrame) -> usize + Send>;

/// A relay with one place per side. Frames for an absent side are lost.
#[derive(Default)]
struct Net {
    places: Mutex<[Place; 2]>,
    ids: AtomicU64,
    refusals: Mutex<[VecDeque<ConnectFailure>; 2]>,
    refuse_all: Mutex<[Option<ConnectFailure>; 2]>,
    connections: Mutex<[Vec<u64>; 2]>,
    written: Mutex<Vec<(usize, WireFrame)>>,
    /// How many copies of a frame arrive.
    filter: Mutex<Option<Filter>>,
}

struct NetLink {
    net: Arc<Net>,
    side: usize,
    id: u64,
    inbound: AsyncMutex<mpsc::UnboundedReceiver<Inbound>>,
}

struct NetConnector {
    net: Arc<Net>,
    side: usize,
}

impl Net {
    fn link(self: &Arc<Self>, side: usize) -> Arc<NetLink> {
        let id = self.ids.fetch_add(1, Ordering::SeqCst);
        let (sender, inbound) = mpsc::unbounded_channel();
        self.places.lock().unwrap()[side] = Some((id, sender));
        Arc::new(NetLink {
            net: Arc::clone(self),
            side,
            id,
            inbound: AsyncMutex::new(inbound),
        })
    }

    fn cut(&self, side: usize) {
        if let Some((_, sender)) = self.places.lock().unwrap()[side].take() {
            let _ = sender.send(Err("cut".into()));
        }
    }

    fn deliver(&self, to: usize, frame: WireFrame) {
        if let Some((_, sender)) = &self.places.lock().unwrap()[to] {
            let _ = sender.send(Ok(frame));
        }
    }

    fn data_written(&self, side: usize, sequence: u64) -> usize {
        self.written
            .lock()
            .unwrap()
            .iter()
            .filter(|(from, frame)| *from == side && is_data(frame) && frame.sequence == sequence)
            .count()
    }

    fn positions(&self, side: usize) -> Vec<WireFrame> {
        self.written
            .lock()
            .unwrap()
            .iter()
            .filter(|(from, frame)| *from == side && !is_data(frame))
            .map(|(_, frame)| frame.clone())
            .collect()
    }

    fn connections(&self, side: usize) -> usize {
        self.connections.lock().unwrap()[side].len()
    }
}

#[async_trait]
impl FrameLink for NetLink {
    async fn send(&self, frame: Arc<WireFrame>) -> Result<(), String> {
        tokio::task::yield_now().await;
        let present = self.net.places.lock().unwrap()[self.side]
            .as_ref()
            .is_some_and(|(id, _)| *id == self.id);
        if !present {
            return Err("cut".into());
        }
        let frame = WireFrame::clone(&frame);
        let copies = match &mut *self.net.filter.lock().unwrap() {
            Some(filter) => filter(self.side, &frame),
            None => 1,
        };
        self.net
            .written
            .lock()
            .unwrap()
            .push((self.side, frame.clone()));
        for _ in 0..copies {
            self.net.deliver(1 - self.side, frame.clone());
        }
        Ok(())
    }

    async fn receive(&self) -> Result<WireFrame, String> {
        self.inbound
            .lock()
            .await
            .recv()
            .await
            .unwrap_or_else(|| Err("cut".into()))
    }

    fn abort(&self) {
        let mut places = self.net.places.lock().unwrap();
        if places[self.side]
            .as_ref()
            .is_some_and(|(id, _)| *id == self.id)
        {
            places[self.side] = None;
        }
    }

    async fn finish(&self) {
        self.abort();
    }
}

#[async_trait]
impl RouteConnector for NetConnector {
    async fn connect(&self, connection: u64) -> Result<Arc<dyn FrameLink>, ConnectFailure> {
        self.net.connections.lock().unwrap()[self.side].push(connection);
        if let Some(refusal) = self.net.refuse_all.lock().unwrap()[self.side].clone() {
            return Err(refusal);
        }
        if let Some(refusal) = self.net.refusals.lock().unwrap()[self.side].pop_front() {
            return Err(refusal);
        }
        if self.net.places.lock().unwrap()[self.side].is_some() {
            return Err(ConnectFailure::Retry("occupied".into()));
        }
        Ok(self.net.link(self.side))
    }
}

fn key() -> RunKeyMaterial {
    RunKeyMaterial::from_entropy([43; 32]).unwrap()
}

fn side_of(side: usize) -> RouteSide {
    if side == DRIVER {
        RouteSide::Driver
    } else {
        RouteSide::Worker
    }
}

fn positions_of(side: usize) -> PositionSession {
    PositionSession::new(side_of(side), RUN, SESSION, &key(), FrameLimits::default()).unwrap()
}

fn data_session(from: usize) -> EncryptedFrameSession {
    let direction = ["driver-to-worker", "worker-to-driver"][from];
    EncryptedFrameSession::new(RUN, SESSION, direction, 1, key()).unwrap()
}

/// One side of the protocol above a route.
struct End {
    route: Arc<ResumableRoute>,
    sender: AsyncMutex<EncryptedFrameSession>,
    receiver: AsyncMutex<EncryptedFrameSession>,
}

impl End {
    fn new(net: &Arc<Net>, side: usize, limits: RouteLimits) -> Arc<Self> {
        Self::with_connector(
            net,
            side,
            limits,
            Some(Box::new(NetConnector {
                net: Arc::clone(net),
                side,
            })),
        )
    }

    fn with_connector(
        net: &Arc<Net>,
        side: usize,
        limits: RouteLimits,
        connector: Option<Box<dyn RouteConnector>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            route: Arc::new(ResumableRoute::start(
                net.link(side),
                connector,
                positions_of(side),
                limits,
            )),
            sender: AsyncMutex::new(data_session(side)),
            receiver: AsyncMutex::new(data_session(1 - side)),
        })
    }

    async fn send(&self, bytes: &[u8]) -> Result<(), String> {
        seal_and_send(
            self.route.as_ref(),
            &self.sender,
            FrameLimits::default(),
            FrameKind::Control,
            bytes,
        )
        .await
        .map_err(|error| NativeExecutionError::from(error).to_string())
    }

    /// Receives, authenticates and takes over one frame.
    async fn next(&self) -> Result<Vec<u8>, String> {
        let frame = self
            .route
            .receive()
            .await
            .map_err(|error| error.to_string())?;
        let plaintext = self
            .receiver
            .lock()
            .await
            .open(&frame, FrameLimits::default())
            .map_err(|error| error.to_string())?;
        self.route.taken(frame.sequence);
        Ok(plaintext)
    }
}

/// Two sides after the announcement and the first exchange of positions.
async fn pair(limits: RouteLimits) -> (Arc<Net>, Arc<End>, Arc<End>) {
    let net = Arc::new(Net::default());
    let driver = End::new(&net, DRIVER, limits.clone());
    let worker = End::new(&net, WORKER, limits);
    worker.send(b"announcement").await.unwrap();
    assert_eq!(driver.next().await.unwrap(), b"announcement");
    driver.route.peer_can_resume();
    settle(&driver).await;
    settle(&worker).await;
    (net, driver, worker)
}

fn report(end: &End) -> String {
    let state = end.route.shared.state();
    format!(
        "{:?} written {} of {}, confirmed {}, delivered {}, taken {}, waiting for the reader {}, ended {:?}",
        end.route.shared.health.borrow(),
        state.next_to_write,
        state.next_sequence,
        state.confirmed,
        state.next_delivery,
        state.taken,
        state.delivered.len(),
        state.ended.is_some(),
    )
}

async fn settle(end: &End) {
    let mut health = end.route.health().unwrap();
    health
        .wait_for(|health| health.open && health.proves_life)
        .await
        .unwrap();
}

fn salt(frame: &WireFrame) -> [u8; 32] {
    // A payload starts: array of 6, version 1, key epoch 1, 32 bytes of salt.
    assert_eq!(&frame.payload[..5], &[0x86, 1, 1, 0x58, 0x20]);
    frame.payload[5..37].try_into().unwrap()
}

/// A repetition is the same frame, and nothing else shares its number or salt.
fn assert_no_counter_is_used_twice(net: &Net) {
    let mut frames = HashMap::<(usize, bool, u64), WireFrame>::new();
    let mut salts = HashSet::new();
    for (side, frame) in net.written.lock().unwrap().iter() {
        match frames.entry((*side, is_data(frame), frame.sequence)) {
            std::collections::hash_map::Entry::Occupied(known) => {
                assert!(is_data(frame), "a position message was written twice");
                assert_eq!(known.get(), frame, "a repeated frame differs");
            }
            std::collections::hash_map::Entry::Vacant(new) => {
                assert!(salts.insert(salt(frame)), "a salt was used twice");
                new.insert(frame.clone());
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_thousand_frames_survive_fifty_reconnects_once_and_in_order() {
    let (net, driver, worker) = pair(RouteLimits::default()).await;
    let send = |end: Arc<End>| {
        tokio::spawn(async move {
            for index in 0..1000_u32 {
                end.send(&index.to_le_bytes()).await.unwrap();
                tokio::time::sleep(Duration::from_millis(700)).await;
            }
        })
    };
    let read = |end: Arc<End>| {
        tokio::spawn(async move {
            for index in 0..1000_u32 {
                assert_eq!(end.next().await.unwrap(), index.to_le_bytes());
            }
        })
    };
    let tasks = [
        send(Arc::clone(&driver)),
        send(Arc::clone(&worker)),
        read(Arc::clone(&driver)),
        read(Arc::clone(&worker)),
    ];
    for round in 0..50 {
        tokio::time::sleep(Duration::from_secs(12)).await;
        match round % 3 {
            0 => net.cut(DRIVER),
            1 => net.cut(WORKER),
            _ => {
                net.cut(DRIVER);
                net.cut(WORKER);
            }
        }
    }
    for task in tasks {
        let done = tokio::time::timeout(Duration::from_secs(3600), task).await;
        assert!(
            done.is_ok(),
            "stalled:\n{}\n{}",
            report(&driver),
            report(&worker)
        );
        done.unwrap().unwrap();
    }
    assert!(net.connections(DRIVER) >= 30 && net.connections(WORKER) >= 30);
    for side in [DRIVER, WORKER] {
        let connections = net.connections.lock().unwrap()[side].clone();
        assert!(connections.windows(2).all(|pair| pair[0] < pair[1]));
    }
    assert_no_counter_is_used_twice(&net);
    let written = net.written.lock().unwrap();
    let different = written
        .iter()
        .map(|(side, frame)| (*side, is_data(frame), frame.sequence))
        .collect::<HashSet<_>>();
    let repeated = written.len() - different.len();
    assert!(repeated > 0, "the test must repeat frames");
}

#[tokio::test(start_paused = true)]
async fn a_frame_is_confirmed_only_when_the_reader_has_taken_it() {
    let (net, driver, worker) = pair(RouteLimits::default()).await;
    driver.send(b"taken").await.unwrap();
    driver.send(b"arrived").await.unwrap();
    assert_eq!(worker.next().await.unwrap(), b"taken");
    // The second frame has reached the worker's route, but not its reader.
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(driver.route.shared.state().confirmed, 1);
    net.cut(DRIVER);
    net.cut(WORKER);
    tokio::time::sleep(Duration::from_secs(15)).await;
    assert_eq!(net.data_written(DRIVER, 0), 1);
    assert_eq!(net.data_written(DRIVER, 1), 2);
    assert_eq!(worker.next().await.unwrap(), b"arrived");
    driver.send(b"next").await.unwrap();
    assert_eq!(worker.next().await.unwrap(), b"next");
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(driver.route.shared.state().confirmed, 3);
    assert_eq!(driver.route.shared.state().buffered_bytes, 0);
}

#[tokio::test(start_paused = true)]
async fn recorded_position_messages_change_nothing() {
    let (net, driver, worker) = pair(RouteLimits::default()).await;
    for text in [b"one", b"two"] {
        worker.send(text).await.unwrap();
        driver.next().await.unwrap();
        tokio::time::sleep(Duration::from_secs(25)).await;
    }
    let recorded = net.positions(WORKER);
    assert!(recorded.len() >= 3);
    let snapshot = |end: &End| {
        let state = end.route.shared.state();
        (state.confirmed, state.next_to_write, state.next_sequence)
    };
    // In the same connection.
    driver.send(b"three").await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let before = snapshot(&driver);
    for frame in &recorded {
        net.deliver(DRIVER, frame.clone());
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(snapshot(&driver), before);
    assert_eq!(net.data_written(DRIVER, 0), 1);
    // In a later connection.
    net.cut(DRIVER);
    tokio::time::sleep(Duration::from_secs(5)).await;
    let before = snapshot(&driver);
    for frame in &recorded {
        net.deliver(DRIVER, frame.clone());
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(snapshot(&driver), before);
    assert_eq!(worker.next().await.unwrap(), b"three");
    // In a new process with the same run and allocation, before and after its
    // first real exchange.
    let recorded = net.positions(WORKER);
    let net = Arc::new(Net::default());
    let driver = End::new(&net, DRIVER, RouteLimits::default());
    let worker = End::new(&net, WORKER, RouteLimits::default());
    driver.send(b"first").await.unwrap();
    driver.send(b"second").await.unwrap();
    driver.route.peer_can_resume();
    for frame in &recorded {
        net.deliver(DRIVER, frame.clone());
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(driver.route.shared.state().confirmed, 0);
    settle(&driver).await;
    for frame in &recorded {
        net.deliver(DRIVER, frame.clone());
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(driver.route.shared.state().confirmed, 0);
    net.cut(DRIVER);
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(worker.next().await.unwrap(), b"first");
    assert_eq!(worker.next().await.unwrap(), b"second");
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(driver.route.shared.state().confirmed, 2);
}

#[tokio::test(start_paused = true)]
async fn a_dropped_send_leaves_no_gap() {
    let limits = RouteLimits {
        buffer_bytes: 200 * 1024,
        small_frame_reserve_bytes: 64 * 1024,
        small_frame_bytes: 16 * 1024,
        ..RouteLimits::default()
    };
    let (_net, driver, worker) = pair(limits).await;
    let large = vec![7; 60 * 1024];
    driver.send(&large).await.unwrap();
    driver.send(&large).await.unwrap();
    // No room for a third large frame: the caller gives up while it waits.
    assert!(
        tokio::time::timeout(Duration::from_secs(30), driver.send(&large))
            .await
            .is_err()
    );
    // A plaintext that can't become a frame leaves no gap either.
    let refused = seal_and_send(
        worker.route.as_ref(),
        &worker.sender,
        FrameLimits {
            maximum_payload_bytes: 10,
            ..FrameLimits::default()
        },
        FrameKind::Control,
        b"too large for this bound",
    )
    .await;
    assert!(matches!(refused, Err(SealedSendError::Seal(_))));
    worker.send(b"after").await.unwrap();
    assert_eq!(driver.next().await.unwrap(), b"after");
    // Small frames still pass, because the reserve is theirs.
    driver.send(b"cancel").await.unwrap();
    assert_eq!(worker.next().await.unwrap(), large);
    assert_eq!(worker.next().await.unwrap(), large);
    assert_eq!(worker.next().await.unwrap(), b"cancel");
    driver.send(&large).await.unwrap();
    assert_eq!(worker.next().await.unwrap(), large);
}

/// A route whose other side is written by hand.
struct Forged {
    net: Arc<Net>,
    driver: Arc<End>,
    link: Arc<NetLink>,
    session: PositionSession,
}

impl Forged {
    async fn new() -> Self {
        let net = Arc::new(Net::default());
        let driver = End::new(&net, DRIVER, RouteLimits::default());
        let link = net.link(WORKER);
        driver.route.peer_can_resume();
        for text in [b"a", b"b", b"c"] {
            driver.send(text).await.unwrap();
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        Self {
            net,
            driver,
            link,
            session: positions_of(WORKER),
        }
    }

    async fn say(&mut self, instance: u8, next_expected: u64, echo: bool) {
        let hello = positions_of(WORKER)
            .open(self.net.positions(DRIVER).last().unwrap())
            .unwrap();
        let frame = self
            .session
            .seal(&PositionMessage {
                schema_version: PositionMessage::SCHEMA_VERSION,
                kind: PositionKind::Position,
                instance: [instance; 16],
                connection: 1,
                peer_instance: echo.then_some(hello.instance),
                peer_connection: echo.then_some(hello.connection),
                next_expected,
            })
            .unwrap();
        self.link.send(Arc::new(frame)).await.unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    fn ended(&self) -> Option<String> {
        self.driver.route.shared.state().ended.clone()
    }
}

#[tokio::test(start_paused = true)]
async fn an_impossible_position_ends_the_route() {
    let mut forged = Forged::new().await;
    forged.say(1, 4, true).await;
    assert!(forged.ended().unwrap().contains("expects frame 4"));

    let mut forged = Forged::new().await;
    forged.say(1, 2, true).await;
    assert_eq!(forged.ended(), None);
    assert_eq!(forged.driver.route.shared.state().confirmed, 2);
    forged.say(1, 1, true).await;
    assert!(forged.ended().unwrap().contains("expects frame 1"));
}

#[tokio::test(start_paused = true)]
async fn a_position_without_the_current_echo_is_not_used() {
    let mut forged = Forged::new().await;
    forged.say(1, 3, false).await;
    assert_eq!(forged.driver.route.shared.state().confirmed, 0);
    forged.say(1, 1, true).await;
    assert_eq!(forged.driver.route.shared.state().confirmed, 1);
    // Another process without the echo changes nothing; with it, it is live.
    forged.say(2, 3, false).await;
    assert_eq!(forged.ended(), None);
    assert_eq!(forged.driver.route.shared.state().confirmed, 1);
    forged.say(2, 3, true).await;
    assert!(forged.ended().unwrap().contains("another process"));
}

#[tokio::test(start_paused = true)]
async fn an_older_peer_behaves_as_before() {
    let net = Arc::new(Net::default());
    let driver = End::new(&net, DRIVER, RouteLimits::default());
    let worker = End::with_connector(&net, WORKER, RouteLimits::default(), None);
    // Far more than the buffer holds passes, because nobody will ask for it.
    let large = vec![5; 1024 * 1024];
    let reader = tokio::spawn({
        let worker = Arc::clone(&worker);
        async move {
            for _ in 0..80 {
                worker.next().await.unwrap();
            }
        }
    });
    for _ in 0..80 {
        driver.send(&large).await.unwrap();
    }
    reader.await.unwrap();
    assert_eq!(driver.route.shared.state().buffered_bytes, 0);
    // Older programs write frames out of order; the reader's window decides.
    let mut session = data_session(WORKER);
    let first = session
        .seal(FrameKind::Control, b"first", FrameLimits::default())
        .unwrap();
    let second = session
        .seal(FrameKind::Control, b"second", FrameLimits::default())
        .unwrap();
    net.deliver(DRIVER, second);
    net.deliver(DRIVER, first);
    assert_eq!(driver.next().await.unwrap(), b"second");
    assert_eq!(driver.next().await.unwrap(), b"first");
    // Silence means nothing, and no message of the new kind is written.
    tokio::time::sleep(Duration::from_secs(3600)).await;
    assert!(net.positions(DRIVER).is_empty() && net.positions(WORKER).is_empty());
    assert!(driver.route.shared.state().ended.is_none());
    net.cut(DRIVER);
    let error = driver.next().await.unwrap_err();
    assert!(error.contains("can't restore it"), "{error}");
    assert_eq!(net.connections(DRIVER), 0);
}

#[tokio::test(start_paused = true)]
async fn a_peer_that_never_returns_ends_the_route_after_five_minutes() {
    // The relay lets this side in every time, or refuses it every time.
    for refused in [false, true] {
        let (net, driver, worker) = pair(RouteLimits::default()).await;
        driver.send(b"unread").await.unwrap();
        tokio::time::sleep(Duration::from_secs(1)).await;
        if refused {
            net.refuse_all.lock().unwrap()[DRIVER] = Some(ConnectFailure::Retry("occupied".into()));
        }
        // The other process is gone without a word.
        net.refuse_all.lock().unwrap()[WORKER] = Some(ConnectFailure::Final("gone".into()));
        net.cut(WORKER);
        net.cut(DRIVER);
        let started = Instant::now();
        let error = driver.next().await.unwrap_err();
        assert!(error.contains("within 5 minutes"), "{error}");
        let waited = started.elapsed();
        assert!(
            waited > Duration::from_secs(270) && waited <= Duration::from_secs(301),
            "{waited:?}"
        );
        assert!(driver.send(b"later").await.is_err());
        assert!(driver.route.task.is_finished());
        assert!(worker
            .next()
            .await
            .and(worker.next().await)
            .unwrap_err()
            .contains("gone"));
    }
}

#[tokio::test(start_paused = true)]
async fn an_occupied_place_is_retried_and_a_refusal_is_final() {
    let (net, driver, worker) = pair(RouteLimits::default()).await;
    // About 90 seconds of refusals.
    net.refusals.lock().unwrap()[WORKER] =
        vec![ConnectFailure::Retry("occupied".into()); 11].into();
    net.cut(WORKER);
    driver.send(b"while away").await.unwrap();
    assert_eq!(worker.next().await.unwrap(), b"while away");
    assert!(net.connections(WORKER) >= 12);

    net.refusals.lock().unwrap()[WORKER] = vec![ConnectFailure::Final("no".into())].into();
    net.cut(WORKER);
    let error = worker.next().await.unwrap_err();
    assert!(error.contains("can't be restored: no"), "{error}");
}

#[tokio::test(start_paused = true)]
async fn a_dead_connection_without_an_error_is_replaced() {
    let (net, driver, worker) = pair(RouteLimits::default()).await;
    *net.filter.lock().unwrap() = Some(Box::new(|_, _| 0));
    driver.send(b"into the void").await.unwrap();
    tokio::time::sleep(Duration::from_secs(50)).await;
    assert_eq!(net.connections(DRIVER) + net.connections(WORKER), 0);
    tokio::time::sleep(Duration::from_secs(20)).await;
    assert!(net.connections(DRIVER) > 0);
    *net.filter.lock().unwrap() = None;
    assert_eq!(worker.next().await.unwrap(), b"into the void");
}

#[tokio::test(start_paused = true)]
async fn a_relay_that_drops_and_repeats_frames_changes_nothing() {
    let (net, driver, worker) = pair(RouteLimits::default()).await;
    let mut count = 0_u64;
    *net.filter.lock().unwrap() = Some(Box::new(move |_, _| {
        count += 1;
        match count % 7 {
            3 => 0,
            5 => 2,
            _ => 1,
        }
    }));
    for index in 0..200_u32 {
        driver.send(&index.to_le_bytes()).await.unwrap();
    }
    for index in 0..200_u32 {
        assert_eq!(worker.next().await.unwrap(), index.to_le_bytes());
    }
    assert_no_counter_is_used_twice(&net);
}

#[tokio::test(start_paused = true)]
async fn closing_delivers_the_queue_and_ends_the_other_side_at_once() {
    let (_net, driver, worker) = pair(RouteLimits::default()).await;
    worker.send(b"last words").await.unwrap();
    worker.route.finish().await;
    assert!(worker.route.task.is_finished() || worker.route.shared.state().ended.is_some());
    assert_eq!(driver.next().await.unwrap(), b"last words");
    let started = Instant::now();
    assert!(driver.next().await.unwrap_err().contains("closed"));
    assert!(started.elapsed() < Duration::from_secs(1));
}

#[tokio::test(start_paused = true)]
async fn a_route_that_is_no_longer_needed_stops_restoring_at_once() {
    for drop_route in [false, true] {
        let (net, driver, _worker) = pair(RouteLimits::default()).await;
        net.refuse_all.lock().unwrap()[DRIVER] = Some(ConnectFailure::Retry("occupied".into()));
        net.cut(DRIVER);
        tokio::time::sleep(Duration::from_secs(20)).await;
        let shared = Arc::clone(&driver.route.shared);
        assert!(shared.state().ended.is_none());
        let task = driver.route.task.clone();
        if drop_route {
            drop(driver);
        } else {
            driver.route.stop_restoring();
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(shared.state().ended.is_some());
        assert!(task.is_finished());
    }
}

/// Both for new frames and for those that wait during an interruption.
#[tokio::test(start_paused = true)]
async fn frames_on_the_way_leave_room_in_the_relay() {
    for interrupted in [false, true] {
        let (net, driver, worker) = pair(RouteLimits::default()).await;
        if interrupted {
            net.refuse_all.lock().unwrap()[WORKER] = Some(ConnectFailure::Retry("occupied".into()));
            net.cut(WORKER);
            net.cut(DRIVER);
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        for index in 0..300_u32 {
            driver.send(&index.to_le_bytes()).await.unwrap();
        }
        net.refuse_all.lock().unwrap()[WORKER] = None;
        settle(&driver).await;
        // The worker's reader stands still, so nothing is confirmed.
        tokio::time::sleep(Duration::from_secs(10)).await;
        let limit = RouteLimits::default().window_frames;
        assert_eq!(driver.route.shared.state().next_to_write, limit);
        let started = Instant::now();
        for index in 0..300_u32 {
            assert_eq!(worker.next().await.unwrap(), index.to_le_bytes());
        }
        // Confirmations follow the reader, not the clock.
        assert!(started.elapsed() < Duration::from_secs(1));
    }
}

/// Messages recorded from an earlier process arrive before the real peer's.
#[tokio::test(start_paused = true)]
async fn an_earlier_process_is_never_taken_for_the_peer() {
    let (net, _driver, worker) = pair(RouteLimits::default()).await;
    for _ in 0..3 {
        net.cut(WORKER);
        tokio::time::sleep(Duration::from_secs(30)).await;
    }
    worker.route.finish().await;
    let recorded = net.positions(WORKER);
    let kinds = recorded
        .iter()
        .map(|frame| positions_of(DRIVER).open(frame).unwrap().kind)
        .collect::<Vec<_>>();
    assert!(kinds.contains(&PositionKind::Hello) && kinds.contains(&PositionKind::End));

    let net = Arc::new(Net::default());
    let driver = End::new(&net, DRIVER, RouteLimits::default());
    driver.route.peer_can_resume();
    driver.send(b"first").await.unwrap();
    for frame in &recorded {
        net.deliver(DRIVER, frame.clone());
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(driver.route.shared.state().ended.is_none());
    assert!(!driver.route.shared.health.borrow().proves_life);
    // The real peer comes, is known, and stays so.
    let worker = End::new(&net, WORKER, RouteLimits::default());
    settle(&driver).await;
    for frame in &recorded {
        net.deliver(DRIVER, frame.clone());
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(driver.route.shared.state().ended.is_none());
    net.cut(DRIVER);
    assert_eq!(worker.next().await.unwrap(), b"first");
    worker.send(b"answer").await.unwrap();
    assert_eq!(driver.next().await.unwrap(), b"answer");
}
