use super::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[test]
fn idle_async_and_callback_blocking_reads_share_one_ordered_mailbox() {
    let input = std::io::Cursor::new(b"ab".to_vec());
    let mailbox = spawn_input_reader(input, "runmat-isolation-input-test", |reader| {
        let mut byte = [0u8; 1];
        reader
            .read_exact(&mut byte)
            .map_err(|error| error.to_string())?;
        Ok(byte[0])
    })
    .expect("reader thread");
    assert_eq!(futures::executor::block_on(mailbox.next()), Ok(b'a'));
    assert_eq!(mailbox.read_blocking(), Ok(b'b'));
    assert!(futures::executor::block_on(mailbox.next()).is_err());
}

#[test]
fn stalled_consumer_backpressures_reader_and_close_retires_it() {
    struct ExitFlag(Arc<AtomicBool>);
    impl Drop for ExitFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let decoded = Arc::new(AtomicUsize::new(0));
    let finished = Arc::new(AtomicBool::new(false));
    let decoded_in_reader = Arc::clone(&decoded);
    let exit = ExitFlag(Arc::clone(&finished));
    let mailbox = spawn_input_reader(
        std::io::Cursor::new(vec![b'x'; 128]),
        "runmat-isolation-backpressure-test",
        move |reader| {
            let _keep_exit_flag = &exit;
            let mut byte = [0u8; 1];
            reader
                .read_exact(&mut byte)
                .map_err(|error| error.to_string())?;
            decoded_in_reader.fetch_add(1, Ordering::Relaxed);
            Ok(byte[0])
        },
    )
    .expect("reader thread");
    std::thread::sleep(std::time::Duration::from_millis(10));
    assert!(
        decoded.load(Ordering::Relaxed) <= INPUT_MAILBOX_CAPACITY + 1,
        "reader decoded beyond one queued and one pending frame"
    );
    mailbox.close();
    for _ in 0..100 {
        if finished.load(Ordering::Acquire) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(finished.load(Ordering::Acquire), "reader did not retire");
}

#[test]
fn close_unblocks_callback_waiting_for_next_frame() {
    let mailbox = Arc::new(InputMailbox::<u8> {
        state: Mutex::new(InputState {
            queued: None,
            closed: false,
            reader_done: false,
        }),
        changed: Condvar::new(),
        wake: AtomicWaker::new(),
    });
    let (ready, started) = std::sync::mpsc::sync_channel(1);
    let (finished, result) = std::sync::mpsc::sync_channel(1);
    let reader = Arc::clone(&mailbox);
    let thread = std::thread::spawn(move || {
        ready.send(()).expect("reader started");
        finished
            .send(reader.read_blocking())
            .expect("reader outcome");
    });
    started.recv().expect("reader ready");
    mailbox.close();
    assert!(result
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("close woke callback")
        .is_err());
    thread.join().expect("reader joined");
}
