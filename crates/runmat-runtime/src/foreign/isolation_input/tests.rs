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

/// The host half of `work_that_ends_as_the_channel_closes_keeps_its_result_and_exit_code`: it
/// reports its work, then needs longer than the grace to put its things away.
#[test]
fn host_that_reports_and_tidies_up() {
    let Some(result) = std::env::var_os("RUNMAT_TEST_HOST_RESULT") else {
        return;
    };
    let mut channel = EndsWithChannel(std::io::stdin());
    std::thread::spawn(move || while channel.read(&mut [0u8; 8]).is_ok_and(|count| count > 0) {});
    use std::io::Write as _;
    let mut result = std::fs::File::create(result).unwrap();
    for _ in 0..64 {
        result.write_all(&[7u8; 64 * 1024]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    if std::env::var_os("RUNMAT_TEST_HOST_REPORTS").is_some() {
        work_reported();
    }
    println!("reported");
    std::thread::sleep(HOST_END_GRACE * 20);
}

#[test]
fn work_that_ends_as_the_channel_closes_keeps_its_result_and_exit_code() {
    use std::io::BufRead as _;
    use std::process::{Command, Stdio};
    // The same host without a report is what a program that goes away in the middle leaves.
    for (reports, code) in [(true, 0), (false, 2)] {
        let folder = tempfile::tempdir().unwrap();
        let result = folder.path().join("result");
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", "--nocapture"])
            .arg("foreign::isolation_input::tests::host_that_reports_and_tidies_up")
            .env("RUNMAT_TEST_HOST_RESULT", &result)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        if reports {
            command.env("RUNMAT_TEST_HOST_REPORTS", "1");
        }
        let mut host = command.spawn().unwrap();
        let mut lines = std::io::BufReader::new(host.stdout.take().unwrap()).lines();
        assert!(lines.any(|line| line.unwrap().contains("reported")));
        drop(host.stdin.take());
        let started = std::time::Instant::now();
        assert_eq!(
            host.wait().unwrap().code(),
            Some(code),
            "reports: {reports}"
        );
        assert!(started.elapsed() < HOST_END_GRACE * 10);
        assert_eq!(std::fs::read(&result).unwrap(), vec![7u8; 64 * 64 * 1024]);
    }
}

#[cfg(unix)]
#[test]
fn a_message_that_can_not_be_read_does_not_end_the_host() {
    // It would end this test's process.
    let (channel, mut program) = std::os::unix::net::UnixStream::pair().unwrap();
    std::io::Write::write_all(&mut program, b"x").unwrap();
    let mailbox = spawn_input_reader(EndsWithChannel(channel), "runmat-bad-message", |reader| {
        reader.read_exact(&mut [0u8; 1]).unwrap();
        Err::<u8, _>("a message that can't be read".to_owned())
    })
    .unwrap();
    let error = mailbox.read_blocking().unwrap_err();
    assert_eq!(error, "a message that can't be read");
    std::thread::sleep(HOST_END_GRACE * 3);
    drop(program);
}
