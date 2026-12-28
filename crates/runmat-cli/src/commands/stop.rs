//! Ctrl-C while a command computes.
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

/// How long stopped work may take to end by itself: a worker that does not answer gets 2 s before
/// it is killed.
pub(crate) const STOP_GRACE: Duration = Duration::from_secs(5);

/// The next Ctrl-C.
pub(crate) type Press = Pin<Box<dyn Future<Output = std::io::Result<()>> + Send>>;

/// Listens for Ctrl-C from the moment this returns. `ctrl_c` itself only listens once it is polled;
/// until then a press ends this process without a word and leaves its workers to find out.
pub(crate) async fn next_press() -> Press {
    let mut press: Press = Box::pin(tokio::signal::ctrl_c());
    match futures::poll!(press.as_mut()) {
        std::task::Poll::Pending => press,
        std::task::Poll::Ready(pressed) => Box::pin(std::future::ready(pressed)),
    }
}

/// Watches for Ctrl-C until it is dropped.
///
/// It has a thread of its own: with a screen, a session computes and asks its questions on the one
/// thread that its tasks share, so a task there would not run before the work pauses.
pub(crate) struct Watch {
    /// Dropping it ends the thread.
    running: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Watch {
    /// Runs `watch` with the next press. Ctrl-C counts from the moment this returns.
    pub(crate) fn start<F>(watch: impl FnOnce(Press) -> F + Send + 'static) -> std::io::Result<Self>
    where
        F: Future<Output = ()>,
    {
        let (running, ended) = tokio::sync::oneshot::channel();
        let (ready, listening) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("runmat-stop".into())
            .spawn(move || {
                let reactor = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build();
                let reactor = match reactor {
                    Ok(reactor) => reactor,
                    Err(error) => return drop(ready.send(Err(error))),
                };
                reactor.block_on(async {
                    let press = next_press().await;
                    let _ = ready.send(Ok(()));
                    tokio::select! {
                        () = watch(press) => {}
                        _ = ended => {}
                    }
                });
            })?;
        listening.recv().map_err(std::io::Error::other)??;
        Ok(Self {
            running: Some(running),
            thread: Some(thread),
        })
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.running.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Instant;

    /// Without a listener the signal would end this test program.
    fn press_ctrl_c() {
        // SAFETY: raising a signal has no preconditions.
        assert_eq!(unsafe { libc::raise(libc::SIGINT) }, 0);
    }

    #[tokio::test]
    async fn a_press_counts_before_anything_waits_for_it() {
        for _ in 0..2 {
            let press = next_press().await;
            press_ctrl_c();
            tokio::time::timeout(Duration::from_secs(10), press)
                .await
                .expect("the press was lost")
                .unwrap();
        }
    }

    /// With a screen, a session computes on the thread that also runs its tasks.
    #[tokio::test]
    async fn a_press_is_noticed_while_the_session_never_pauses() {
        let pressed = Arc::new(AtomicBool::new(false));
        let noticed = Arc::clone(&pressed);
        let _watch = Watch::start(|press| async move {
            press.await.unwrap();
            noticed.store(true, Ordering::Relaxed);
        })
        .unwrap();
        press_ctrl_c();
        let started = Instant::now();
        while !pressed.load(Ordering::Relaxed) {
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "the press was not noticed"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}
