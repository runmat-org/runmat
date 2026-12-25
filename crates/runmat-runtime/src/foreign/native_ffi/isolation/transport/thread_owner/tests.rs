use super::*;
use std::{cell::RefCell, sync::mpsc};

struct NativeThreadDestructor {
    entered: mpsc::Sender<()>,
    release: mpsc::Receiver<()>,
}
impl Drop for NativeThreadDestructor {
    fn drop(&mut self) {
        let _ = self.entered.send(());
        let _ = self.release.recv();
    }
}

thread_local! {
    static NATIVE_DESTRUCTOR: RefCell<Option<NativeThreadDestructor>> = const { RefCell::new(None) };
}

#[test]
fn abandoned_owner_keeps_bytes_until_actual_native_thread_exit() {
    let snapshots = runmat_process_host::shared_memory::SharedSnapshotStore::create().unwrap();
    let root = snapshots.root_path().to_path_buf();
    let resources = Arc::new(NativeChildResources {
        snapshots,
        project_bytes: None,
    });
    let (release, blocked) = mpsc::channel();
    let (entered, destructing) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        NATIVE_DESTRUCTOR.with(|slot| {
            *slot.borrow_mut() = Some(NativeThreadDestructor {
                entered,
                release: blocked,
            });
        });
        Ok(())
    });
    let mut owner = ThreadOwner::new(thread, resources).unwrap();
    destructing.recv().unwrap();
    assert!(owner.try_wait().unwrap().is_none());
    let (_unused, replacement) = oneshot::channel();
    let completion = std::mem::replace(&mut owner.completion, replacement);
    drop(owner);
    assert!(
        root.is_dir(),
        "private bytes must outlive native TLS destruction"
    );
    release.send(()).unwrap();
    futures::executor::block_on(completion).unwrap().unwrap();
    assert!(
        !root.exists(),
        "joined abandoned native owner releases its bytes"
    );
}
