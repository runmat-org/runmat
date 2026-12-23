use super::*;

#[test]
fn abandoned_default_handshake_releases_locked_document_without_stage() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    let store = NativeStore::new(path.clone()).unwrap();
    let write = store.try_begin_write().unwrap().unwrap();
    let (needed_tx, needed_rx) = oneshot::channel();
    let (mutation_tx, mutation_rx) = mpsc::channel();
    let (prepared_tx, _prepared_rx) = oneshot::channel();
    let (_authorized_tx, authorized_rx) = mpsc::channel();
    let (finished_tx, _finished_rx) = oneshot::channel();
    let worker = std::thread::spawn(move || {
        SelectionWork {
            write,
            group: "app".into(),
            names: vec!["first".into()],
            needed_tx,
            mutation_rx,
            prepared_tx,
            authorized_rx,
            finished_tx,
        }
        .run();
    });
    assert_eq!(futures::executor::block_on(needed_rx).unwrap(), vec![0]);
    drop(mutation_tx); // Abandoned caller never sends a prepared mutation.
    worker.join().unwrap();
    assert!(!path.exists(), "no application document was published");
    assert!(store.try_begin_write().unwrap().is_some(), "lock released");
}
