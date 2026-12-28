//! Concurrent mutator tests for the safepoint protocol.

use crate::roots::GlobalRoot;
use crate::{
    gc_allocate, gc_clone_value, gc_is_reachable_excluding, gc_register_root, gc_safe_region,
    gc_test_context, gc_unregister_root, GcHandle, GC,
};
use runmat_value::{HandleRef, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Barrier};
use std::thread;

fn handle_root(handle: GcHandle, name: &str) -> Box<GlobalRoot> {
    Box::new(GlobalRoot::new(
        vec![Value::HandleObject(HandleRef {
            class_name: "SafepointRoot".into(),
            target: handle,
            valid: true,
        })],
        name.into(),
    ))
}

#[test]
fn collection_sees_roots_of_a_thread_in_a_safe_region() {
    gc_test_context(|| {
        let (ready_tx, ready_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let worker = thread::spawn(move || {
            let handle = gc_allocate(Value::String("worker-root".into())).unwrap();
            let root = gc_register_root(handle_root(handle, "worker")).unwrap();
            ready_tx.send(()).unwrap();
            gc_safe_region(|| done_rx.recv().unwrap());
            let live = gc_clone_value(&handle).is_ok();
            gc_unregister_root(root).unwrap();
            live
        });
        ready_rx.recv().unwrap();
        let garbage = gc_allocate(Value::String("main-garbage".into())).unwrap();
        assert_eq!(
            gc_is_reachable_excluding(garbage, &[]),
            Some(false),
            "reachability answers while another thread holds roots"
        );
        let collected = crate::gc_collect_major().unwrap();
        assert!(collected >= 1, "the collection ran instead of deferring");
        assert!(
            gc_clone_value(&garbage).is_err(),
            "unrooted garbage is freed"
        );
        done_tx.send(()).unwrap();
        assert!(worker.join().unwrap(), "the worker's rooted value survives");
    });
}

#[test]
fn collection_defers_while_a_thread_holds_an_unrooted_handle() {
    gc_test_context(|| {
        let (ready_tx, ready_rx) = mpsc::channel();
        let release = Arc::new(AtomicBool::new(false));
        let worker_release = Arc::clone(&release);
        let worker = thread::spawn(move || {
            let handle = gc_allocate(Value::String("unrooted".into())).unwrap();
            ready_tx.send(()).unwrap();
            // Running mutator code without a safepoint: the handle is valid
            // until this thread's own next safepoint.
            while !worker_release.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            gc_clone_value(&handle).is_ok()
        });
        ready_rx.recv().unwrap();
        // Bypass the test wait loop: one explicit attempt.
        assert_eq!(GC.collect_major().unwrap(), 0, "the collection defers");
        release.store(true, Ordering::Release);
        assert!(
            worker.join().unwrap(),
            "the running thread's handle stays valid"
        );
        // The worker exited and detached: nothing blocks the next collection.
        let garbage = gc_allocate(Value::Num(1.0)).unwrap();
        assert!(GC.collect_major().unwrap() >= 1);
        assert!(gc_clone_value(&garbage).is_err());
    });
}

#[test]
fn concurrent_mutators_keep_rooted_values_through_collections() {
    gc_test_context(|| {
        const THREADS: usize = 8;
        const ROUNDS: usize = 200;
        let start = Arc::new(Barrier::new(THREADS));
        let workers = (0..THREADS)
            .map(|thread_index| {
                let start = Arc::clone(&start);
                thread::spawn(move || {
                    start.wait();
                    for round in 0..ROUNDS {
                        let text = format!("t{thread_index}-r{round}");
                        let handle =
                            gc_allocate(Value::String(text.clone().into())).expect("allocation");
                        let root = gc_register_root(handle_root(handle, "mutator"))
                            .expect("register root");
                        // Garbage, then a collection attempt that parks or
                        // stops the other mutators.
                        for _ in 0..4 {
                            gc_allocate(Value::Num(round as f64)).expect("garbage");
                        }
                        if round % 10 == thread_index % 10 {
                            GC.collect_minor().expect("minor collection");
                        }
                        assert_eq!(
                            gc_clone_value(&handle).expect("rooted value survives"),
                            Value::String(text.into())
                        );
                        gc_unregister_root(root).expect("unregister root");
                    }
                })
            })
            .collect::<Vec<_>>();
        for worker in workers {
            worker.join().expect("mutator thread");
        }
    });
}

#[test]
fn a_parked_thread_publishes_the_value_it_is_allocating() {
    gc_test_context(|| {
        const ROUNDS: usize = 300;
        let stop = Arc::new(AtomicBool::new(false));
        let collector_stop = Arc::clone(&stop);
        let collector = thread::spawn(move || {
            while !collector_stop.load(Ordering::Acquire) {
                let _ = GC.collect_minor();
                thread::yield_now();
            }
        });
        for round in 0..ROUNDS {
            // `child` is unrooted but is inside the value being allocated, so
            // a stop at allocation entry must publish it.
            let child = gc_allocate(Value::Num(round as f64)).unwrap();
            let parent = gc_allocate(Value::HandleObject(HandleRef {
                class_name: "Parent".into(),
                target: child,
                valid: true,
            }))
            .unwrap();
            let root = gc_register_root(handle_root(parent, "parent")).unwrap();
            assert_eq!(gc_clone_value(&child).unwrap(), Value::Num(round as f64));
            gc_unregister_root(root).unwrap();
        }
        stop.store(true, Ordering::Release);
        collector.join().unwrap();
    });
}

#[test]
fn a_thread_blocked_in_a_safe_region_does_not_delay_a_collection() {
    gc_test_context(|| {
        let (ready_tx, ready_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let worker = thread::spawn(move || {
            crate::gc_attach_current_thread();
            gc_safe_region(|| {
                ready_tx.send(()).unwrap();
                done_rx.recv().unwrap();
            });
        });
        ready_rx.recv().unwrap();
        for round in 0..5 {
            let garbage = gc_allocate(Value::String(format!("garbage-{round}").into())).unwrap();
            let started = std::time::Instant::now();
            let collected = crate::gc_collect_major().unwrap();
            let elapsed = started.elapsed();
            assert!(collected >= 1, "round {round}: the collection ran");
            assert!(
                gc_clone_value(&garbage).is_err(),
                "round {round}: garbage is freed"
            );
            assert!(
                elapsed < super::EXPLICIT_STOP_WAIT,
                "round {round}: the collection took {elapsed:?}; it waited for the blocked thread"
            );
        }
        done_tx.send(()).unwrap();
        worker.join().unwrap();
    });
}

#[test]
fn a_thread_polling_without_allocating_stops_promptly() {
    gc_test_context(|| {
        let (ready_tx, ready_rx) = mpsc::channel();
        let release = Arc::new(AtomicBool::new(false));
        let worker_release = Arc::clone(&release);
        let worker = thread::spawn(move || {
            let handle = gc_allocate(Value::String("worker-root".into())).unwrap();
            let root = gc_register_root(handle_root(handle, "polling-worker")).unwrap();
            ready_tx.send(()).unwrap();
            // Long CPU work that allocates no GC values, as a compiler pass
            // does, polling through the dependency-free API.
            while !worker_release.load(Ordering::Acquire) {
                runmat_gc_api::safepoint_poll();
                std::hint::spin_loop();
            }
            let live = gc_clone_value(&handle).is_ok();
            gc_unregister_root(root).unwrap();
            live
        });
        ready_rx.recv().unwrap();
        for round in 0..5 {
            let garbage = gc_allocate(Value::String(format!("garbage-{round}").into())).unwrap();
            let started = std::time::Instant::now();
            let collected = GC.collect_major().unwrap();
            let elapsed = started.elapsed();
            assert!(collected >= 1, "round {round}: the collection ran");
            assert!(
                gc_clone_value(&garbage).is_err(),
                "round {round}: garbage is freed"
            );
            assert!(
                elapsed < super::EXPLICIT_STOP_WAIT / 5,
                "round {round}: the collection took {elapsed:?}; the polling thread did not stop"
            );
        }
        release.store(true, Ordering::Release);
        assert!(worker.join().unwrap(), "the worker's rooted value survives");
    });
}

#[test]
fn a_guarded_test_collection_stops_for_another_threads_stop() {
    gc_test_context(|| {
        // This thread holds the GC test lock, so its collections wait while
        // other threads would make them defer. A stop owned by another thread
        // is one of those, and that stop waits for this thread.
        let own = gc_allocate(Value::String("guarded-thread".into())).unwrap();
        let (requesting_tx, requesting_rx) = mpsc::channel();
        let requester = thread::spawn(move || {
            let target = gc_allocate(Value::String("requester-target".into())).unwrap();
            requesting_tx.send(()).unwrap();
            let started = std::time::Instant::now();
            let answer = gc_is_reachable_excluding(target, &[]);
            (answer, started.elapsed())
        });
        requesting_rx.recv().unwrap();
        // Let the requester's stop begin before this thread collects.
        thread::sleep(std::time::Duration::from_millis(20));
        crate::gc_collect_major().unwrap();
        let (answer, elapsed) = requester.join().unwrap();
        assert!(
            answer.is_some(),
            "the stop saw this thread's roots instead of timing out"
        );
        // A stop that the guarded collection ignored would wait out EXPLICIT_STOP_WAIT and time
        // out (no answer). The elapsed time includes the 20 ms head start and this thread's
        // whole major collection, which takes over 100 ms on the slower CI Macs.
        assert!(
            elapsed < super::EXPLICIT_STOP_WAIT,
            "the stop took {elapsed:?}; the guarded collection did not stop for it"
        );
        assert!(gc_clone_value(&own).is_err(), "unrooted garbage is freed");
    });
}

#[test]
fn local_reachability_is_known_while_another_thread_runs() {
    let (ready_tx, ready_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let worker = thread::spawn(move || {
        let explicit = crate::gc_allocate_rooted(Value::Num(1.0)).unwrap();
        let handle = gc_allocate(Value::String("worker-root".into())).unwrap();
        let root = gc_register_root(handle_root(handle, "running-worker")).unwrap();
        ready_tx.send(()).unwrap();
        // Not a safe region: to the others this thread is in a long calculation.
        done_rx.recv().unwrap();
        gc_unregister_root(root).unwrap();
        drop(explicit);
    });
    ready_rx.recv().unwrap();
    let held = crate::gc_allocate_rooted(Value::Num(2.0)).unwrap();
    let free = gc_allocate(Value::Num(3.0)).unwrap();
    let targets = [held.handle(), free];
    let answer = crate::gc_with_registered_root_reachability(&targets, &[], &[], |graph| {
        graph.map(|graph| [graph.outside_reaches(0), graph.outside_reaches(1)])
    });
    done_tx.send(()).unwrap();
    worker.join().unwrap();
    assert_eq!(answer, Some([true, false]));
}
