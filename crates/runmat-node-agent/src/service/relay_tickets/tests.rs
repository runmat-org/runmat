use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use runmat_execution_transport_native::control::{AllocationRole, ResourceRequest};

use super::*;

fn allocation(id: &str) -> NodeAllocation {
    NodeAllocation {
        id: id.into(),
        run_id: "run".into(),
        project_id: "project".into(),
        queue: "default".into(),
        resources: ResourceRequest {
            cpu_millicores: 1000,
            memory_bytes: 1 << 30,
            scratch_bytes: 0,
            accelerators: Vec::new(),
            maximum_wall_millis: 60_000,
        },
        accelerator_devices: Vec::new(),
        role: AllocationRole::Worker,
        state: "active".into(),
        fencing_token: 1,
        expires_at_millis: i64::MAX,
    }
}

fn bootstrap(allocation: &NodeAllocation) -> WorkerBootstrapCredential {
    WorkerBootstrapCredential {
        run_id: allocation.run_id.clone(),
        org_id: "org".into(),
        project_id: allocation.project_id.clone(),
        allocation_lease_id: allocation.id.clone(),
        allocation_fencing_token: 1,
        driver_fencing_token: 1,
        endpoint_fingerprint: "f".repeat(64),
        run_key_envelope: vec![1],
        expires_at_millis: i64::MAX,
        relay_path: format!("/relay/{}", allocation.id),
        relay_protocol: "protocol".into(),
        relay_ticket: format!("secret-of-{}", allocation.id),
        ready_v1: false,
    }
}

type Script = Arc<Mutex<Vec<TransportResult<()>>>>;

/// One pass of the agent's loop. The server follows `script`, then agrees.
fn pass(
    tickets: &mut RelayTickets,
    script: &Script,
    asked: &Arc<AtomicUsize>,
    running: &[&str],
) -> Vec<String> {
    tickets
        .answer(
            |id| running.contains(&id),
            |allocation| {
                asked.fetch_add(1, Ordering::SeqCst);
                let next = script.lock().unwrap().pop();
                async move {
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    next.unwrap_or(Ok(())).map(|()| bootstrap(&allocation))
                }
            },
            |allocation, bootstrap| {
                assert_eq!(allocation.id, bootstrap.allocation_lease_id);
                Ok(())
            },
        )
        .into_iter()
        .map(|(id, error)| format!("{id}: {error}"))
        .collect()
}

#[tokio::test(start_paused = true)]
async fn each_folder_gets_tickets_for_its_own_allocation_only() {
    let root = tempfile::tempdir().unwrap();
    let mut tickets = RelayTickets::default();
    let (script, asked) = (Script::default(), Arc::default());
    let folders = ["a", "b"].map(|id| {
        let sandbox = root.path().join(id);
        std::fs::create_dir(&sandbox).unwrap();
        let folder = RelayTicketFolder::create(&sandbox).unwrap();
        tickets.watch(&allocation(id), folder.clone());
        folder
    });
    folders[0].request(2).unwrap();
    folders[1].request(5).unwrap();
    for _ in 0..4 {
        // The pass itself never waits for the server.
        let started = Instant::now();
        assert!(pass(&mut tickets, &script, &asked, &["a", "b"]).is_empty());
        assert_eq!(started.elapsed(), Duration::ZERO);
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    assert_eq!(asked.load(Ordering::SeqCst), 2);
    for (folder, request, id) in [(&folders[0], 2, "a"), (&folders[1], 5, "b")] {
        let Some(RelayTicketAnswer::Ticket(ticket)) = folder.take_answer(request).unwrap() else {
            panic!("no ticket for {id}");
        };
        assert_eq!(ticket.relay_ticket, format!("secret-of-{id}"));
    }
    // A number that was answered isn't answered again.
    folders[0].request(2).unwrap();
    let faults = pass(&mut tickets, &script, &asked, &["a", "b"]);
    assert!(faults[0].starts_with("a: "), "{faults:?}");
    assert_eq!(asked.load(Ordering::SeqCst), 2);
    // The process of b has ended.
    pass(&mut tickets, &script, &asked, &["a"]);
    assert!(!folders[1].path().exists());
    assert!(folders[0].path().exists());
}

#[tokio::test(start_paused = true)]
async fn an_outage_keeps_the_request_and_a_refusal_answers_it() {
    let root = tempfile::tempdir().unwrap();
    let mut tickets = RelayTickets::default();
    let asked = Arc::default();
    let script: Script = Arc::new(Mutex::new(vec![
        Err(TransportError::Integrity),
        Err(TransportError::StaleAuthority),
        Err(TransportError::Unavailable("down".into())),
        Err(TransportError::NotReady),
    ]));
    let folder = RelayTicketFolder::create(root.path()).unwrap();
    tickets.watch(&allocation("a"), folder.clone());
    folder.request(3).unwrap();
    let mut faults = Vec::new();
    let mut passes = 0;
    let answer = loop {
        faults.extend(pass(&mut tickets, &script, &asked, &["a"]));
        if let Some(answer) = folder.take_answer(3).unwrap() {
            break answer;
        }
        passes += 1;
        assert!(passes < 30);
        tokio::time::sleep(Duration::from_millis(500)).await;
    };
    assert!(matches!(answer, RelayTicketAnswer::Refused(_)));
    assert_eq!(asked.load(Ordering::SeqCst), 4);
    // At most one question a second.
    assert!(passes >= 6, "{passes}");
    assert_eq!(faults.len(), 1);
    assert!(!faults[0].contains("secret"));
}

#[tokio::test(start_paused = true)]
async fn a_withdrawn_request_or_an_ended_process_gets_no_ticket() {
    let root = tempfile::tempdir().unwrap();
    let mut tickets = RelayTickets::default();
    let (script, asked) = (Script::default(), Arc::default());
    let folder = RelayTicketFolder::create(root.path()).unwrap();
    tickets.watch(&allocation("a"), folder.clone());
    folder.request(2).unwrap();
    pass(&mut tickets, &script, &asked, &["a"]);
    folder.withdraw(2);
    tokio::time::sleep(Duration::from_secs(1)).await;
    pass(&mut tickets, &script, &asked, &["a"]);
    assert!(folder.take_answer(2).unwrap().is_none());

    folder.request(3).unwrap();
    pass(&mut tickets, &script, &asked, &["a"]);
    tokio::time::sleep(Duration::from_secs(1)).await;
    pass(&mut tickets, &script, &asked, &[]);
    assert!(!folder.path().exists());
}
