//! A finished result is kept whatever the server answers to the record of its use. Only a refusal
//! before the solve stops a run.
use super::*;
use runmat_runtime::analysis::fea_run_admission::FeaRunScope;

pub(super) const NOTICE: &str =
    "The run finished, but its use couldn't be recorded with the server.";

fn request() -> FeaRunRequest {
    let mut request = FeaRunRequest::local(
        FeaRunKind::Solve,
        1000,
        runmat_execution::Digest::sha256(b"study"),
    )
    .unwrap();
    request.site = FeaRunSite::Dispatched;
    request
}

/// Finish a run whose permit talks to `server` about `lease`. Returns the run's end and what a
/// person reads on its console.
async fn finish(server: String, lease: SimulationLease) -> (Result<(), FeaRunDenied>, String) {
    solve(server, lease, None, |_| {}).await
}

/// The same after `work`, the solve. `renewals` counts what the driver renewed of its own lease.
pub(super) async fn solve(
    server: String,
    lease: SimulationLease,
    renewals: Option<DriverRenewals>,
    work: impl FnOnce(&FeaRunScope) + Send + 'static,
) -> (Result<(), FeaRunDenied>, String) {
    tokio::task::spawn_blocking(move || {
        let mut session = session(&server);
        session.renewals = renewals;
        let initial = budget(
            OperationCount::from_operations(1000),
            OperationCount::from_operations(1000),
            chrono::Utc::now() + chrono::Duration::hours(1),
            lease.heartbeat_seconds,
        )
        .unwrap();
        let (commands, receiver) = tokio::sync::mpsc::channel(1);
        let owner = std::thread::spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(serve(session, lease, initial, receiver));
        });
        let permit = Permit {
            commands: Mutex::new(commands),
            granted: AtomicU64::new(1000),
            initial,
            measurement_version: MeasurementVersion::reference_v1(),
        };
        let scope = FeaRunScope::from_admitted_permit(request(), Box::new(permit)).unwrap();
        let console = runmat_runtime::console::begin_capture().unwrap();
        work(&scope);
        let settled = scope.settle(FeaRunOutcome::Completed);
        let console = console.finish().unwrap();
        owner.join().unwrap();
        (settled, console)
    })
    .await
    .unwrap()
}

/// The server gives `status` and `body` to the settlement, once.
async fn finish_with_answer(status: &'static str, body: &'static str) {
    let (server, handle) = scripted(vec![Step::Answer(status, body)]).await;
    let (settled, console) = finish(server, lease("2099-01-01T00:00:00Z")).await;
    assert_eq!(settled, Ok(()), "{status}");
    assert_eq!(console.matches(NOTICE).count(), 1, "{status}: {console}");
    let seen = handle.await.unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].1["outcome"], "completed");
}

#[tokio::test]
async fn a_recorded_run_gives_no_notice() {
    let (server, handle) = scripted(vec![Step::Serve]).await;
    let (settled, console) = finish(server, lease("2099-01-01T00:00:00Z")).await;
    assert_eq!(settled, Ok(()));
    assert_eq!(console, "");
    handle.await.unwrap();
}

#[tokio::test]
async fn a_refused_record_keeps_the_result() {
    for (status, body) in [
        (
            "401 Unauthorized",
            r#"{"error":{"code":"auth.unauthorized"}}"#,
        ),
        ("403 Forbidden", r#"{"error":{"code":"org.forbidden"}}"#),
        (
            "404 Not Found",
            r#"{"error":{"code":"simulation.lease_not_found"}}"#,
        ),
        (
            "409 Conflict",
            r#"{"error":{"code":"simulation.lease_conflict"}}"#,
        ),
    ] {
        finish_with_answer(status, body).await;
    }
}

#[tokio::test]
async fn an_unreadable_record_keeps_the_result() {
    finish_with_answer("200 OK", "<html>not a receipt</html>").await;
    let oversized: &'static str = Box::leak(" ".repeat(65 * 1024).into_boxed_str());
    finish_with_answer("200 OK", oversized).await;
}

#[tokio::test]
async fn an_unreachable_server_keeps_the_result() {
    // Three seconds of outage window, then the run ends without an answer.
    let expires = (chrono::Utc::now() + chrono::Duration::seconds(3)).to_rfc3339();
    let (server, handle) = scripted(vec![Step::Down(Duration::from_secs(30))]).await;
    let (settled, console) = finish(server, lease(&expires)).await;
    handle.abort();
    assert_eq!(settled, Ok(()));
    assert_eq!(console.matches(NOTICE).count(), 1, "{console}");
}

#[tokio::test]
async fn an_expired_lease_keeps_the_result() {
    // An expired lease gets one try. The server no longer knows it.
    let (server, handle) = scripted(vec![Step::Answer(
        "404 Not Found",
        r#"{"error":{"code":"simulation.lease_not_found"}}"#,
    )])
    .await;
    let (settled, console) = finish(server, lease("2000-01-01T00:00:00Z")).await;
    assert_eq!(settled, Ok(()));
    assert_eq!(console.matches(NOTICE).count(), 1, "{console}");
    assert_eq!(handle.await.unwrap().len(), 1);
}

#[tokio::test]
async fn a_refusal_before_the_solve_stops_the_run() {
    let (server, handle) = scripted(vec![Step::Answer(
        "403 Forbidden",
        r#"{"error":{"code":"org.forbidden"}}"#,
    )])
    .await;
    let admitted = tokio::task::spawn_blocking(move || {
        let admission = NativeFeaAdmission::for_driver(
            &server,
            OrgId::from_uuid(Uuid::from_u128(1)),
            ExecutionDriverLeaseId::from_uuid(Uuid::from_u128(5)),
            1,
            "driver-credential",
        )
        .unwrap();
        FeaRunScope::admit_with(request(), &admission).map(|_| ())
    })
    .await
    .unwrap();
    assert_eq!(admitted, Err(FeaRunDenied::OrganizationForbidden));
    assert_eq!(handle.await.unwrap().len(), 1);
}
