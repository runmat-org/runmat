//! A server that can't be reached doesn't stop a solve. A server that refuses does.
use super::finished_result::{solve, NOTICE};
use super::*;

/// Longer than the lease of these runs, which a report renews every second.
const AWAY: Duration = Duration::from_secs(4);

/// A lease that ends while the server is away.
fn short_lease() -> SimulationLease {
    lease(&(chrono::Utc::now() + chrono::Duration::seconds(2)).to_rfc3339())
}

fn driver_renewals() -> (tokio::sync::watch::Sender<u64>, Option<DriverRenewals>) {
    let (sender, receiver) = tokio::sync::watch::channel(1);
    (sender, Some(receiver))
}

#[tokio::test]
async fn a_solve_goes_on_while_the_server_is_away_and_its_use_is_recorded() {
    let (server, handle) = scripted(vec![Step::Down(AWAY), Step::Serve, Step::Serve]).await;
    let (driver, renewals) = driver_renewals();
    let (settled, console) = solve(server, short_lease(), renewals, move |scope| {
        std::thread::sleep(AWAY + Duration::from_millis(500));
        assert_eq!(scope.check(), Ok(()), "the lease ended during the outage");
        // The driver has its own lease again, so the next report is sent.
        driver.send_modify(|count| *count += 1);
        std::thread::sleep(Duration::from_millis(1500));
        assert_eq!(scope.check(), Ok(()));
    })
    .await;
    assert_eq!(settled, Ok(()));
    assert_eq!(console, "");
    let seen = totals(&handle.await.unwrap());
    assert_eq!(seen, [(false, 0), (true, 0)]);
}

#[tokio::test]
async fn a_result_is_saved_when_the_server_stays_away() {
    let (server, handle) = scripted(vec![Step::Down(Duration::from_secs(60))]).await;
    let (_driver, renewals) = driver_renewals();
    let (settled, console) = solve(server, short_lease(), renewals, |scope| {
        std::thread::sleep(AWAY);
        assert_eq!(scope.check(), Ok(()));
        assert!(!scope.cancellation_token().is_cancelled());
    })
    .await;
    handle.abort();
    assert_eq!(settled, Ok(()));
    assert_eq!(console.matches(NOTICE).count(), 1, "{console}");
}

/// The result waits for the end of the settlement, which therefore asks a server that is known to
/// be away only once, however long the lease still lasts.
#[tokio::test]
async fn a_result_does_not_wait_for_a_server_that_is_known_to_be_away() {
    let (server, handle) = scripted(vec![Step::Down(Duration::from_secs(60))]).await;
    let (_driver, renewals) = driver_renewals();
    let long = lease("2099-01-01T00:00:00Z");
    let (sender, solved) = std::sync::mpsc::channel();
    let (settled, console) = solve(server, long, renewals, move |scope| {
        std::thread::sleep(AWAY);
        assert_eq!(scope.check(), Ok(()));
        sender.send(Instant::now()).unwrap();
    })
    .await;
    handle.abort();
    let waited = solved.recv().unwrap().elapsed();
    assert!(waited < Duration::from_secs(5), "{waited:?}");
    assert_eq!(settled, Ok(()));
    assert_eq!(console.matches(NOTICE).count(), 1, "{console}");
}

#[test]
fn the_time_the_server_waits_for_a_report_does_not_end_a_solve() {
    let operations = OperationCount::from_operations(1000);
    let soon = chrono::Utc::now() + chrono::Duration::seconds(2);
    let held = budget(operations, operations, soon, 1).unwrap();
    assert_eq!(
        held.expires_at_unix_millis,
        local_fea_run_budget().expires_at_unix_millis
    );
}

#[tokio::test]
async fn after_an_outage_the_first_answer_counts_and_a_refusal_stops_the_run() {
    let (server, handle) = scripted(vec![
        // Windows tries a refused connection again for about two seconds. The report sent after
        // one second must have failed before the server is back.
        Step::Down(Duration::from_millis(3500)),
        Step::Answer("403 Forbidden", r#"{"error":{"code":"org.forbidden"}}"#),
        Step::Serve,
    ])
    .await;
    let (driver, renewals) = driver_renewals();
    let (settled, console) = solve(server, short_lease(), renewals, move |scope| {
        // The server is back, but the driver hasn't renewed its lease: nothing is asked.
        std::thread::sleep(AWAY);
        assert_eq!(scope.check(), Ok(()));
        driver.send_modify(|count| *count += 1);
        std::thread::sleep(Duration::from_millis(1500));
        assert_eq!(scope.check(), Err(FeaRunDenied::OrganizationForbidden));
        assert!(scope.cancellation_token().is_cancelled());
    })
    .await;
    assert_eq!(settled, Err(FeaRunDenied::OrganizationForbidden));
    assert_eq!(console, "");
    let seen = handle.await.unwrap();
    assert_eq!(totals(&seen), [(false, 0), (true, 0)]);
    assert_eq!(seen[1].1["outcome"], "failed");
}

#[tokio::test]
async fn a_refused_renewal_stops_the_solve_at_once() {
    for (status, body, denied) in [
        (
            "401 Unauthorized",
            r#"{"error":{"code":"auth.unauthorized"}}"#,
            FeaRunDenied::SignInRequired,
        ),
        (
            "403 Forbidden",
            r#"{"error":{"code":"org.forbidden"}}"#,
            FeaRunDenied::OrganizationForbidden,
        ),
        (
            "404 Not Found",
            r#"{"error":{"code":"simulation.lease_not_found"}}"#,
            FeaRunDenied::LeaseExpired,
        ),
    ] {
        let (server, handle) = scripted(vec![Step::Answer(status, body), Step::Serve]).await;
        let (_driver, renewals) = driver_renewals();
        let expected = denied.clone();
        let long = lease("2099-01-01T00:00:00Z");
        let (settled, _) = solve(server, long, renewals, move |scope| {
            std::thread::sleep(Duration::from_millis(1800));
            assert_eq!(scope.check(), Err(expected));
            assert!(scope.cancellation_token().is_cancelled());
        })
        .await;
        assert_eq!(settled, Err(denied), "{status}");
        handle.await.unwrap();
    }
}
