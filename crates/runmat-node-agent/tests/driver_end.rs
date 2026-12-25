//! The node agent reports the end of a driver only where the driver could not and nothing else
//! continues the run.

use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use runmat_execution_transport_native::control::{DriverBootstrapCredential, NodeControlPlane};
use runmat_node_agent::service::HttpNodeControlPlane;

#[derive(Clone)]
struct Server {
    run_state: &'static str,
    transitions: Arc<Mutex<Vec<serde_json::Value>>>,
}

async fn transitions_after_report(run_state: &'static str, after_start: bool) -> Vec<String> {
    let server = Server {
        run_state,
        transitions: Arc::default(),
    };
    let routes = Router::new()
        .route(
            "/v1/execution/drivers/:lease/heartbeat",
            post(|State(server): State<Server>| async move {
                Json(serde_json::json!({
                    "runState": server.run_state,
                    "cancellationRequested": false,
                    "expiresAt": "2100-01-01T00:00:00Z",
                }))
            }),
        )
        .route(
            "/v1/execution/drivers/:lease/transition",
            post(
                |State(server): State<Server>, Json(body): Json<serde_json::Value>| async move {
                    server.transitions.lock().unwrap().push(body);
                    // The agent needs no more than the status of the answer.
                    axum::http::StatusCode::CONFLICT
                },
            ),
        )
        .with_state(server.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, routes).await.unwrap() });
    let control = HttpNodeControlPlane::new(format!("http://{address}")).unwrap();
    let driver = DriverBootstrapCredential {
        run_id: "run-1".into(),
        org_id: format!("org_{:032x}", 1),
        project_id: "project-1".into(),
        allocation_lease_id: "lease-1".into(),
        driver_lease_id: format!("drv_{:032x}", 1),
        fencing_token: 1,
        credential: "credential".into(),
        ready_v1: false,
        expires_at_millis: 4_000_000_000_000,
    };
    let _ = control
        .report_driver_end(&driver, "driver-start-failed", after_start)
        .await;
    let transitions = server.transitions.lock().unwrap();
    transitions
        .iter()
        .map(|body| format!("{} {}", body["target"], body["reasonCode"]).replace('"', ""))
        .collect()
}

#[tokio::test]
async fn a_run_ends_with_its_driver_unless_it_can_continue_or_has_ended() {
    let failed = vec!["failed driver-start-failed".to_owned()];
    assert_eq!(transitions_after_report("starting", false).await, failed);
    // The run may continue from its checkpoint on another machine.
    assert!(transitions_after_report("running", false).await.is_empty());
    assert_eq!(transitions_after_report("running", true).await, failed);
    for after_start in [false, true] {
        assert_eq!(
            transitions_after_report("cancelling", after_start).await,
            ["cancelled driver-start-failed"]
        );
    }
    assert!(transitions_after_report("succeeded", true).await.is_empty());
}
