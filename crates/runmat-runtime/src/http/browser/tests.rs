use super::*;
use crate::context::RuntimeContext;
use crate::execution::RuntimeExecutionService;
use std::error::Error;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};
use wasm_bindgen_test::wasm_bindgen_test;

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
}

fn blob_request() -> (HttpRequest, String) {
    let parts = js_sys::Array::new();
    parts.push(&JsValue::from_str("RunMat async HTTP"));
    let blob = web_sys::Blob::new_with_str_sequence(&parts).expect("blob");
    let url = web_sys::Url::create_object_url_with_blob(&blob).expect("blob URL");
    let request = HttpRequest {
        url: url::Url::parse(&url).expect("parse blob URL"),
        method: crate::http::HttpMethod::Get,
        headers: Vec::new(),
        body: None,
        timeout: std::time::Duration::from_secs(5),
        user_agent: "RunMat browser test".into(),
    };
    (request, url)
}

#[wasm_bindgen_test(async)]
async fn browser_http_service_fetches_without_synchronous_xhr() {
    let (request, url) = blob_request();
    let response = BrowserHttpService::new()
        .send(runtime(), request)
        .await
        .expect("async XHR");
    web_sys::Url::revoke_object_url(&url).expect("revoke blob URL");
    assert_eq!(response.body, b"RunMat async HTTP");
}

#[wasm_bindgen_test]
fn dropping_pending_browser_request_is_safe() {
    let (request, url) = blob_request();
    let mut request = BrowserHttpService::new().send(runtime(), request);
    let waker = futures::task::noop_waker();
    assert!(matches!(
        Pin::as_mut(&mut request).poll(&mut Context::from_waker(&waker)),
        Poll::Pending
    ));
    drop(request);
    web_sys::Url::revoke_object_url(&url).expect("revoke blob URL");
}

#[wasm_bindgen_test]
fn browser_exception_remains_on_transport_source_chain() {
    let (request, url) = blob_request();
    let exception = DomException::new_with_message("bad header").expect("DOM exception");
    let error = map_js_error(&request, exception.into());
    assert!(error
        .source()
        .and_then(|source| source.downcast_ref::<BrowserJsError>())
        .is_some());
    web_sys::Url::revoke_object_url(&url).expect("revoke blob URL");
}
