use js_sys::{Object, Reflect};
use wasm_bindgen::JsValue;

pub fn source_request(name: &str, source: &str, requested_outputs: u32) -> JsValue {
    let source_payload = Object::new();
    Reflect::set(
        &source_payload,
        &JsValue::from_str("kind"),
        &JsValue::from_str("text"),
    )
    .unwrap();
    Reflect::set(
        &source_payload,
        &JsValue::from_str("name"),
        &JsValue::from_str(name),
    )
    .unwrap();
    Reflect::set(
        &source_payload,
        &JsValue::from_str("text"),
        &JsValue::from_str(source),
    )
    .unwrap();
    let request = Object::new();
    Reflect::set(&request, &JsValue::from_str("source"), &source_payload).unwrap();
    Reflect::set(
        &request,
        &JsValue::from_str("compatibility"),
        &JsValue::from_str("runmat"),
    )
    .unwrap();
    Reflect::set(
        &request,
        &JsValue::from_str("requestedOutputs"),
        &JsValue::from_f64(f64::from(requested_outputs)),
    )
    .unwrap();
    request.into()
}
