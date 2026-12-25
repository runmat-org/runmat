use super::*;
use crate::console::ConsoleStream;

fn entry(text: &str) -> ConsoleEntry {
    ConsoleEntry {
        stream: ConsoleStream::Stdout,
        text: text.into(),
        timestamp_ms: 0,
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn inherited_outer_capture_survives_child_overlay_but_closure_is_exact() {
    let context = RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let parent = PollProjection::legacy(ConsoleCaptureProjection::default());
    let outer = ConsoleCaptureProjection::begin(&parent, &context).unwrap();
    let child = PollProjection::legacy(parent.borrow().snapshot());
    let inner = ConsoleCaptureProjection::begin(&child, &context).unwrap();
    assert!(matches!(
        ConsoleCaptureProjection::record(
            &child,
            entry("stale"),
            &context,
            Some(&|| Err(HostAllocationError::StaleAuthority)),
        ),
        Err(HostAllocationError::StaleAuthority)
    ));
    assert!(matches!(
        ConsoleCaptureProjection::record(&child, entry("inner"), &context, None).unwrap(),
        CaptureRoute::Captured
    ));
    let inner = inner.finish();
    assert_eq!(inner.len(), 1);
    assert_eq!(inner[0].text, "inner");
    assert!(matches!(
        ConsoleCaptureProjection::record(&child, entry("outer"), &context, None).unwrap(),
        CaptureRoute::Captured
    ));
    assert_eq!(outer.finish()[0].text, "outer");
    let CaptureRoute::Uncaptured(entry) =
        ConsoleCaptureProjection::record(&child, entry("after parent retirement"), &context, None)
            .unwrap()
    else {
        panic!("retired capture must return the entry")
    };
    assert_eq!(entry.text, "after parent retirement");
}
