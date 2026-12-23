use super::*;
use crate::native::{
    NativeCallKind, NativeCancellation, NativeException, NativeFrameKind, NativeResumeState,
    NativeRoot, NativeSourceLocation, NativeValueRef,
};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn call_and_frame_require_exact_borrowed_state() {
    let mut resume = NativeResumeState::default();
    let mut local = NativeValueRef::NULL;
    let root = NativeRoot {
        value: NativeValueRef::NULL,
        kind: crate::native::NativeRootKind::LOCAL,
        slot: 0,
    };
    let mut frame = NativeFrame {
        kind: NativeFrameKind::FUNCTION,
        locals: &mut local,
        local_count: 1,
        operands: std::ptr::null_mut(),
        operand_capacity: 0,
        roots: NativeRootSet {
            roots: &root,
            count: 1,
        },
        resume: &mut resume,
        ..NativeFrame::default()
    };
    assert_eq!(frame.validate(), Ok(()));

    let host = std::ptr::dangling::<crate::native::NativeHostVTable>();
    let call = NativeCall {
        kind: NativeCallKind::DIRECT,
        host,
        frame: &mut frame,
        ..NativeCall::default()
    };
    assert_eq!(call.validate(), Ok(()));

    let invalid = NativeCall {
        requested_outputs: 1,
        ..call
    };
    assert_eq!(
        invalid.validate().unwrap_err().field,
        "native.call.requested_outputs"
    );

    let invalid_kind = NativeCall {
        kind: NativeCallKind(u32::MAX),
        ..call
    };
    assert_eq!(
        invalid_kind.validate().unwrap_err().field,
        "native.call.kind"
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn unknown_control_codes_fail_closed_without_invalid_rust_enums() {
    assert!(!NativeCancellationReason(u32::MAX).is_known());
    assert!(!NativeResumeKind(u32::MAX).is_known());
    assert!(!NativeDeoptReason(u32::MAX).is_known());
    assert!(!NativeValueRef {
        handle: 1,
        generation: 0
    }
    .is_valid());

    let invalid_resume = NativeResumeState {
        flags: 1,
        ..NativeResumeState::default()
    };
    assert_eq!(
        invalid_resume.validate().unwrap_err().field,
        "native.resume.flags"
    );

    let invalid_source = NativeSourceLocation {
        start: 2,
        end: 1,
        ..NativeSourceLocation::default()
    };
    assert_eq!(
        invalid_source.validate().unwrap_err().field,
        "native.source_location"
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn transactional_exit_variants_validate_their_selected_payload() {
    assert_eq!(NativeExit::completed(2).validate(), Ok(()));
    assert_eq!(
        NativeExit::exception(NativeException {
            handle: 7,
            generation: 1,
            source: NativeSourceLocation::default(),
        })
        .validate(),
        Ok(())
    );
    assert_eq!(
        NativeExit::cancelled(NativeCancellation {
            reason: NativeCancellationReason::DEADLINE,
            reserved: 0,
            generation: 2,
        })
        .validate(),
        Ok(())
    );
    assert!(NativeExit::exception(NativeException::default())
        .validate()
        .is_err());

    let mut resume = NativeResumeState::default();
    let mut frame = NativeFrame {
        resume: &mut resume,
        ..NativeFrame::default()
    };
    let mut result = NativeValueRef::NULL;
    let call = NativeCall {
        requested_outputs: 1,
        host: std::ptr::dangling::<crate::native::NativeHostVTable>(),
        frame: &mut frame,
        results: &mut result,
        result_capacity: 1,
        ..NativeCall::default()
    };
    assert_eq!(call.validate_exit(&NativeExit::completed(1)), Ok(()));
    assert_eq!(
        call.validate_exit(&NativeExit::completed(2))
            .unwrap_err()
            .field,
        "native.exit.produced_outputs"
    );

    let mut non_transactional = NativeExit::cancelled(NativeCancellation {
        reason: NativeCancellationReason::REQUESTED,
        reserved: 0,
        generation: 1,
    });
    non_transactional.produced_outputs = 1;
    assert_eq!(
        call.validate_exit(&non_transactional).unwrap_err().field,
        "native.exit.produced_outputs"
    );
}
