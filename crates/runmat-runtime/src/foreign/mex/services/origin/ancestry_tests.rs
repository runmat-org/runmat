use super::*;
use crate::execution::RuntimeExecutionService;
use crate::foreign::MexCallbackAncestry;
use runmat_execution::cancellation::CancellationSource;
use runmat_mex::{MxApiMode, MxBoundaryInterface, MxValueContext};

#[test]
fn native_origin_admission_checks_logical_parent_before_preparation() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_mex_callback_ancestry(MexCallbackAncestry::from_wire(63).unwrap());
    let codec = Rc::new(MxBoundaryCodec::new(
        Rc::new(MxValueContext::new()),
        MxApiMode::InterleavedComplex,
        MxBoundaryInterface::CMatrix,
    ));
    let cancellation = CancellationSource::new().token();
    let admitted = Rc::new(OriginMexBoundaryAdapter::new(
        Rc::new(RuntimeMexHostServices::new(runtime.clone())),
        Rc::clone(&codec),
    ))
    .prepare(
        OriginMexOperation::OptionalGetVariable {
            workspace: "base".into(),
            name: "absent".into(),
        },
        cancellation.clone(),
    )
    .expect("the 64th logical callback is admitted");
    drop(admitted);
    assert_eq!(runtime.mex_callback_ancestry().wire(), 63);

    let maximum = runtime.with_mex_callback_ancestry(MexCallbackAncestry::from_wire(64).unwrap());
    let rejected = Rc::new(OriginMexBoundaryAdapter::new(
        Rc::new(RuntimeMexHostServices::new(maximum.clone())),
        codec,
    ))
    .prepare(
        OriginMexOperation::OptionalGetVariable {
            workspace: "base".into(),
            name: "absent".into(),
        },
        cancellation,
    );
    let error = match rejected {
        Ok(_) => panic!("the 65th logical callback must be rejected before effects"),
        Err(error) => error,
    };
    assert_eq!(
        error.identifier.as_deref(),
        Some("RunMat:MEX:CallbackDepth")
    );
    assert_eq!(maximum.mex_callback_ancestry().wire(), 64);
}
