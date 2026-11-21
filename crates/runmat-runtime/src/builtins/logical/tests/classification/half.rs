//! Host classification reads binary16 storage directly.

use super::{classify_complex_components, ClassificationBoundary};
use crate::execution::half::HalfMask;
use crate::BuiltinResult;
use runmat_builtins::NumericClassificationPredicate;
use runmat_value::{Binary16, HalfArray, Value};

const ALLOCATION_ERROR: &str = "RunMat:half:ClassificationAllocation";

impl ClassificationBoundary {
    pub(super) async fn classify_half(&self, input: &HalfArray) -> BuiltinResult<Value> {
        let runtime = crate::context::legacy::active();
        HalfMask::capture(runtime.as_ref(), self.name(), ALLOCATION_ERROR)?
            .map(
                input,
                |re, im| Ok(classify(self.predicate, re, im)),
                |error| self.internal(error),
            )
            .await
    }
}

pub(in crate::builtins::logical::tests) async fn half_all_finite(
    input: &HalfArray,
) -> BuiltinResult<bool> {
    let runtime = crate::context::legacy::active();
    HalfMask::capture(runtime.as_ref(), "allfinite", ALLOCATION_ERROR)?
        .scan(
            input,
            |re, im| Ok(classify(NumericClassificationPredicate::Finite, re, im)),
            |_, finite| finite,
        )
        .await
}

fn classify(predicate: NumericClassificationPredicate, re: Binary16, im: Option<Binary16>) -> bool {
    let component = |value: Binary16| match predicate {
        NumericClassificationPredicate::Finite => value.is_finite(),
        NumericClassificationPredicate::Infinite => value.is_infinite(),
        NumericClassificationPredicate::Nan => value.is_nan(),
    };
    match im {
        Some(im) => classify_complex_components(predicate, re, im, component),
        None => component(re),
    }
}
