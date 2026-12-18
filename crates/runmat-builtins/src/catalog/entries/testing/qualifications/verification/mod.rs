//! Non-aborting verification qualifications.

use super::*;

mod documentation;
#[cfg(test)]
mod tests;

const FLOOR: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "floor",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Comparison threshold; the current runtime compares numeric scalar values only.",
};
const CEILING: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "ceiling",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Comparison threshold; the current runtime compares numeric scalar values only.",
};
const PROHIBITED: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "prohibited",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Value that must differ from actual.",
};
const GREATER_INPUTS: &[BuiltinParamDescriptor] = &[RECEIVER, ACTUAL, FLOOR, DIAGNOSTIC];
const LESS_INPUTS: &[BuiltinParamDescriptor] = &[RECEIVER, ACTUAL, CEILING, DIAGNOSTIC];
const NOT_EQUAL_INPUTS: &[BuiltinParamDescriptor] = &[RECEIVER, ACTUAL, PROHIBITED, DIAGNOSTIC];
const EMPTY_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "verifyEmpty(testCase, actual, diagnostic...)",
    inputs: TRUE_INPUTS,
    outputs: EMPTY_OUTPUT,
}];
const EQUAL_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "verifyEqual(testCase, actual, expected, diagnostic...)",
    inputs: EQUAL_INPUTS,
    outputs: EMPTY_OUTPUT,
}];
const FALSE_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "verifyFalse(testCase, actual, diagnostic...)",
    inputs: TRUE_INPUTS,
    outputs: EMPTY_OUTPUT,
}];
const GREATER_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "verifyGreaterThan(testCase, actual, floor, diagnostic...)",
    inputs: GREATER_INPUTS,
    outputs: EMPTY_OUTPUT,
}];
const LESS_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "verifyLessThan(testCase, actual, ceiling, diagnostic...)",
    inputs: LESS_INPUTS,
    outputs: EMPTY_OUTPUT,
}];
const NOT_EMPTY_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "verifyNotEmpty(testCase, actual, diagnostic...)",
    inputs: TRUE_INPUTS,
    outputs: EMPTY_OUTPUT,
}];
const NOT_EQUAL_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "verifyNotEqual(testCase, actual, prohibited, diagnostic...)",
    inputs: NOT_EQUAL_INPUTS,
    outputs: EMPTY_OUTPUT,
}];
const THAT_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "verifyThat(testCase, actual, constraint, diagnostic...)",
    inputs: THAT_INPUTS,
    outputs: EMPTY_OUTPUT,
}];
const TRUE_SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "verifyTrue(testCase, actual, diagnostic...)",
    inputs: TRUE_INPUTS,
    outputs: EMPTY_OUTPUT,
}];
const VERIFICATION_ERROR: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TESTING.VERIFICATION_FAILED",
    identifier: Some("RunMat:Test:VerificationFailed"),
    when: "A verification fails outside an active test; inside an active test, its diagnostic is recorded and execution continues.",
    message: "verification failed",
};

pub const VERIFY_EMPTY_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: EMPTY_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[RECEIVER_ERROR, VERIFICATION_ERROR],
};
pub const VERIFY_EQUAL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: EQUAL_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[RECEIVER_ERROR, VERIFICATION_ERROR],
};
pub const VERIFY_FALSE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: FALSE_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[RECEIVER_ERROR, VERIFICATION_ERROR],
};
pub const VERIFY_GREATER_THAN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: GREATER_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[RECEIVER_ERROR, VERIFICATION_ERROR],
};
pub const VERIFY_LESS_THAN_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: LESS_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[RECEIVER_ERROR, VERIFICATION_ERROR],
};
pub const VERIFY_NOT_EMPTY_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: NOT_EMPTY_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[RECEIVER_ERROR, VERIFICATION_ERROR],
};
pub const VERIFY_NOT_EQUAL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: NOT_EQUAL_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[RECEIVER_ERROR, VERIFICATION_ERROR],
};
pub const VERIFY_THAT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: THAT_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[
        RECEIVER_ERROR,
        CONSTRAINT_ERROR,
        UNSUPPORTED_CONSTRAINT_ERROR,
        VERIFICATION_ERROR,
    ],
};
pub const VERIFY_TRUE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: TRUE_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: &[RECEIVER_ERROR, VERIFICATION_ERROR],
};

pub const VERIFY_EMPTY_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.unittest.TestCase.verifyEmpty",
    documentation::VERIFY_EMPTY,
    &VERIFY_EMPTY_DESCRIPTOR,
    inference::verify_empty,
    BuiltinAsyncBehavior::MaySuspend,
);
pub const VERIFY_EQUAL_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.unittest.TestCase.verifyEqual",
    documentation::VERIFY_EQUAL,
    &VERIFY_EQUAL_DESCRIPTOR,
    inference::verify_equal,
    BuiltinAsyncBehavior::MaySuspend,
);
pub const VERIFY_FALSE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.unittest.TestCase.verifyFalse",
    documentation::VERIFY_FALSE,
    &VERIFY_FALSE_DESCRIPTOR,
    inference::verify_false,
    BuiltinAsyncBehavior::MaySuspend,
);
pub const VERIFY_GREATER_THAN_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.unittest.TestCase.verifyGreaterThan",
    documentation::VERIFY_GREATER_THAN,
    &VERIFY_GREATER_THAN_DESCRIPTOR,
    inference::verify_greater_than,
    BuiltinAsyncBehavior::MaySuspend,
);
pub const VERIFY_LESS_THAN_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.unittest.TestCase.verifyLessThan",
    documentation::VERIFY_LESS_THAN,
    &VERIFY_LESS_THAN_DESCRIPTOR,
    inference::verify_less_than,
    BuiltinAsyncBehavior::MaySuspend,
);
pub const VERIFY_NOT_EMPTY_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.unittest.TestCase.verifyNotEmpty",
    documentation::VERIFY_NOT_EMPTY,
    &VERIFY_NOT_EMPTY_DESCRIPTOR,
    inference::verify_not_empty,
    BuiltinAsyncBehavior::MaySuspend,
);
pub const VERIFY_NOT_EQUAL_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.unittest.TestCase.verifyNotEqual",
    documentation::VERIFY_NOT_EQUAL,
    &VERIFY_NOT_EQUAL_DESCRIPTOR,
    inference::verify_not_equal,
    BuiltinAsyncBehavior::MaySuspend,
);
pub const VERIFY_THAT_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.unittest.TestCase.verifyThat",
    documentation::VERIFY_THAT,
    &VERIFY_THAT_DESCRIPTOR,
    inference::verify_that,
    BuiltinAsyncBehavior::MaySuspend,
);
pub const VERIFY_TRUE_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "matlab.unittest.TestCase.verifyTrue",
    documentation::VERIFY_TRUE,
    &VERIFY_TRUE_DESCRIPTOR,
    inference::verify_true,
    BuiltinAsyncBehavior::MaySuspend,
);

macro_rules! qualification {
    ($entry:ident, $name:literal, $summary:literal, $arguments:literal, $inputs:expr, $infer:expr, $error:expr) => {
        pub const $entry: BuiltinCatalogEntry = entry(
            concat!("matlab.unittest.TestCase.", $name),
            BuiltinDocumentation {
                authority: BuiltinDocumentationAuthority::Catalog,
                title: Some(concat!("matlab.unittest.TestCase.", $name)),
                slug: Some(concat!("matlab.unittest.TestCase.", $name)),
                summary: $summary,
                description: $summary,
                keywords: &["test", "qualification"],
                related: &["matlab.unittest.TestCase.verifyEqual"],
                sections: &[documentation::LIFECYCLE],
                examples: &[BuiltinExample {
                    id: "qualification",
                    title: $summary,
                    program: concat!(
                        "testCase = matlab.unittest.TestCase();\nresult = ",
                        $name,
                        "(testCase, ",
                        $arguments,
                        ");"
                    ),
                    display_output: None,
                    compatibility: BuiltinExampleCompatibility::RunMat,
                    harness: BuiltinExampleHarness::Portable,
                    fixture: BuiltinExampleFixture::None,
                    requirements: BuiltinExampleRequirements::NONE,
                    verification: BuiltinExampleVerification::Assertions {
                        source: "assert(isempty(result));",
                    },
                }],
                example_exemption: None,
                faqs: &[],
                links: &[],
                media: &[],
                evidence: documentation::EVIDENCE,
                introduced: None,
                status: Some(BuiltinDocumentationStatus::Partial),
            },
            &BuiltinDescriptor {
                signatures: &[BuiltinSignatureDescriptor {
                    label: concat!($name, "(testCase, ", $arguments, ")"),
                    inputs: $inputs,
                    outputs: EMPTY_OUTPUT,
                }],
                output_mode: BuiltinOutputMode::Fixed,
                completion_policy: BuiltinCompletionPolicy::MethodOnly,
                errors: &[RECEIVER_ERROR, $error],
            },
            $infer,
            BuiltinAsyncBehavior::MaySuspend,
        );
    };
}
qualification!(
    VERIFY_SIZE_CATALOG_ENTRY,
    "verifySize",
    "Verify the dimensions of the array.",
    "ones(2,3), [2 3]",
    EQUAL_INPUTS,
    inference::verify_equal,
    VERIFICATION_ERROR
);
qualification!(
    VERIFY_CLASS_CATALOG_ENTRY,
    "verifyClass",
    "Compare the exact class of the value with a class name.",
    "ones(2), 'double'",
    EQUAL_INPUTS,
    inference::verify_equal,
    VERIFICATION_ERROR
);
qualification!(
    VERIFY_ERROR_CATALOG_ENTRY,
    "verifyError",
    "Check the error identifier from one call to the function handle.",
    "@() error('Example:Bad','bad input'), 'Example:Bad'",
    EQUAL_INPUTS,
    inference::verify_equal,
    VERIFICATION_ERROR
);
qualification!(
    VERIFY_WARNING_CATALOG_ENTRY,
    "verifyWarning",
    "Check for the specified warning during one call to the function handle.",
    "@() warning('Example:Notice','notice'), 'Example:Notice'",
    EQUAL_INPUTS,
    inference::verify_equal,
    VERIFICATION_ERROR
);
qualification!(
    VERIFY_NUM_ELEMENTS_CATALOG_ENTRY,
    "verifyNumElements",
    "Check the number of elements in an array.",
    "ones(2,3), 6",
    EQUAL_INPUTS,
    inference::verify_equal,
    VERIFICATION_ERROR
);
qualification!(
    VERIFY_LENGTH_CATALOG_ENTRY,
    "verifyLength",
    "Check the longest dimension, or zero for an empty array.",
    "ones(2,3), 3",
    EQUAL_INPUTS,
    inference::verify_equal,
    VERIFICATION_ERROR
);
qualification!(
    VERIFY_INSTANCE_OF_CATALOG_ENTRY,
    "verifyInstanceOf",
    "Check the class of a value or an inherited class.",
    "ones(2), 'double'",
    EQUAL_INPUTS,
    inference::verify_equal,
    VERIFICATION_ERROR
);
qualification!(
    VERIFY_SUBSTRING_CATALOG_ENTRY,
    "verifySubstring",
    "Check whether text contains the given substring.",
    "'hello', 'ell'",
    EQUAL_INPUTS,
    inference::verify_equal,
    VERIFICATION_ERROR
);
qualification!(
    VERIFY_MATCHES_CATALOG_ENTRY,
    "verifyMatches",
    "Check whether text matches a regular expression.",
    "'abc123', '[a-z]+[0-9]+'",
    EQUAL_INPUTS,
    inference::verify_equal,
    VERIFICATION_ERROR
);
qualification!(
    VERIFY_GREATER_THAN_OR_EQUAL_CATALOG_ENTRY,
    "verifyGreaterThanOrEqual",
    "Verify the scalar meets the lower bound.",
    "3, 3",
    EQUAL_INPUTS,
    inference::verify_equal,
    VERIFICATION_ERROR
);
qualification!(
    VERIFY_LESS_THAN_OR_EQUAL_CATALOG_ENTRY,
    "verifyLessThanOrEqual",
    "Verify the scalar meets the upper bound.",
    "3, 3",
    EQUAL_INPUTS,
    inference::verify_equal,
    VERIFICATION_ERROR
);
qualification!(
    VERIFY_WARNING_FREE_CATALOG_ENTRY,
    "verifyWarningFree",
    "Check that a function runs without emitting warnings.",
    "@() disp(1)",
    TRUE_INPUTS,
    inference::verify_true,
    VERIFICATION_ERROR
);
qualification!(
    VERIFY_RETURNS_TRUE_CATALOG_ENTRY,
    "verifyReturnsTrue",
    "Check that a function returns a logical true scalar.",
    "@() true",
    TRUE_INPUTS,
    inference::verify_true,
    VERIFICATION_ERROR
);
