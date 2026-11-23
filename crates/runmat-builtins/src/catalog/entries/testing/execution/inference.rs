use std::collections::BTreeMap;

use crate::catalog::inference::{argument_error, finish_fixed, finish_fixed_outputs};
use crate::BuiltinCatalogEntry;
use runmat_types::{
    AliasFact, CallInference, CallRequest, DynamicReason, MutationFact, ObjectFact, ShapeFact,
    StorageFact, StructFact, ValueFact, ValueKindFact,
};

const RUNNER_CLASS: runmat_types::StaticClassIdentity = runmat_types::standard::UNIT_TEST_RUNNER;
const SUITE_CLASS: runmat_types::StaticClassIdentity = runmat_types::standard::UNIT_TEST_SUITE;
const RESULT_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.unittest.TestResult");

fn object(
    class: runmat_types::StaticClassIdentity,
    shape: ShapeFact,
    properties: BTreeMap<String, ValueFact>,
    handle: bool,
) -> ValueFact {
    let mut fact = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(class.owned()),
            properties,
            properties_complete: false,
            handle_semantics: Some(handle),
        }),
        shape,
        StorageFact::Opaque,
    );
    if handle {
        fact.alias = AliasFact::Identity;
        fact.mutation = MutationFact::HandleSemantics;
    }
    fact
}

fn runner() -> ValueFact {
    object(
        RUNNER_CLASS,
        ShapeFact::Scalar,
        BTreeMap::from([(
            "Plugins".into(),
            ValueFact::unknown(DynamicReason::RuntimeValue),
        )]),
        true,
    )
}

fn suite() -> ValueFact {
    object(
        SUITE_CLASS,
        ShapeFact::from(vec![Some(1), None]),
        BTreeMap::from([
            ("Name".into(), ValueFact::scalar(ValueKindFact::String)),
            (
                "ProcedureName".into(),
                ValueFact::scalar(ValueKindFact::String),
            ),
            ("TestFile".into(), ValueFact::scalar(ValueKindFact::String)),
        ]),
        false,
    )
}

fn results() -> ValueFact {
    object(
        RESULT_CLASS,
        ShapeFact::from(vec![Some(1), None]),
        BTreeMap::from([
            ("Name".into(), ValueFact::scalar(ValueKindFact::String)),
            ("Passed".into(), ValueFact::scalar(ValueKindFact::Logical)),
            ("Failed".into(), ValueFact::scalar(ValueKindFact::Logical)),
            (
                "Incomplete".into(),
                ValueFact::scalar(ValueKindFact::Logical),
            ),
            (
                "Details".into(),
                ValueFact::scalar(ValueKindFact::Struct(StructFact::scalar(
                    BTreeMap::new(),
                    false,
                ))),
            ),
        ]),
        false,
    )
}

fn invalid_arity(
    request: &CallRequest,
    expected: usize,
    name: &str,
) -> Vec<runmat_types::InferenceDiagnostic> {
    if request.arguments.len() == expected {
        Vec::new()
    } else {
        vec![argument_error(
            "RM-TESTING-EXECUTION-ARITY",
            format!("{name} expects {expected} input(s)"),
            request.arguments.len(),
        )]
    }
}

fn object_or_unknown(fact: &ValueFact) -> bool {
    matches!(
        &fact.kind,
        ValueKindFact::Object(_) | ValueKindFact::Unknown
    )
}

pub(super) fn functiontests(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = invalid_arity(request, 1, "functiontests");
    if request.arguments.first().is_some_and(|argument| {
        !matches!(
            &argument.kind,
            ValueKindFact::Cell(_) | ValueKindFact::Unknown
        )
    }) {
        diagnostics.push(argument_error(
            "RM-TESTING-FUNCTIONTESTS-CELL",
            "functiontests requires a cell array of function handles",
            0,
        ));
    }
    finish_fixed(entry, request, suite(), diagnostics)
}

pub(super) fn with_text_output(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    finish_fixed(
        entry,
        request,
        runner(),
        runner_option_diagnostics(request, 0),
    )
}

pub(super) fn testrunner(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let offset = request.arguments.len() % 2;
    let mut diagnostics = runner_option_diagnostics(request, offset);
    if offset == 1
        && request.literals.literal_string_at(0).is_some_and(|name| {
            !name.eq_ignore_ascii_case("minimal") && !name.eq_ignore_ascii_case("textoutput")
        })
    {
        diagnostics.push(argument_error(
            "RM-TESTING-RUNNER-PRESET",
            "testrunner expects minimal or textoutput",
            0,
        ));
    }
    finish_fixed(entry, request, runner(), diagnostics)
}

fn runner_option_diagnostics(
    request: &CallRequest,
    offset: usize,
) -> Vec<runmat_types::InferenceDiagnostic> {
    if !(request.arguments.len() - offset).is_multiple_of(2) {
        vec![argument_error(
            "RM-TESTING-RUNNER-OPTIONS",
            "TestRunner options must be name-value pairs",
            request.arguments.len() - 1,
        )]
    } else {
        (offset..request.arguments.len())
            .step_by(2)
            .filter_map(|index| {
                let name = request.literals.literal_string_at(index)?;
                (!name.eq_ignore_ascii_case("OutputDetail")
                    && !name.eq_ignore_ascii_case("LoggingLevel"))
                .then(|| {
                    argument_error(
                        "RM-TESTING-UNSUPPORTED-RUNNER-OPTION",
                        "TestRunner expects OutputDetail or LoggingLevel",
                        index,
                    )
                })
            })
            .collect()
    }
}

pub(super) fn with_no_plugins(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_fixed(
        entry,
        request,
        runner(),
        invalid_arity(request, 0, "withNoPlugins"),
    )
}

pub(super) fn add_plugin(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = invalid_arity(request, 2, "addPlugin");
    if request
        .arguments
        .first()
        .is_some_and(|argument| !object_or_unknown(argument))
    {
        diagnostics.push(argument_error(
            "RM-TESTING-RUNNER-RECEIVER",
            "addPlugin requires a TestRunner handle",
            0,
        ));
    }
    if request
        .arguments
        .get(1)
        .is_some_and(|argument| !object_or_unknown(argument))
    {
        diagnostics.push(argument_error(
            "RM-TESTING-RUNNER-PLUGIN",
            "addPlugin requires a plugin object",
            1,
        ));
    }
    finish_fixed_outputs(entry, request, Vec::new(), diagnostics)
}

pub(super) fn buffer_store(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_fixed_outputs(
        entry,
        request,
        Vec::new(),
        invalid_arity(request, 3, "storeIn"),
    )
}

pub(super) fn buffer_retrieve(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let errors = if matches!(request.arguments.len(), 2 | 4) {
        Vec::new()
    } else {
        invalid_arity(request, 2, "retrieveFrom")
    };
    finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
        errors,
    )
}

pub(super) fn run(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = invalid_arity(request, 2, "TestRunner.run");
    if request
        .arguments
        .first()
        .is_some_and(|argument| !object_or_unknown(argument))
    {
        diagnostics.push(argument_error(
            "RM-TESTING-RUNNER-RECEIVER",
            "run requires a TestRunner handle",
            0,
        ));
    }
    if request
        .arguments
        .get(1)
        .is_some_and(|argument| !object_or_unknown(argument))
    {
        diagnostics.push(argument_error(
            "RM-TESTING-RUNNER-SUITE",
            "run requires a TestSuite selection",
            1,
        ));
    }
    finish_fixed(entry, request, results(), diagnostics)
}

pub(super) fn suite_run(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = invalid_arity(request, 1, "TestSuite.run");
    if request
        .arguments
        .first()
        .is_some_and(|suite| match &suite.kind {
            ValueKindFact::Unknown => false,
            ValueKindFact::Object(object) => object
                .runtime_class
                .as_ref()
                .is_some_and(|class| !class.is(SUITE_CLASS)),
            _ => true,
        })
    {
        diagnostics.push(argument_error(
            "RM-TESTING-SUITE-RECEIVER",
            "TestSuite.run requires a TestSuite selection",
            0,
        ));
    }
    finish_fixed(entry, request, results(), diagnostics)
}
