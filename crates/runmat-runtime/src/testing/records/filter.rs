//! Filter the original builtin diagnostic values while retaining their payloads.

use runmat_types::standard::{
    UNIT_TEST_DIAGNOSTIC_RECORD, UNIT_TEST_EXCEPTION_RECORD, UNIT_TEST_LOGGED_RECORD,
    UNIT_TEST_QUALIFICATION_RECORD,
};
use runmat_value::{BuiltinObjectArrayFamily, ObjectArray, Value};

use crate::context::RuntimeContext;
use crate::execution::object_array::{Class, ObjectArrayConstruction};
use crate::execution::RootedValue;
use crate::BuiltinResult;

#[derive(Clone, Copy)]
pub(crate) enum RecordSelection {
    Failed,
    Incomplete,
    Logged,
    Passed,
}

pub(crate) fn admits_diagnostic_record_array(array: &ObjectArray) -> bool {
    let family = BuiltinObjectArrayFamily::DiagnosticRecord;
    if array.admitted_builtin_family() == Some(family) {
        return true;
    }
    // Ordinary concatenation can assemble homogeneous real record values.
    // Without any elements it cannot authenticate a same-named class by
    // observation; only the family constructor may attest to such an array.
    !array.is_empty()
        && family.leaf_class(array.class_name()).is_some_and(|leaf| {
            array
                .data()
                .iter()
                .all(|value| family.leaf(value) == Some(leaf))
        })
}

pub(crate) fn select(
    runtime: Option<&RuntimeContext>,
    records: Value,
    selection: RecordSelection,
) -> BuiltinResult<RootedValue> {
    super::super::ensure_testing_classes();
    let family = BuiltinObjectArrayFamily::DiagnosticRecord;
    let (items, preserve_column) = match &records {
        Value::ObjectArray(array) if admits_diagnostic_record_array(array) => (
            array.data(),
            array.shape().len() == 2 && array.shape()[0] != 1 && array.shape()[1] == 1,
        ),
        Value::Object(_) if family.leaf(&records).is_some() => {
            (std::slice::from_ref(&records), false)
        }
        _ => return Err(invalid_record()),
    };
    let records = RootedValue::in_optional_context(records.clone(), runtime)?;
    let mut count = 0;
    let mut class = None;
    for item in items {
        let leaf = family.leaf(item).ok_or_else(invalid_record)?;
        if selected(leaf, item, selection) {
            count += 1;
            class = Some(match class {
                Some(previous) if previous != leaf => UNIT_TEST_DIAGNOSTIC_RECORD,
                _ => leaf,
            });
        }
    }
    let class = class.unwrap_or(match selection {
        RecordSelection::Logged => UNIT_TEST_LOGGED_RECORD,
        RecordSelection::Passed => UNIT_TEST_QUALIFICATION_RECORD,
        RecordSelection::Failed | RecordSelection::Incomplete => UNIT_TEST_DIAGNOSTIC_RECORD,
    });
    let matches = |item: &&Value| {
        family
            .leaf(item)
            .is_some_and(|leaf| selected(leaf, item, selection))
    };
    if count == 1 {
        let only = items
            .iter()
            .find(matches)
            .expect("one selected record")
            .clone();
        return RootedValue::in_optional_context(only, runtime);
    }
    let shape = if preserve_column {
        [count, 1]
    } else {
        [1, count]
    };
    let mut output = ObjectArrayConstruction::new(
        runtime,
        Class::BuiltinFamily(family, class),
        count,
        &shape,
        std::iter::empty(),
        false,
    )?;
    for item in items.iter().filter(matches) {
        output.push(item.clone())?;
    }
    let result = output.finish();
    drop(records);
    result
}

fn selected(
    leaf: runmat_types::StaticClassIdentity,
    item: &Value,
    selection: RecordSelection,
) -> bool {
    use RecordSelection::*;
    if leaf == UNIT_TEST_LOGGED_RECORD {
        return matches!(selection, Logged);
    }
    if leaf == UNIT_TEST_EXCEPTION_RECORD {
        return matches!(selection, Failed | Incomplete);
    }
    let Value::Object(record) = item else {
        return false;
    };
    let matches_event = |name: &str| match record.property("Event") {
        Some(Value::CharArray(chars)) => chars
            .data()
            .iter()
            .map(|unit| unit.raw())
            .eq(name.encode_utf16()),
        Some(Value::String(text)) => text.as_str() == Some(name),
        _ => false,
    };
    let assertions = || matches_event("AssertionFailed") || matches_event("FatalAssertionFailed");
    match selection {
        Failed => matches_event("VerificationFailed") || assertions(),
        Incomplete => matches_event("AssumptionFailed") || assertions(),
        Passed => [
            "VerificationPassed",
            "AssumptionPassed",
            "AssertionPassed",
            "FatalAssertionPassed",
        ]
        .into_iter()
        .any(matches_event),
        Logged => false,
    }
}

fn invalid_record() -> crate::RuntimeError {
    crate::build_runtime_error("expected builtin DiagnosticRecord objects")
        .with_identifier("RunMat:Testing:InvalidDiagnosticRecords")
        .build()
}
