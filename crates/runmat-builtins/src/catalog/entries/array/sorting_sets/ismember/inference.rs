use super::super::{facts::*, set_facts::RecordMode};
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::BuiltinCatalogEntry;
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    count(request, 2, &mut diagnostics);
    let a = argument(request, 0);
    let b = argument(request, 1);
    accepted_data(&a, true, false, &mut diagnostics, 0);
    accepted_data(&b, true, false, &mut diagnostics, 1);
    let mut flags = super::MembershipOptions::default();
    let mut dynamic = false;
    for index in 2..request.arguments.len() {
        if let Some(word) = text_option(request, index, &mut diagnostics) {
            if let Err(error) = flags.push(&word) {
                diagnostics.push(argument_error(error.code, error.message, index));
            }
        } else {
            dynamic = true;
        }
    }
    let rows = if flags.rows {
        RecordMode::Rows
    } else if dynamic {
        RecordMode::Unknown
    } else {
        RecordMode::Elements
    };
    let shape = match rows {
        RecordMode::Rows => {
            row_compatibility(&a, &b, &mut diagnostics);
            column(dimension(&a.shape, 0))
        }
        RecordMode::Elements => a.shape.clone(),
        RecordMode::Unknown => ShapeFact::Unknown,
    };
    let residency = first_resident(&a, &b);
    finish_fixed_outputs(
        entry,
        request,
        vec![
            logical(shape.clone(), residency.clone()),
            index(shape, residency),
        ],
        diagnostics,
    )
}
