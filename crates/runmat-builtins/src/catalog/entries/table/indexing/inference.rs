use crate::catalog::inference::{argument_error, finish_fixed};
use crate::BuiltinCatalogEntry;
use runmat_types::*;
use std::collections::BTreeMap;

fn infer(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    class: StaticClassIdentity,
    assignment: bool,
) -> CallInference {
    let expected_count = if assignment { 3 } else { 2 };
    let mut diagnostics = Vec::new();
    if request.arguments.len() != expected_count {
        diagnostics.push(argument_error(
            "RM-TABULAR-SUBSCRIPT-ARITY",
            format!("expected {expected_count} inputs"),
            0,
        ));
    }
    let receiver = request.arguments.first();
    if let Some(receiver) = receiver {
        let admissible = match &receiver.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::Object(object) => object.runtime_class.as_ref().is_none_or(|actual| {
                actual == &class.owned()
                    || (class == standard::TABLE && actual == &standard::TIMETABLE.owned())
            }),
            _ => false,
        };
        if !admissible {
            diagnostics.push(argument_error(
                "RM-TABULAR-SUBSCRIPT-RECEIVER",
                format!("expected a {} object", class.display_name()),
                0,
            ));
        }
    }
    if let Some(path) = request.arguments.get(1) {
        if !matches!(path.kind, ValueKindFact::Unknown | ValueKindFact::Struct(_)) {
            diagnostics.push(argument_error(
                "RM-TABULAR-SUBSCRIPT-PATH",
                "expected a standard subscript structure or structure array",
                1,
            ));
        }
    }
    let output = if assignment {
        // Indexing can replace variables, dictionary entries, and nested values;
        // retaining pre-assignment property facts would be unsound.
        receiver
            .and_then(|receiver| match &receiver.kind {
                ValueKindFact::Object(object) => object.runtime_class.as_ref().and_then(|actual| {
                    (actual == &class.owned()
                        || (class == standard::TABLE && actual == &standard::TIMETABLE.owned()))
                        .then(|| {
                            ValueFact::proven(
                                ValueKindFact::Object(ObjectFact {
                                    class: None,
                                    runtime_class: Some(actual.clone()),
                                    properties: BTreeMap::new(),
                                    properties_complete: false,
                                    handle_semantics: Some(false),
                                }),
                                ShapeFact::Scalar,
                                StorageFact::Opaque,
                            )
                        })
                }),
                _ => None,
            })
            .unwrap_or_else(|| ValueFact::unknown(DynamicReason::DynamicDispatch))
    } else {
        // A runtime substruct can select a table, a column, an element, or an
        // arbitrary nested value, including a resident value.
        ValueFact::unknown(DynamicReason::DynamicDispatch)
    };
    finish_fixed(entry, request, output, diagnostics)
}

pub(super) fn table_subsref(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    infer(request, entry, standard::TABLE, false)
}

pub(super) fn table_subsasgn(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    infer(request, entry, standard::TABLE, true)
}

pub(super) fn dictionary_subsref(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    infer(request, entry, standard::DICTIONARY, false)
}

pub(super) fn nominal_subsref(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    // Dotted paths can select getlabels, so retaining a nominal output fact
    // for a general standard-substruct path would be unsound.
    infer(request, entry, standard::NOMINAL, false)
}

fn nominal_read_diagnostics(
    request: &CallRequest,
    accepts_extra: bool,
) -> Vec<InferenceDiagnostic> {
    let mut diagnostics = Vec::new();
    if !(1..=(1 + usize::from(accepts_extra))).contains(&request.arguments.len()) {
        diagnostics.push(argument_error(
            "RM-NOMINAL-READ-ARITY",
            if accepts_extra {
                "expected a nominal array and at most one option"
            } else {
                "expected one nominal input"
            },
            0,
        ));
    }
    diagnostics.extend(nominal_receiver(request, 0));
    diagnostics
}

fn nominal_receiver(request: &CallRequest, position: usize) -> Option<InferenceDiagnostic> {
    request.arguments.get(position).and_then(|receiver| {
        let admissible = match &receiver.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::Object(object) => object
                .runtime_class
                .as_ref()
                .is_none_or(|class| class == &standard::NOMINAL.owned()),
            _ => false,
        };
        (!admissible).then(|| {
            argument_error(
                "RM-NOMINAL-READ-RECEIVER",
                "expected a nominal object",
                position,
            )
        })
    })
}

fn nominal_query(request: &CallRequest, position: usize) -> Option<InferenceDiagnostic> {
    request.arguments.get(position).and_then(|value| {
        (!matches!(
            &value.kind,
            ValueKindFact::Unknown
                | ValueKindFact::Character
                | ValueKindFact::String
                | ValueKindFact::Cell(_)
        ))
        .then(|| {
            argument_error(
                "RM-NOMINAL-LEVEL-LABELS",
                "expected text level labels",
                position,
            )
        })
    })
}

pub(super) fn nominal_getlabels(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let diagnostics = nominal_read_diagnostics(request, false);
    let output = ValueFact::proven(
        ValueKindFact::Cell(CellFact {
            element: Box::new(ValueFact::proven(
                ValueKindFact::Character,
                ShapeFact::from(vec![Some(1), None]),
                StorageFact::Dense,
            )),
            elements: Vec::new(),
            elements_complete: false,
        }),
        ShapeFact::from(vec![Some(1), None]),
        StorageFact::Dense,
    );
    finish_fixed(entry, request, output, diagnostics)
}

fn nominal_result(shape: ShapeFact) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(standard::NOMINAL.owned()),
            properties: BTreeMap::new(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        shape,
        StorageFact::Opaque,
    )
}

pub(super) fn nominal_getlevels(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let output = nominal_result(ShapeFact::from(vec![Some(1), None]));
    finish_fixed(
        entry,
        request,
        output,
        nominal_read_diagnostics(request, false),
    )
}

pub(super) fn nominal_droplevels(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let mut diagnostics = nominal_read_diagnostics(request, true);
    diagnostics.extend(nominal_query(request, 1));
    let shape = request
        .arguments
        .first()
        .map_or(ShapeFact::Unknown, |argument| argument.shape.clone());
    finish_fixed(entry, request, nominal_result(shape), diagnostics)
}

pub(super) fn nominal_addlevels(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    nominal_edit(request, entry, 2)
}

pub(super) fn nominal_mergelevels(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    nominal_edit(request, entry, 3)
}

pub(super) fn nominal_reorderlevels(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    nominal_edit(request, entry, 2)
}

pub(super) fn nominal_setlabels(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    nominal_edit(request, entry, 3)
}

fn nominal_edit(request: &CallRequest, entry: &BuiltinCatalogEntry, max: usize) -> CallInference {
    let mut diagnostics = Vec::new();
    if !(2..=max).contains(&request.arguments.len()) {
        diagnostics.push(argument_error(
            "RM-NOMINAL-READ-ARITY",
            "expected a nominal array and label arguments",
            0,
        ));
    }
    diagnostics.extend(nominal_receiver(request, 0));
    for position in 1..max {
        diagnostics.extend(nominal_query(request, position));
    }
    let shape = request
        .arguments
        .first()
        .map_or(ShapeFact::Unknown, |argument| argument.shape.clone());
    finish_fixed(entry, request, nominal_result(shape), diagnostics)
}

pub(super) fn nominal_islevel(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 2 {
        diagnostics.push(argument_error(
            "RM-NOMINAL-ISLEVEL-ARITY",
            "expected level labels and a nominal array",
            0,
        ));
    }
    diagnostics.extend(nominal_query(request, 0));
    diagnostics.extend(nominal_receiver(request, 1));
    let shape = request
        .arguments
        .first()
        .map_or(ShapeFact::Unknown, |argument| match argument.kind {
            ValueKindFact::String | ValueKindFact::Cell(_) => argument.shape.clone(),
            _ => ShapeFact::Unknown,
        });
    finish_fixed(
        entry,
        request,
        ValueFact::proven(ValueKindFact::Logical, shape, StorageFact::Dense),
        diagnostics,
    )
}

pub(super) fn nominal_levelcounts(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let mut diagnostics = nominal_read_diagnostics(request, true);
    if let Some(dimension) = request.arguments.get(1) {
        if !matches!(
            &dimension.kind,
            ValueKindFact::Unknown
                | ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Single | NumericClass::Double,
                    domain: NumericDomain::Real,
                })
        ) || dimension.shape.is_definitely_nonscalar()
        {
            diagnostics.push(argument_error(
                "RM-NOMINAL-LEVELCOUNTS-DIM",
                "dim must be a positive single or double integer",
                1,
            ));
        }
    }
    let output = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::Unknown,
        StorageFact::Dense,
    );
    finish_fixed(entry, request, output, diagnostics)
}

pub(super) fn nominal_isundefined(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let diagnostics = nominal_read_diagnostics(request, false);
    let shape = if diagnostics.is_empty() {
        request
            .arguments
            .first()
            .map_or(ShapeFact::Unknown, |source| source.shape.clone())
    } else {
        ShapeFact::Unknown
    };
    finish_fixed(
        entry,
        request,
        ValueFact::proven(ValueKindFact::Logical, shape, StorageFact::Dense),
        diagnostics,
    )
}

pub(super) fn dictionary_subsasgn(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    infer(request, entry, standard::DICTIONARY, true)
}

/// Categorical and nominal paren indexing: the receiver class is checked; the
/// result shape depends on the runtime subscript, so it stays unknown.
fn category_index(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    class: StaticClassIdentity,
    assignment: bool,
) -> CallInference {
    let expected_count = if assignment { 3 } else { 2 };
    let mut diagnostics = Vec::new();
    if request.arguments.len() != expected_count {
        diagnostics.push(argument_error(
            "RM-CATEGORICAL-SUBSCRIPT-ARITY",
            format!("expected {expected_count} inputs"),
            0,
        ));
    }
    if let Some(receiver) = request.arguments.first() {
        let admissible = match &receiver.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::Object(object) => object
                .runtime_class
                .as_ref()
                .is_none_or(|actual| actual == &class.owned()),
            _ => false,
        };
        if !admissible {
            diagnostics.push(argument_error(
                "RM-CATEGORICAL-SUBSCRIPT-RECEIVER",
                format!("expected a {} object", class.display_name()),
                0,
            ));
        }
    }
    if let Some(path) = request.arguments.get(1) {
        if !matches!(path.kind, ValueKindFact::Unknown | ValueKindFact::Struct(_)) {
            diagnostics.push(argument_error(
                "RM-TABULAR-SUBSCRIPT-PATH",
                "expected a standard subscript structure or structure array",
                1,
            ));
        }
    }
    // Paren reads and assignments keep the class of a receiver known to be
    // `class`; an unknown receiver gives no invented output fact.
    let known = request.arguments.first().is_some_and(|receiver| {
        matches!(&receiver.kind, ValueKindFact::Object(object)
            if object.runtime_class.as_ref() == Some(&class.owned()))
    });
    let output = if known {
        ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(class.owned()),
                properties: BTreeMap::new(),
                properties_complete: false,
                handle_semantics: Some(false),
            }),
            ShapeFact::Unknown,
            StorageFact::Opaque,
        )
    } else {
        ValueFact::unknown(DynamicReason::DynamicDispatch)
    };
    finish_fixed(entry, request, output, diagnostics)
}

pub(super) fn nominal_subsasgn(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    category_index(request, entry, standard::NOMINAL, true)
}

pub(super) fn categorical_subsref(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    category_index(request, entry, standard::CATEGORICAL, false)
}

pub(super) fn categorical_subsasgn(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    category_index(request, entry, standard::CATEGORICAL, true)
}

pub(super) fn categories(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1 {
        diagnostics.push(argument_error(
            "RM-CATEGORIES-ARITY",
            "expected one categorical array",
            0,
        ));
    }
    if let Some(receiver) = request.arguments.first() {
        let admissible = match &receiver.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::Object(object) => object
                .runtime_class
                .as_ref()
                .is_none_or(|class| class == &standard::CATEGORICAL.owned()),
            _ => false,
        };
        if !admissible {
            diagnostics.push(argument_error(
                "RM-CATEGORIES-RECEIVER",
                "expected a categorical array",
                0,
            ));
        }
    }
    let output = ValueFact::proven(
        ValueKindFact::Cell(CellFact {
            element: Box::new(ValueFact::proven(
                ValueKindFact::Character,
                ShapeFact::from(vec![Some(1), None]),
                StorageFact::Dense,
            )),
            elements: Vec::new(),
            elements_complete: false,
        }),
        ShapeFact::from(vec![None, Some(1)]),
        StorageFact::Dense,
    );
    finish_fixed(entry, request, output, diagnostics)
}
