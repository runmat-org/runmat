//! Scalar native-object target admission without consulting a runtime registry.

use runmat_types::{
    NumericDomain, ResidencyFact, StaticClassIdentity, StorageFact, ValueFact, ValueKindFact,
};

/// Reject only proven incompatibility with the allowed canonical handle
/// classes. Unknown class/handle semantics remain for runtime admission; this
/// predicate neither issues a graphics receiver nor licenses alias resolution.
pub(crate) fn known_invalid_scalar_object_handle(
    value: &ValueFact,
    allowed: &[StaticClassIdentity],
) -> bool {
    if value.shape.element_count().is_some_and(|count| count != 1)
        || matches!(
            value.residency,
            ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
        )
    {
        return true;
    }
    match &value.kind {
        ValueKindFact::Unknown => false,
        ValueKindFact::Object(object) => {
            object.handle_semantics == Some(false)
                || object.runtime_class.as_ref().is_some_and(|class| {
                    !allowed.iter().any(|allowed| {
                        class.is(*allowed)
                            || (*allowed == runmat_types::standard::AXES
                                && class.is(runmat_types::standard::UI_AXES))
                    })
                })
        }
        _ => true,
    }
}

/// A value that may be the optional leading axes target of a graphics call:
/// an axes or `uiaxes` object, a real host scalar numeric axes handle, or a
/// value whose kind is not known statically. Handle existence and class are
/// runtime facts; this only rejects proven incompatibility.
pub(crate) fn possible_axes_target(value: &ValueFact) -> bool {
    match &value.kind {
        ValueKindFact::Numeric(numeric) => {
            numeric.domain == NumericDomain::Real
                && value.storage != StorageFact::Sparse
                && value.shape.element_count().is_none_or(|count| count == 1)
                && !matches!(
                    value.residency,
                    ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
                )
        }
        ValueKindFact::Unknown | ValueKindFact::Object(_) => {
            !known_invalid_scalar_object_handle(value, &[runmat_types::standard::AXES])
        }
        _ => false,
    }
}

/// A value whose kind proves it cannot be a text control, so in a leading
/// position it can only be an axes target: an axes/`uiaxes` object or a real
/// host scalar numeric handle.
pub(crate) fn known_axes_target(value: &ValueFact) -> bool {
    matches!(
        value.kind,
        ValueKindFact::Numeric(_) | ValueKindFact::Object(_)
    ) && possible_axes_target(value)
}

/// Number of leading arguments that form an optional axes target for a
/// command whose own controls take at most `max_controls` arguments. More
/// arguments than that, or a leading argument that can only be a handle,
/// select the targeted form `f(ax, ...)`.
pub(crate) fn leading_axes_target_offset(arguments: &[ValueFact], max_controls: usize) -> usize {
    match arguments.first() {
        Some(first) if arguments.len() > max_controls || known_axes_target(first) => 1,
        _ => 0,
    }
}

/// Reports a leading object argument of an app constructor whose class is
/// known and is not a container MATLAB accepts as that constructor's parent.
pub(crate) fn app_parent_diagnostic(
    request: &runmat_types::CallRequest,
    constructor: &str,
) -> Option<runmat_types::InferenceDiagnostic> {
    let allowed = runmat_types::standard::app_parent_classes(constructor);
    let first = request.arguments.first()?;
    let invalid = !allowed.is_empty()
        && matches!(first.kind, ValueKindFact::Object(_))
        && known_invalid_scalar_object_handle(first, allowed);
    invalid.then(|| {
        let names: Vec<&str> = allowed
            .iter()
            .map(|class| class.display_name().rsplit('.').next().unwrap_or_default())
            .collect();
        let names = match names.split_last() {
            Some((last, rest)) if !rest.is_empty() => format!("{} or {last}", rest.join(", ")),
            _ => names.concat(),
        };
        super::argument_error(
            format!("RM-CATALOG-{}-PARENT", constructor.to_ascii_uppercase()),
            format!("parent must be a scalar {names} handle"),
            0,
        )
    })
}
