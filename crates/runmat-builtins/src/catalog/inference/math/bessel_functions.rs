//! Conservative facts for the Bessel family: a real Z may cross the complex branch cut.

use crate::catalog::inference::{argument_error, finish_fixed, numeric_kind};
use crate::{BesselControl, BesselFamily, BuiltinCatalogEntry};
use runmat_types::{
    CallInference, CallRequest, DynamicReason, NumericClass, NumericDomain, ResidencyFact,
    ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

pub(in crate::catalog::inference) fn infer(
    family: BesselFamily,
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let mut diagnostics = Vec::new();
    let code = |suffix: &str| {
        format!(
            "RM-CATALOG-{}-{suffix}",
            entry.identity.name.to_ascii_uppercase()
        )
    };
    let Some(form) = family.select(request.arguments.len()) else {
        diagnostics.push(argument_error(
            code("ARITY"),
            family.arity_message(),
            request.arguments.len().min(2),
        ));
        return finish_fixed(entry, request, unknown(), diagnostics);
    };
    let order = &request.arguments[0];
    let argument = &request.arguments[form.argument];
    let order_class = input_class(order, false, 0, family, &mut diagnostics);
    let argument_class = input_class(argument, true, form.argument, family, &mut diagnostics);
    for (position, control, label) in [
        (form.kind, BesselControl::Kind, "KIND"),
        (form.scale, BesselControl::Scale, "SCALE"),
    ] {
        let Some(index) = position else { continue };
        let option = &request.arguments[index];
        let valid_type = matches!(&option.kind, ValueKindFact::Unknown)
            || matches!(&option.kind, ValueKindFact::Numeric(n) if n.domain == NumericDomain::Real && matches!(n.class, NumericClass::Single | NumericClass::Double));
        if !valid_type
            || option.shape.is_definitely_nonscalar()
            || matches!(option.storage, StorageFact::Sparse)
            || matches!(option.residency, ResidencyFact::Device { .. })
            || request
                .literals
                .numeric_at(index)
                .is_some_and(|value| !control.accepts(value))
        {
            diagnostics.push(argument_error(code(label), control.requirement(), index));
        }
    }

    let shape = if order.is_scalar() {
        argument.shape.clone()
    } else if argument.is_scalar() || order.shape.is_proven_equivalent(&argument.shape) {
        order.shape.clone()
    } else if order.shape.element_count().is_none() || argument.shape.element_count().is_none() {
        ShapeFact::Unknown
    } else {
        diagnostics.push(argument_error(
            code("SIZE"),
            "nu and Z must be equal-size or one must be scalar",
            form.argument,
        ));
        ShapeFact::Unknown
    };

    let Some((order_class, argument_class)) = order_class.zip(argument_class) else {
        return finish_fixed(entry, request, unknown_with_shape(shape), diagnostics);
    };
    let class = if order_class == NumericClass::Single || argument_class == NumericClass::Single {
        NumericClass::Single
    } else {
        NumericClass::Double
    };
    let mut output = unknown_with_shape(shape);
    let z = request.literals.numeric_at(form.argument);
    let nu = request.literals.numeric_at(0);
    let complex = if family == BesselFamily::H
        || matches!(&argument.kind, ValueKindFact::Numeric(n) if n.domain == NumericDomain::Complex)
    {
        Some(true)
    } else if z.is_some_and(|value| value >= 0.0) {
        Some(false)
    } else if matches!(family, BesselFamily::Y | BesselFamily::K) {
        z.map(|value| value < 0.0)
    } else if nu.is_some_and(|value| value.fract() == 0.0) {
        Some(false)
    } else {
        nu.zip(z)
            .map(|(order, argument)| family.complex_for_real(order, argument))
    };
    // An unknown argument can cross a branch cut. Avoid promising a real result.
    if let Some(complex) = complex {
        output.kind = numeric_kind(
            class,
            if complex {
                NumericDomain::Complex
            } else {
                NumericDomain::Real
            },
        );
    }
    output.storage = if output.is_scalar() {
        StorageFact::Scalar
    } else {
        StorageFact::Dense
    };
    output.residency = ResidencyFact::Host;
    crate::catalog::inference::support::facts::materialize(&mut output);
    finish_fixed(entry, request, output, diagnostics)
}

fn input_class(
    input: &ValueFact,
    complex_allowed: bool,
    index: usize,
    family: BesselFamily,
    diagnostics: &mut Vec<runmat_types::InferenceDiagnostic>,
) -> Option<NumericClass> {
    if matches!(&input.kind, ValueKindFact::Unknown) {
        return None;
    }
    if let ValueKindFact::Numeric(numeric) = &input.kind {
        if matches!(numeric.class, NumericClass::Single | NumericClass::Double)
            && (complex_allowed || numeric.domain == NumericDomain::Real)
            && !matches!(input.storage, StorageFact::Sparse)
            && !matches!(input.residency, ResidencyFact::Device { .. })
        {
            return Some(numeric.class);
        }
    }
    diagnostics.push(argument_error(
        format!(
            "RM-CATALOG-{}-INPUT",
            family.entry().identity.name.to_ascii_uppercase()
        ),
        if complex_allowed {
            "Z must be host dense real or complex single/double"
        } else {
            "nu must be host dense real single/double"
        },
        index,
    ));
    None
}

fn unknown() -> ValueFact {
    ValueFact::unknown(DynamicReason::RuntimeValue)
}

fn unknown_with_shape(shape: ShapeFact) -> ValueFact {
    let mut result = unknown();
    result.shape = shape;
    result
}
