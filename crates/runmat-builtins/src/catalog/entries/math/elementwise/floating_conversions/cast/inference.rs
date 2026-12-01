use super::*;

pub(super) fn class_fact(class: &str, domain: NumericDomain, source: &ValueFact) -> ValueFact {
    let kind = match class {
        "logical" => ValueKindFact::Logical,
        "char" => ValueKindFact::Character,
        "half" => return intrinsic_half_fact(source.shape.clone()),
        other => match ClassIdentity::new(other.to_owned())
            .ok()
            .as_ref()
            .and_then(NumericClass::from_class_identity)
        {
            Some(class) => ValueKindFact::Numeric(NumericFact { class, domain }),
            None => return ValueFact::unknown(DynamicReason::Unspecified),
        },
    };
    let mut output = source.clone();
    output.kind = kind;
    output
}

pub(super) fn source_domain(fact: &ValueFact) -> NumericDomain {
    match fact.kind {
        ValueKindFact::Numeric(NumericFact { domain, .. }) => domain,
        _ => NumericDomain::Real,
    }
}

pub(super) fn admitted(fact: &ValueFact) -> bool {
    matches!(
        fact.kind,
        ValueKindFact::Numeric(_)
            | ValueKindFact::Logical
            | ValueKindFact::Character
            | ValueKindFact::Unknown
            | ValueKindFact::Distributed(_)
    ) || is_intrinsic_half(fact)
}

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let unknown = || ValueFact::unknown(DynamicReason::Unspecified);
    let output = match request.arguments.as_slice() {
        [source, _] => {
            if !admitted(source) {
                diagnostics.push(argument_error(
                    "RM.CAST.INVALID_INPUT",
                    "A must be numeric, logical, char or half",
                    0,
                ));
            }
            match request.literals.literal_args.get(1).and_then(literal_text) {
                Some(text) if TARGET_CLASSES.contains(&text.as_str()) => {
                    if matches!(
                        source.kind,
                        ValueKindFact::Distributed(_) | ValueKindFact::Unknown
                    ) {
                        unknown()
                    } else {
                        class_fact(&text, source_domain(source), source)
                    }
                }
                Some(_) => {
                    diagnostics.push(argument_error(
                        "RM.CAST.UNSUPPORTED_CLASS",
                        "newtype must be a supported lowercase class name",
                        1,
                    ));
                    unknown()
                }
                None => unknown(),
            }
        }
        [source, _, prototype] => {
            if !admitted(source) {
                diagnostics.push(argument_error(
                    "RM.CAST.INVALID_INPUT",
                    "A must be numeric, logical, char or half",
                    0,
                ));
            }
            if !admitted(prototype) {
                diagnostics.push(argument_error(
                    "RM.CAST.INVALID_PROTOTYPE",
                    "p must be numeric, logical, char or half",
                    2,
                ));
            }
            let class = match &prototype.kind {
                ValueKindFact::Numeric(fact) => Some(fact.class.class_name()),
                ValueKindFact::Logical => Some("logical"),
                ValueKindFact::Character => Some("char"),
                _ if is_intrinsic_half(prototype) => Some(standard::HALF.display_name()),
                _ => None,
            };
            match class {
                Some(class)
                    if !matches!(
                        source.kind,
                        ValueKindFact::Distributed(_) | ValueKindFact::Unknown
                    ) && !matches!(prototype.residency, ResidencyFact::Unknown) =>
                {
                    let domain = if source_domain(source) == NumericDomain::Complex
                        || source_domain(prototype) == NumericDomain::Complex
                    {
                        NumericDomain::Complex
                    } else {
                        NumericDomain::Real
                    };
                    let mut output = class_fact(class, domain, source);
                    if class != "half" {
                        output.residency = prototype.residency.clone();
                        output.storage = match (prototype.storage, source.storage) {
                            (StorageFact::Sparse, _) => StorageFact::Sparse,
                            (_, StorageFact::Sparse) => StorageFact::Dense,
                            (_, storage) => storage,
                        };
                    }
                    output
                }
                _ => unknown(),
            }
        }
        _ => {
            diagnostics.push(argument_error(
                "RM.CAST.INVALID_ARGUMENT",
                "expected cast(A, newtype) or cast(A, \"like\", p)",
                0,
            ));
            unknown()
        }
    };
    finish_fixed(entry, request, output, diagnostics)
}

const TARGET_CLASSES: &[&str] = &[
    "double", "single", "half", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
    "uint64", "logical", "char",
];
