use super::*;
pub(super) fn infer(name: &'static str, r: &CallRequest, e: &BuiltinCatalogEntry) -> CallInference {
    let sig = &e.descriptor.signatures[0];
    let mut errors = Vec::new();
    if (name != "timezones" && r.arguments.is_empty()) || r.arguments.len() > sig.inputs.len() {
        errors.push(argument_error(
            "RM-CALENDAR-ARITY",
            "unexpected number of calendar inputs",
            0,
        ));
    }
    if name == "timezones" {
        if r.arguments.first().is_some_and(|v| {
            !matches!(
                v.kind,
                ValueKindFact::Unknown | ValueKindFact::String | ValueKindFact::Character
            )
        }) || r
            .literals
            .literal_string_at(0)
            .is_some_and(|s| !is_calendar_area(&s))
        {
            errors.push(argument_error(
                "RM-CALENDAR-AREA",
                "unknown time zone area",
                0,
            ));
        }
        let table = ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(standard::TABLE.owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(false),
            }),
            ShapeFact::Scalar,
            StorageFact::Opaque,
        );
        let version = ValueFact::proven(
            ValueKindFact::Character,
            ShapeFact::Unknown,
            StorageFact::Dense,
        );
        return finish_fixed_outputs(e, r, vec![table, version], errors);
    }
    if name == "week"
        && r.literals
            .literal_string_at(1)
            .is_some_and(|s| CalendarWeek::parse(&s).is_none())
    {
        errors.push(argument_error("RM-CALENDAR-WEEK", "unknown week type", 1));
    }
    let shape = if let Some(v) = r.arguments.first() {
        let valid = match &v.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::Character | ValueKindFact::String | ValueKindFact::Cell(_)
                if name == "between" =>
            {
                true
            }
            ValueKindFact::Object(o) => o.runtime_class.as_ref().is_none_or(|c| {
                c == &standard::DATETIME.owned()
                    || (name == "hms" && c == &standard::DURATION.owned())
            }),
            _ => false,
        };
        if !valid {
            errors.push(argument_error(
                "RM-CALENDAR-CLASS",
                if name == "hms" {
                    "expected datetime or duration"
                } else {
                    "expected datetime"
                },
                0,
            ))
        }
        v.shape.clone()
    } else {
        ShapeFact::Unknown
    };
    if matches!(name, "between" | "caldiff") {
        let mut result_shape = ShapeFact::Unknown;
        if name == "between" {
            if let Some(end) = r.arguments.get(1) {
                if !match &end.kind {
                    ValueKindFact::Unknown => true,
                    ValueKindFact::String | ValueKindFact::Character | ValueKindFact::Cell(_) => {
                        !matches!(
                            r.arguments[0].kind,
                            ValueKindFact::String
                                | ValueKindFact::Character
                                | ValueKindFact::Cell(_)
                        )
                    }
                    ValueKindFact::Object(o) => o
                        .runtime_class
                        .as_ref()
                        .is_none_or(|c| c == &standard::DATETIME.owned()),
                    _ => false,
                } {
                    errors.push(argument_error("RM-CALENDAR-CLASS", "expected datetime", 1));
                }
                if shape.element_count() == Some(1) {
                    result_shape = end.shape.clone();
                } else if end.shape.element_count() == Some(1) || end.shape == shape {
                    result_shape = shape;
                }
            } else if !r.arguments.is_empty() {
                errors.push(argument_error(
                    "RM-CALENDAR-ARITY",
                    "between requires two datetime inputs",
                    1,
                ));
            }
        }
        let output = ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(standard::CALENDAR_DURATION.owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(false),
            }),
            result_shape,
            StorageFact::Opaque,
        );
        return finish_fixed_outputs(e, r, vec![output], errors);
    }
    let storage = match shape.element_count() {
        Some(1) => StorageFact::Scalar,
        Some(_) => StorageFact::Dense,
        None => StorageFact::Unknown,
    };
    let outputs = (0..sig.outputs.len())
        .map(|i| {
            if matches!(name, "timeofday" | "tzoffset") {
                ValueFact::proven(
                    ValueKindFact::Object(ObjectFact {
                        class: None,
                        runtime_class: Some(if i == 0 || name == "tzoffset" {
                            standard::DURATION.owned()
                        } else {
                            standard::DATETIME.owned()
                        }),
                        properties: Default::default(),
                        properties_complete: false,
                        handle_semantics: Some(false),
                    }),
                    shape.clone(),
                    StorageFact::Opaque,
                )
            } else {
                ValueFact::proven(
                    if matches!(name, "isweekend" | "isdst") {
                        ValueKindFact::Logical
                    } else {
                        ValueKindFact::Numeric(NumericFact {
                            class: NumericClass::Double,
                            domain: NumericDomain::Real,
                        })
                    },
                    shape.clone(),
                    storage.clone(),
                )
            }
        })
        .collect();
    finish_fixed_outputs(e, r, outputs, errors)
}
