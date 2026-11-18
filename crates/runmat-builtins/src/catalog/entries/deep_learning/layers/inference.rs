use super::schema::{
    valid_dropout_probability, DeepLearningDenseOperationDimension,
    DeepLearningLayerKind as LayerKind, DeepLearningLayerOption, DeepLearningNormalizationAxes,
};
use crate::{
    catalog::inference::{argument_error, finish_fixed},
    BuiltinCatalogEntry,
};
use runmat_types::{
    CallInference, CallRequest, CellFact, LiteralContext, LiteralValue, NumericClass,
    NumericDomain, NumericFact, ObjectFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};
use std::collections::{BTreeMap, BTreeSet};

fn number() -> ValueFact {
    ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
        class: NumericClass::Double,
        domain: NumericDomain::Real,
    }))
}

fn text() -> ValueFact {
    ValueFact::scalar(ValueKindFact::String)
}

fn character_row() -> ValueFact {
    // The empty character vector may have shape 0x0.
    ValueFact::proven(
        ValueKindFact::Character,
        ShapeFact::from(vec![None, None]),
        StorageFact::Dense,
    )
}

fn dropout_port_name(count: usize) -> ValueFact {
    let character = ValueFact::proven(
        ValueKindFact::Character,
        ShapeFact::from(vec![Some(1), Some(count)]),
        StorageFact::Dense,
    );
    ValueFact::scalar(ValueKindFact::Cell(CellFact {
        element: Box::new(character.clone()),
        elements: vec![character],
        elements_complete: true,
    }))
}

fn numeric_possible(value: &ValueFact, scalar: bool) -> bool {
    matches!(
        &value.kind,
        ValueKindFact::Unknown
            | ValueKindFact::Numeric(NumericFact {
                domain: NumericDomain::Real,
                ..
            })
    ) && (!scalar || value.shape.element_count().is_none_or(|n| n == 1))
}

fn invalid_dimension_literal(literal: &LiteralValue) -> bool {
    match literal {
        LiteralValue::Integer { text, .. } => text.parse::<i128>().is_ok_and(|value| {
            let magnitude = value.unsigned_abs();
            if magnitude == 0 || magnitude > u64::MAX as u128 || value < 0 {
                return true;
            }
            let significant_bits = u128::BITS - magnitude.leading_zeros();
            significant_bits > f64::MANTISSA_DIGITS
                && magnitude.trailing_zeros() < significant_bits - f64::MANTISSA_DIGITS
        }),
        LiteralValue::Real { text, .. } => text.parse::<f64>().is_ok_and(|value| {
            !value.is_finite() || value < 1.0 || value.fract() != 0.0 || value > usize::MAX as f64
        }),
        LiteralValue::Number(value) => {
            !value.is_finite() || *value < 1.0 || value.fract() != 0.0 || *value > usize::MAX as f64
        }
        LiteralValue::Vector(values) => {
            values.is_empty() || values.iter().any(invalid_dimension_literal)
        }
        _ => false,
    }
}

fn invalid_nonnegative_factor_literal(literal: &LiteralValue) -> bool {
    match literal {
        LiteralValue::Vector(values) => values.iter().any(invalid_nonnegative_factor_literal),
        LiteralValue::Matrix(rows) => rows
            .iter()
            .flatten()
            .any(invalid_nonnegative_factor_literal),
        _ => LiteralContext::numeric_from_literal(literal)
            .is_some_and(|value| !value.is_finite() || value < 0.0),
    }
}

fn invalid_input_extent_literal(literal: &LiteralValue) -> bool {
    match literal {
        LiteralValue::Vector(values) => {
            values.is_empty() || values.iter().any(invalid_input_extent_literal)
        }
        LiteralValue::Matrix(_) => true,
        _ if LiteralContext::numeric_from_literal(literal).is_some_and(f64::is_nan) => false,
        _ => invalid_dimension_literal(literal),
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry, kind: LayerKind) -> CallInference {
    let mut diagnostics = Vec::new();
    let required = kind.required_sizes();
    if request.arguments.len() < required {
        diagnostics.push(argument_error(
            "RM-DL-LAYER-ARITY",
            "missing required layer size",
            request.arguments.len(),
        ));
    }
    for index in 0..required.min(request.arguments.len()) {
        let scalar = !kind.is_input();
        let invalid_image_shape = kind == LayerKind::ImageInput
            && request.arguments[index]
                .shape
                .known_dims()
                .is_some_and(|dims| match dims.as_slice() {
                    [rows, columns] => {
                        rows.is_some_and(|n| n != 1) || columns.is_some_and(|n| !matches!(n, 2 | 3))
                    }
                    _ => true,
                });
        if !numeric_possible(&request.arguments[index], scalar)
            || invalid_image_shape
            || request.arguments[index].shape.element_count() == Some(0)
            || request
                .literals
                .literal_args
                .get(index)
                .is_some_and(|literal| {
                    if kind == LayerKind::ImageInput && matches!(literal, LiteralValue::Matrix(_)) {
                        true
                    } else if kind == LayerKind::Input {
                        invalid_input_extent_literal(literal)
                    } else {
                        invalid_dimension_literal(literal)
                    }
                })
        {
            diagnostics.push(argument_error(
                "RM-DL-LAYER-SIZE",
                if kind == LayerKind::ImageInput {
                    "image size must be a row of two or three positive integers"
                } else if kind == LayerKind::Input {
                    "input size must contain positive integers or NaN"
                } else {
                    "layer size must contain positive integers"
                },
                index,
            ));
        }
    }
    let mut options_start = Some(required);
    if kind == LayerKind::Input
        && !request.arguments.is_empty()
        && request.arguments.len().is_multiple_of(2)
    {
        options_start = Some(2);
        let format = &request.arguments[1];
        if !matches!(
            format.kind,
            ValueKindFact::Unknown | ValueKindFact::String | ValueKindFact::Character
        ) || request.literals.literal_string_at(1).is_some_and(|format| {
            super::schema::DeepLearningAxisLayout::parse(&format, format.chars().count()).is_err()
        }) {
            diagnostics.push(argument_error(
                "RM-DL-INPUT-FORMAT",
                "input format must use valid S, C, B, T, or U axis labels",
                1,
            ));
        }
    }
    if kind == LayerKind::Dropout && !request.arguments.len().is_multiple_of(2) {
        options_start = Some(1);
        if !numeric_possible(&request.arguments[0], true)
            || request
                .literals
                .numeric_at(0)
                .is_some_and(|value| !valid_dropout_probability(value))
        {
            diagnostics.push(argument_error(
                "RM-DL-DROPOUT-PROBABILITY",
                "probability must be a finite real scalar in [0, 1)",
                0,
            ));
        }
    }
    if matches!(kind, LayerKind::Elu)
        && request
            .arguments
            .first()
            .is_some_and(|arg| matches!(arg.kind, ValueKindFact::Unknown))
    {
        // A dynamic first input can be either alpha or the first option name.
        // Neither interpretation is proven at analysis time.
        options_start = None;
    } else if matches!(kind, LayerKind::Elu)
        && request.arguments.first().is_some_and(|arg| {
            matches!(arg.kind, ValueKindFact::Numeric(_)) && numeric_possible(arg, true)
        })
    {
        options_start = Some(1);
        if request
            .literals
            .numeric_at(0)
            .is_some_and(|n| !n.is_finite())
        {
            diagnostics.push(argument_error(
                "RM-DL-ELU-ALPHA",
                "alpha must be a finite numeric scalar",
                0,
            ));
        }
    }
    let mut positional_dimension = None;
    if matches!(kind, LayerKind::FullyConnected) {
        if let Some(dimension) = request.arguments.get(1) {
            let documented_text = request.literals.literal_string_at(1).is_some_and(|value| {
                DeepLearningDenseOperationDimension::from_name(&value).is_some()
            });
            if documented_text || matches!(dimension.kind, ValueKindFact::Numeric(_)) {
                options_start = Some(2);
                positional_dimension = Some(dimension.clone());
                if !documented_text
                    && (!numeric_possible(dimension, true)
                        || request
                            .literals
                            .literal_args
                            .get(1)
                            .is_some_and(invalid_dimension_literal))
                {
                    diagnostics.push(argument_error(
                        "RM-DL-LAYER-DIMENSION",
                        "operation dimension must be spatial-channel or a positive integer",
                        1,
                    ));
                }
            } else if matches!(dimension.kind, ValueKindFact::Unknown) {
                // Could be a dynamic option name or the positional dimension.
                options_start = None;
            }
        }
    }
    if let Some(start) = options_start {
        if request.arguments.len() >= start && !(request.arguments.len() - start).is_multiple_of(2)
        {
            diagnostics.push(argument_error(
                "RM-DL-LAYER-OPTIONS",
                "layer name-value options must be paired",
                request.arguments.len().saturating_sub(1),
            ));
        }
    }
    let mut supplied_options = BTreeMap::new();
    let mut seen_options = BTreeSet::new();
    if let Some(dimension) = positional_dimension {
        seen_options.insert(DeepLearningLayerOption::OperationDimension);
        supplied_options.insert("OperationDimension".into(), dimension);
    }
    for index in
        (options_start.unwrap_or(request.arguments.len())..request.arguments.len()).step_by(2)
    {
        let name = &request.arguments[index];
        if !matches!(
            name.kind,
            ValueKindFact::Unknown | ValueKindFact::String | ValueKindFact::Character
        ) {
            diagnostics.push(argument_error(
                "RM-DL-LAYER-OPTION-NAME",
                "option names must be text",
                index,
            ));
        }
        let known_option = request.literals.literal_string_at(index).and_then(|name| {
            let option = kind.option(&name);
            if option.is_none() {
                diagnostics.push(argument_error(
                    "RM-DL-LAYER-OPTION-UNKNOWN",
                    "option is not accepted by this layer constructor",
                    index,
                ));
            }
            option
        });
        if let Some(option) = known_option {
            if !seen_options.insert(option) {
                diagnostics.push(argument_error(
                    "RM-DL-LAYER-OPTION-DUPLICATE",
                    "layer option is specified more than once",
                    index,
                ));
            }
            if let Some(value) = request.arguments.get(index + 1) {
                supplied_options.insert(option.canonical_name().into(), value.clone());
                if let Some(gate_count) = kind
                    .recurrent_gate_count()
                    .filter(|_| option.is_recurrent_gate_factor())
                {
                    let scalar = value.shape.element_count() == Some(1);
                    let documented_row = value
                        .shape
                        .known_dims()
                        .is_some_and(|dims| dims.as_slice() == [Some(1), Some(gate_count)]);
                    if !numeric_possible(value, false)
                        || value.shape.element_count() == Some(0)
                        || (value.shape.element_count().is_some() && !scalar && !documented_row)
                        || request
                            .literals
                            .literal_args
                            .get(index + 1)
                            .is_some_and(invalid_nonnegative_factor_literal)
                    {
                        diagnostics.push(argument_error(
                            "RM-DL-LAYER-OPTION-VALUE",
                            "recurrent gate factor must contain finite nonnegative numeric values in a scalar or 1-by-4/1-by-8 row vector",
                            index + 1,
                        ));
                    }
                }
                if matches!(
                    option,
                    DeepLearningLayerOption::OutputMode
                        | DeepLearningLayerOption::NormalizationDimension
                        | DeepLearningLayerOption::StateActivationFunction
                        | DeepLearningLayerOption::GateActivationFunction
                ) && !matches!(
                    value.kind,
                    ValueKindFact::Unknown | ValueKindFact::String | ValueKindFact::Character
                ) {
                    diagnostics.push(argument_error(
                        "RM-DL-LAYER-OPTION-VALUE",
                        "option value must be one of the documented text choices",
                        index + 1,
                    ));
                }
                if let (Some(text), Some(choices)) = (
                    request.literals.literal_string_at(index + 1),
                    option.text_values_for(kind),
                ) {
                    if !choices
                        .iter()
                        .any(|choice| text.eq_ignore_ascii_case(choice))
                    {
                        diagnostics.push(argument_error(
                            "RM-DL-LAYER-OPTION-VALUE",
                            "option text is not accepted by this layer",
                            index + 1,
                        ));
                    }
                }
                if matches!(kind, LayerKind::LayerNormalization)
                    && matches!(option, DeepLearningLayerOption::OperationDimension)
                    && request
                        .literals
                        .literal_string_at(index + 1)
                        .is_some_and(|text| {
                            DeepLearningNormalizationAxes::from_name(&text).is_none()
                        })
                {
                    diagnostics.push(argument_error(
                        "RM-DL-LAYER-OPTION-VALUE",
                        "normalization axis is not accepted by this layer",
                        index + 1,
                    ));
                }
            }
        }
        if matches!(
            known_option,
            Some(DeepLearningLayerOption::Name | DeepLearningLayerOption::Description)
        ) {
            if let Some(value) = request.arguments.get(index + 1) {
                if !matches!(
                    value.kind,
                    ValueKindFact::Unknown | ValueKindFact::String | ValueKindFact::Character
                ) {
                    diagnostics.push(argument_error(
                        "RM-DL-LAYER-OPTION-VALUE",
                        "Name and Description must be text",
                        index + 1,
                    ));
                }
            }
        }
    }
    let mut properties = BTreeMap::from([
        ("Type".into(), text()),
        ("Name".into(), text()),
        ("Description".into(), text()),
    ]);
    match kind {
        LayerKind::FullyConnected => {
            properties.insert("OutputSize".into(), number());
        }
        LayerKind::Input
        | LayerKind::FeatureInput
        | LayerKind::SequenceInput
        | LayerKind::ImageInput => {
            let image_width = (kind == LayerKind::ImageInput)
                .then(|| request.arguments.first()?.shape.element_count())
                .flatten()
                .filter(|width| matches!(*width, 2 | 3));
            properties.insert(
                "InputSize".into(),
                ValueFact::proven(
                    ValueKindFact::Numeric(NumericFact {
                        class: NumericClass::Double,
                        domain: NumericDomain::Real,
                    }),
                    ShapeFact::from(vec![Some(1), image_width]),
                    StorageFact::Dense,
                ),
            );
            if kind == LayerKind::Input {
                properties.insert("InputFormat".into(), character_row());
            }
            if kind == LayerKind::ImageInput {
                properties.insert("OutputNames".into(), dropout_port_name("out".len()));
                properties.insert(
                    "InputNames".into(),
                    ValueFact::proven(
                        ValueKindFact::Cell(CellFact {
                            element: Box::new(ValueFact::unknown(
                                runmat_types::DynamicReason::Unspecified,
                            )),
                            elements: vec![],
                            elements_complete: true,
                        }),
                        ShapeFact::from(vec![Some(0), Some(0)]),
                        StorageFact::Opaque,
                    ),
                );
            }
        }
        LayerKind::Elu => {
            properties.insert("Alpha".into(), number());
        }
        LayerKind::Dropout => {
            properties.insert("Probability".into(), number());
            properties.insert("InputNames".into(), dropout_port_name("in".len()));
            properties.insert("OutputNames".into(), dropout_port_name("out".len()));
        }
        LayerKind::Lstm | LayerKind::Bilstm | LayerKind::Gru => {
            properties.insert("NumHiddenUnits".into(), number());
        }
        LayerKind::Convolution1D => {
            properties.insert("FilterSize".into(), number());
            properties.insert("NumFilters".into(), number());
        }
        _ => {}
    }
    properties.extend(supplied_options);
    if kind == LayerKind::ImageInput {
        if properties.get("Normalization").is_none_or(|value| {
            matches!(value.kind, ValueKindFact::Character | ValueKindFact::String)
        }) {
            properties.insert("Normalization".into(), character_row());
        }
        properties.insert("NormalizationDimension".into(), character_row());
        properties.insert(
            "SplitComplexInputs".into(),
            ValueFact::scalar(ValueKindFact::Logical),
        );
        for option in ["Mean", "StandardDeviation", "Min", "Max"] {
            properties.entry(option.into()).or_insert_with(|| {
                ValueFact::proven(
                    ValueKindFact::Numeric(NumericFact {
                        class: NumericClass::Double,
                        domain: NumericDomain::Real,
                    }),
                    ShapeFact::from(vec![Some(0), Some(0)]),
                    StorageFact::Dense,
                )
            });
        }
    }
    if matches!(
        kind,
        LayerKind::Input
            | LayerKind::ImageInput
            | LayerKind::Dropout
            | LayerKind::Gru
            | LayerKind::Softmax
    ) {
        properties.insert("Name".into(), character_row());
        properties.insert("NumInputs".into(), number());
        properties.insert("NumOutputs".into(), number());
    }
    let result = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(kind.class().owned()),
            properties,
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, result, diagnostics)
}

macro_rules! layer_inference {
    ($function:ident, $kind:ident) => {
        pub(super) fn $function(
            request: &CallRequest,
            entry: &BuiltinCatalogEntry,
        ) -> CallInference {
            infer(request, entry, LayerKind::$kind)
        }
    };
}

layer_inference!(fully_connected, FullyConnected);
layer_inference!(feature_input, FeatureInput);
layer_inference!(sequence_input, SequenceInput);
layer_inference!(image_input, ImageInput);
layer_inference!(input, Input);
layer_inference!(dropout, Dropout);
layer_inference!(relu, Relu);
layer_inference!(elu, Elu);
layer_inference!(softmax, Softmax);
layer_inference!(classification, ClassificationOutput);
layer_inference!(regression, RegressionOutput);
layer_inference!(layer_norm, LayerNormalization);
layer_inference!(global_pool, GlobalAveragePooling1D);
layer_inference!(lstm, Lstm);
layer_inference!(bilstm, Bilstm);
layer_inference!(gru, Gru);
layer_inference!(convolution, Convolution1D);
