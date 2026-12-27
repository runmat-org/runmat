use crate::{
    catalog::inference::{argument_error, finish_fixed},
    BuiltinCatalogEntry,
};
use runmat_types::{
    standard, CallInference, CallRequest, CellFact, NumericClass, NumericDomain, NumericFact,
    ObjectFact, ShapeFact, StaticClassIdentity, StorageFact, ValueFact, ValueKindFact,
};
use std::collections::BTreeMap;

use standard::LAYER_GRAPH;
const NETWORK_ANALYSIS: StaticClassIdentity = StaticClassIdentity::new("nnet.cnn.NetworkAnalysis");

fn layer_count(value: &ValueFact) -> Result<Option<usize>, ()> {
    match &value.kind {
        ValueKindFact::Unknown => Ok(None),
        ValueKindFact::Object(object)
            if object
                .runtime_class
                .as_ref()
                .is_none_or(standard::is_layer_array_class)
                && !value.shape.known_dims().is_some_and(|dims| {
                    !matches!(
                        dims.as_slice(),
                        [Some(1), _] | [_, Some(1)] | [None, _] | [_, None]
                    )
                }) =>
        {
            Ok(value.shape.element_count())
        }
        ValueKindFact::Cell(cell) if cell_layers_possible(cell) => Ok(value.shape.element_count()),
        ValueKindFact::Cell(_) => Err(()),
        _ => Err(()),
    }
}

fn network_source(value: &ValueFact) -> Option<&ObjectFact> {
    if let ValueKindFact::Object(object) = &value.kind {
        let class = object.runtime_class.as_ref()?;
        return [
            LAYER_GRAPH,
            standard::DL_NETWORK,
            standard::SERIES_NETWORK,
            standard::DAG_NETWORK,
        ]
        .iter()
        .any(|kind| class.is(*kind))
        .then_some(object);
    }
    None
}

fn analysis_count(value: &ValueFact) -> Result<Option<usize>, ()> {
    if let Some(object) = network_source(value) {
        return match object.properties.get("Layers") {
            Some(layers) => layer_count(layers),
            None if object.properties_complete => Err(()),
            None => Ok(None),
        };
    }
    layer_count(value)
}

fn cell_layers_possible(cell: &CellFact) -> bool {
    fn possible(kind: &ValueKindFact) -> bool {
        matches!(kind, ValueKindFact::Unknown | ValueKindFact::Object(_))
    }
    possible(&cell.element.kind) && cell.elements.iter().all(|element| possible(&element.kind))
}

fn column(count: Option<usize>) -> ShapeFact {
    ShapeFact::from(vec![count, Some(1)])
}

fn text_column(count: Option<usize>) -> ValueFact {
    ValueFact::proven(ValueKindFact::String, column(count), StorageFact::Dense)
}

fn layer_column(source: Option<&ValueFact>, count: Option<usize>) -> ValueFact {
    let class = match source.map(|value| &value.kind) {
        _ if count == Some(0) => Some(standard::LAYER_CLASS.owned()),
        Some(ValueKindFact::Object(object)) => object
            .runtime_class
            .as_ref()
            .filter(|class| standard::is_layer_array_class(class))
            .cloned(),
        _ => None,
    };
    typed_layer_column(class, count)
}

fn typed_layer_column(
    class: Option<runmat_types::ClassIdentity>,
    count: Option<usize>,
) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: class,
            properties: BTreeMap::new(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        column(count),
        StorageFact::Opaque,
    )
}

fn connections_table(source: Option<&ObjectFact>) -> ValueFact {
    if let Some(table) = source.and_then(|object| object.properties.get("Connections")) {
        if matches!(&table.kind, ValueKindFact::Object(object)
            if object.runtime_class.as_ref().is_some_and(|class| class.is(standard::TABLE)))
        {
            return table.clone();
        }
    }
    let mut table = object(standard::TABLE, BTreeMap::new());
    if let ValueKindFact::Object(fact) = &mut table.kind {
        fact.properties_complete = false;
    }
    table
}

fn object(class: StaticClassIdentity, properties: BTreeMap<String, ValueFact>) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(class.owned()),
            properties,
            properties_complete: true,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    )
}

pub(super) fn layer_graph(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() > 1 {
        diagnostics.push(argument_error(
            "RM-DL-LAYERGRAPH-ARITY",
            "layerGraph accepts zero inputs or one layer collection",
            1,
        ));
    }
    let count = request.arguments.first().map_or(Some(0), |value| {
        analysis_count(value).unwrap_or_else(|_| {
            diagnostics.push(argument_error(
                "RM-DL-LAYERGRAPH-LAYERS",
                "expected a network or Layer vector",
                0,
            ));
            None
        })
    });
    let source = request.arguments.first().and_then(network_source);
    let properties = BTreeMap::from([
        (
            "Layers".into(),
            layer_column(
                match source {
                    Some(object) => object.properties.get("Layers"),
                    None => request.arguments.first(),
                },
                count,
            ),
        ),
        ("LayerNames".into(), text_column(count)),
        ("Connections".into(), connections_table(source)),
    ]);
    finish_fixed(entry, request, object(LAYER_GRAPH, properties), diagnostics)
}

pub(super) fn replace_layer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 3 {
        diagnostics.push(argument_error(
            "RM-DL-REPLACELAYER-ARITY",
            "replaceLayer expects a layer graph, a layer name and replacement layers",
            request.arguments.len().saturating_sub(1),
        ));
    }
    finish_fixed(
        entry,
        request,
        object(LAYER_GRAPH, BTreeMap::new()),
        diagnostics,
    )
}

/// assembleNetwork returns a SeriesNetwork for a Layer array and a
/// DAGNetwork for a LayerGraph; the class follows the runtime input.
pub(super) fn assemble_network(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1 {
        diagnostics.push(argument_error(
            "RM-DL-ASSEMBLENETWORK-ARITY",
            "assembleNetwork expects one Layer array or LayerGraph",
            request.arguments.len().saturating_sub(1),
        ));
    }
    finish_fixed(
        entry,
        request,
        ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue),
        diagnostics,
    )
}

/// findPlaceholderLayers returns a Layer array and, on request, an index
/// vector; both depend on the runtime layers.
pub(super) fn find_placeholder_layers(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1 {
        diagnostics.push(argument_error(
            "RM-DL-FINDPLACEHOLDERLAYERS-ARITY",
            "findPlaceholderLayers expects one Layer array, LayerGraph or dlnetwork",
            request.arguments.len().saturating_sub(1),
        ));
    }
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![
            typed_layer_column(Some(standard::ONNX_PLACEHOLDER_LAYER_CLASS.owned()), None),
            ValueFact::proven(
                ValueKindFact::Numeric(runmat_types::NumericFact {
                    class: runmat_types::NumericClass::Double,
                    domain: runmat_types::NumericDomain::Real,
                }),
                column(None),
                StorageFact::Dense,
            ),
        ],
        diagnostics,
    )
}

/// addLayers and connectLayers return a graph of the input's class: a
/// LayerGraph, or an uninitialized dlnetwork.
pub(super) fn edit_graph(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_positional(
        entry,
        request,
        ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue),
    )
}

pub(super) fn analyze_network(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1 {
        diagnostics.push(argument_error(
            "RM-DL-ANALYZENETWORK-ARITY",
            "analyzeNetwork expects exactly one graph or layer collection",
            request.arguments.len().saturating_sub(1),
        ));
    }
    let count = request.arguments.first().and_then(|value| {
        analysis_count(value).unwrap_or_else(|_| {
            diagnostics.push(argument_error(
                "RM-DL-ANALYZENETWORK-LAYERS",
                "expected a layer graph, network, or Layer vector",
                0,
            ));
            None
        })
    });
    let properties = BTreeMap::from([
        (
            "NumLayers".into(),
            ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            })),
        ),
        ("LayerNames".into(), text_column(count)),
        (
            "Diagnostics".into(),
            ValueFact::scalar(ValueKindFact::String),
        ),
    ]);
    finish_fixed(
        entry,
        request,
        object(NETWORK_ANALYSIS, properties),
        diagnostics,
    )
}
