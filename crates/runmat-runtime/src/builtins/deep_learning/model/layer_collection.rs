//! The network's single Layers property and its admitted copy-on-write slots.
use super::*;
use crate::builtins::deep_learning::arguments::DeepLearningObjectEdit as _;
use crate::context::RuntimeContext;
use crate::execution::object_array::{Class, ObjectArrayConstruction};
use runmat_value::ObjectArray;

pub(in crate::builtins::deep_learning) fn stored_layers<'a>(
    network: &'a ObjectInstance,
    function: &'static str,
) -> BuiltinResult<&'a [Value]> {
    let property = network
        .property(super::custom_layers::EXECUTION_LAYERS)
        .or_else(|| network.property("Layers"));
    match property {
        Some(Value::ObjectArray(array))
            if array.shape() == [array.len(), 1]
                && runmat_types::standard::is_layer_array_class(array.class_name()) =>
        {
            Ok(array.data())
        }
        // Legacy network and graph input, including the MAT property envelope.
        // Canonical network publication always uses a typed Layer column.
        Some(Value::Cell(cell)) if cell.shape == [cell.data().len(), 1] => Ok(cell.data()),
        _ => Err(deep_learning_error(
            function,
            format!("{function}: network requires a column Layers collection"),
        )),
    }
}

pub(in crate::builtins::deep_learning) fn layer_vector(
    runtime: Option<&RuntimeContext>,
    values: &[Value],
    function: &'static str,
) -> BuiltinResult<RootedValue> {
    layer_array(runtime, values, &[values.len(), 1], function)
}

pub(super) fn layer_row(
    runtime: Option<&RuntimeContext>,
    values: &[Value],
    function: &'static str,
) -> BuiltinResult<RootedValue> {
    layer_array(runtime, values, &[1, values.len()], function)
}

/// A column Layer array of `values`, all builtin layers; `class` names the
/// element class when `values` is empty (a 0-by-1 Layer array).
pub(in crate::builtins::deep_learning) fn layer_vector_of_class(
    runtime: Option<&RuntimeContext>,
    values: &[Value],
    class: runmat_types::StaticClassIdentity,
    function: &'static str,
) -> BuiltinResult<RootedValue> {
    if values.is_empty() {
        return layer_array_with_class(runtime, values, &[0, 1], class);
    }
    layer_vector(runtime, values, function)
}

fn layer_array(
    runtime: Option<&RuntimeContext>,
    values: &[Value],
    shape: &[usize; 2],
    function: &'static str,
) -> BuiltinResult<RootedValue> {
    let class =
        ObjectArray::common_builtin_layer_class(values.iter().map(Some)).ok_or_else(|| {
            deep_learning_error(
                function,
                format!("{function}: Layers must contain builtin layer objects"),
            )
        })?;
    layer_array_with_class(runtime, values, shape, class)
}

fn layer_array_with_class(
    runtime: Option<&RuntimeContext>,
    values: &[Value],
    shape: &[usize; 2],
    class: runmat_types::StaticClassIdentity,
) -> BuiltinResult<RootedValue> {
    let roots = match runtime {
        Some(runtime) => RootedValueLease::for_values_in_context(values, runtime)?,
        None => RootedValueLease::for_values(values.iter())
            .map_err(|error| error.into_runtime_error())?,
    };
    let mut output = ObjectArrayConstruction::new(
        runtime,
        Class::BuiltinFamily(runmat_value::BuiltinObjectArrayFamily::Layer, class),
        values.len(),
        shape,
        std::iter::empty(),
        false,
    )?;
    for value in values {
        output.push(value.clone())?;
    }
    let value = output.finish()?;
    drop(roots);
    Ok(value)
}

/// Staged edits may change the contents of a concrete layer, never its
/// identity, and never mutate an alias of the original network.
pub(in crate::builtins::deep_learning) trait LayerSlots {
    fn layers(&self) -> &[Value];

    fn edit_layer(
        &mut self,
        index: usize,
        edit: impl FnOnce(&mut ObjectInstance) -> BuiltinResult<()>,
    ) -> BuiltinResult<()>;
}

impl LayerSlots for [Value] {
    fn layers(&self) -> &[Value] {
        self
    }

    fn edit_layer(
        &mut self,
        index: usize,
        edit: impl FnOnce(&mut ObjectInstance) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        let Value::Object(layer) = &mut self[index] else {
            unreachable!("layer preflight admitted every object");
        };
        edit(layer)
    }
}

pub(in crate::builtins::deep_learning) struct EditedLayers {
    slots: ObjectArray,
    _roots: RootedValueLease,
}

impl EditedLayers {
    pub(in crate::builtins::deep_learning) fn copy(
        network: &ObjectInstance,
        runtime: Option<&RuntimeContext>,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        super::custom_layers::refuse_edit(network, function)?;
        let layers = stored_layers(network, function)?;
        let (slots, roots) = match network.property("Layers") {
            Some(Value::ObjectArray(array)) => {
                crate::execution::object_array::copy_source(array, runtime)?.into_value_and_lease()
            }
            Some(Value::Cell(_)) => layer_vector(runtime, layers, function)?.into_value_and_lease(),
            _ => unreachable!("stored_layers admitted the backing"),
        };
        let Value::ObjectArray(slots) = slots else {
            unreachable!("network edits always take ownership of typed slots")
        };
        Ok(Self {
            slots,
            _roots: roots,
        })
    }

    pub(in crate::builtins::deep_learning) fn publish(
        self,
        network: &mut ObjectInstance,
    ) -> BuiltinResult<()> {
        network.replace_dl_property("Layers", Value::ObjectArray(self.slots))?;
        Ok(())
    }
}

impl LayerSlots for EditedLayers {
    fn layers(&self) -> &[Value] {
        self.slots.data()
    }

    fn edit_layer(
        &mut self,
        index: usize,
        edit: impl FnOnce(&mut ObjectInstance) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        let Value::Object(source) = &self.slots.data()[index] else {
            unreachable!("layer preflight admitted every object");
        };
        let mut layer = source.clone();
        edit(&mut layer)?;
        self.slots
            .try_replace_linear_unique(index, Value::Object(layer))
            .map(drop)
            .map_err(|_| {
                deep_learning_error(
                    "Layers",
                    "edited layer changed class or lost its private slot",
                )
            })
    }
}
