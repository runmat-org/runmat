//! Validate compatible row batches and publish columns through the table object owner.
//!
//! The reader may discard observations after validation. Schema and chosen
//! table metadata are independent of the retained observation window.
use super::*;
use crate::builtins::common::shape::value_dimensions_borrowed;
use crate::context::{
    host_allocation::{CapturedHostAllocation, HostAllocationError, HostControlVec},
    RuntimeContext,
};
use crate::execution::RootedValue;

#[cfg(test)]
mod tests;

const APPEND_METADATA: &[&str] = &[
    DIMENSION_NAMES,
    DESCRIPTION,
    USER_DATA,
    VARIABLE_UNITS,
    VARIABLE_DESCRIPTIONS,
];

#[derive(PartialEq, Eq)]
struct NativeRows {
    class: String,
    complex: bool,
    trailing: Vec<usize>,
}

impl NativeRows {
    fn read(value: &Value) -> BuiltinResult<(Self, usize)> {
        if !matches!(
            value,
            Value::Num(_)
                | Value::Int(_)
                | Value::Tensor(_)
                | Value::Complex(_, _)
                | Value::ComplexTensor(_)
                | Value::Bool(_)
                | Value::LogicalArray(_)
                | Value::CharArray(_)
                | Value::String(_)
                | Value::StringArray(_)
                | Value::Cell(_)
        ) || crate::dispatcher::value_contains_gpu(value)
        {
            return Err(invalid_variable(
                "row append requires compatible native host arrays",
            ));
        }
        let dimensions = value_dimensions_borrowed(value)?;
        let shape = dimensions.as_slice();
        let mut trailing = shape.get(1..).unwrap_or_default().to_vec();
        while trailing.len() > 1 && trailing.last() == Some(&1) {
            trailing.pop();
        }
        if trailing.is_empty() {
            trailing.push(1);
        }
        Ok((
            Self {
                class: crate::builtins::introspection::class_identity::class_name_view(value)
                    .to_owned(),
                complex: matches!(value, Value::Complex(..) | Value::ComplexTensor(_)),
                trailing,
            },
            shape.first().copied().unwrap_or(1),
        ))
    }
}

#[derive(PartialEq, Eq)]
enum ColumnRows {
    Native(NativeRows),
    Temporal {
        class: runmat_types::ClassIdentity,
        format: runmat_value::StringElement,
        zone: Option<String>,
        components: Vec<NativeRows>,
    },
}

impl ColumnRows {
    fn read(value: &Value) -> BuiltinResult<(Self, usize)> {
        let (Value::Object(object), Some(fields)) = (value, temporal_row_fields(value)) else {
            return NativeRows::read(value).map(|(schema, rows)| (Self::Native(schema), rows));
        };
        let zoned = runmat_value::zoned_datetime::ZonedArray::from_object(object)
            .map_err(invalid_variable)?;
        let (fields, zone) = if let Some(array) = zoned {
            (super::rows::ZONED_ROW_FIELDS, Some(array.zone().to_owned()))
        } else {
            (fields, None)
        };
        if object.selected_class().is_some()
            || object.has_native_payload()
            || object.property_count() != fields.len() + 1 + usize::from(zone.is_some())
        {
            return Err(invalid_variable(
                "row append has no compatible owner for this temporal backing",
            ));
        }
        let Some(Value::String(format)) = object.property("Format") else {
            return Err(invalid_variable("temporal row format is missing"));
        };
        if format.as_str().is_none() {
            return Err(invalid_variable("temporal row format cannot be missing"));
        }
        let values: Vec<_> = fields
            .iter()
            .map(|field| {
                let component = object
                    .property(field)
                    .ok_or_else(|| invalid_variable("temporal row component is missing"))?;
                if zone.is_none() && !matches!(component, Value::Num(_))
                    && !matches!(component, Value::Tensor(value) if value.numeric_dtype() == NumericDType::F64)
                {
                    return Err(invalid_variable("temporal row component requires canonical real double storage"));
                }
                NativeRows::read(component)
            })
            .collect::<BuiltinResult<_>>()?;
        let (first, rows) = values
            .first()
            .ok_or_else(|| invalid_variable("temporal row layout has no components"))?;
        // Within one temporal value only geometry is shared: zoned instants
        // have Int64 seconds and UInt32 nanos. ZonedArray validates both
        // canonical classes above; keep each component's schema when
        // comparing separate batches below.
        if values
            .iter()
            .any(|(component, count)| component.trailing != first.trailing || count != rows)
        {
            return Err(invalid_variable("temporal row components disagree"));
        }
        let rows = *rows;
        Ok((
            Self::Temporal {
                class: object.class_name().clone(),
                format: format.clone(),
                zone,
                components: values.into_iter().map(|(shape, _)| shape).collect(),
            },
            rows,
        ))
    }

    /// Inputs are the original, already-measured retained fragments. This
    /// stage pays for new backing only; callers still own input admission.
    fn finish(
        &self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        values: Vec<Value>,
    ) -> BuiltinResult<Value> {
        check_liveness(runtime, allocation)?;
        let value = match self {
            Self::Native(_) => concatenate_native(runtime, allocation, values)?,
            Self::Temporal {
                class,
                format,
                zone,
                ..
            } => {
                let first = values
                    .first()
                    .ok_or_else(|| invalid_variable("missing temporal row batch"))?;
                let fields = if zone.is_some() {
                    super::rows::ZONED_ROW_FIELDS
                } else {
                    temporal_row_fields(first)
                        .ok_or_else(|| invalid_variable("missing temporal row layout"))?
                };
                let owner = allocation.control_owner();
                let mut components = HostControlVec::with_capacity(
                    fields.len() + 1 + usize::from(zone.is_some()),
                    owner.as_ref(),
                )
                .map_err(|cause| allocation_error(runtime, cause))?;
                for &field in fields {
                    let inputs = values.iter().map(|value| match value {
                        Value::Object(object) => object
                            .property(field)
                            .cloned()
                            .ok_or_else(|| invalid_variable("missing temporal row payload")),
                        _ => Err(invalid_variable("invalid temporal row batch")),
                    });
                    let output = if let Some(owner) = &owner {
                        let mut operands = HostControlVec::with_capacity(values.len(), Some(owner))
                            .map_err(|cause| allocation_error(runtime, cause))?;
                        for input in inputs {
                            check_liveness(runtime, allocation)?;
                            operands
                                .try_push(input?)
                                .map_err(|_| invalid_variable("temporal row extent changed"))?;
                        }
                        crate::builtins::array::shape::cat::concatenate_captured_columns(
                            runtime, allocation, &operands,
                        )?
                    } else {
                        crate::builtins::array::shape::vertcat::concatenate_host_values(
                            inputs.collect::<BuiltinResult<Vec<_>>>()?,
                        )?
                    };
                    push_component(runtime, allocation, &mut components, field, output)?;
                }
                let format = if allocation.is_managed()
                    && format.capacity() != 0
                    && !format.has_retained_claim()
                {
                    measured_text(
                        runtime,
                        allocation,
                        format
                            .as_str()
                            .ok_or_else(|| invalid_variable("missing temporal row format"))?,
                    )?
                } else {
                    Value::String(format.clone())
                };
                push_component(runtime, allocation, &mut components, "Format", format)?;
                if let Some(zone) = zone {
                    runmat_value::zoned_datetime::ZonedArray::from_fields(
                        components[0].1.value(),
                        components[1].1.value(),
                        zone,
                    )
                    .map_err(invalid_variable)?;
                    push_component(
                        runtime,
                        allocation,
                        &mut components,
                        runmat_types::standard::DATETIME_TIME_ZONE_PROPERTY,
                        measured_text(runtime, allocation, zone)?,
                    )?;
                }
                let output =
                    crate::execution::object::construct_object_with_metadata_in_captured_context(
                        runtime,
                        allocation,
                        class.display_name(),
                        components
                            .iter()
                            .map(|(name, value)| (*name, value.value())),
                        None,
                        None,
                    )?;
                output.into_value_and_lease().0
            }
        };
        check_liveness(runtime, allocation)?;
        Ok(value)
    }
}

fn concatenate_native(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    values: Vec<Value>,
) -> BuiltinResult<Value> {
    if allocation.is_managed() {
        crate::builtins::array::shape::cat::concatenate_captured_columns(
            runtime, allocation, &values,
        )
    } else {
        crate::builtins::array::shape::vertcat::concatenate_host_values(values)
    }
}

fn measured_text(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    text: &str,
) -> BuiltinResult<Value> {
    crate::call::argument_text::copy_parts_captured(&[text], runtime, allocation).map(Value::string)
}

fn push_component(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    fields: &mut HostControlVec<(&'static str, RootedValue)>,
    name: &'static str,
    value: Value,
) -> BuiltinResult<()> {
    let value = RootedValue::in_captured_context(value, runtime, allocation)?;
    fields
        .try_push((name, value))
        .map_err(|_| invalid_variable("temporal row field extent changed"))
}

pub(in crate::builtins::table) struct ArrayRowAppend(ArrayAppendLayout);

#[allow(clippy::large_enum_variant)]
enum ArrayAppendLayout {
    Array(ColumnRows),
    Categorical(CategoricalRowAppend),
}

impl ArrayRowAppend {
    pub(in crate::builtins::table) fn new(
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        value: &Value,
    ) -> BuiltinResult<Self> {
        let layout = match value {
            Value::Object(object) if object.is_class(CATEGORICAL_CLASS) => {
                ArrayAppendLayout::Categorical(CategoricalRowAppend::new(
                    runtime, allocation, object,
                )?)
            }
            value => {
                check(runtime, allocation)?;
                ArrayAppendLayout::Array(ColumnRows::read(value)?.0)
            }
        };
        Ok(Self(layout))
    }

    pub(in crate::builtins::table) async fn observe(
        &mut self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        value: &Value,
    ) -> BuiltinResult<usize> {
        check_liveness(runtime, allocation)?;
        let rows = match (&mut self.0, value) {
            (ArrayAppendLayout::Array(schema), value) => {
                check(runtime, allocation)?;
                let (actual, rows) = ColumnRows::read(value)?;
                if actual != *schema {
                    return Err(invalid_variable(
                        "row batches changed class, complexity, format or shape",
                    ));
                }
                rows
            }
            (ArrayAppendLayout::Categorical(schema), Value::Object(object)) => {
                schema.observe(runtime, object).await?
            }
            (ArrayAppendLayout::Categorical(_), _) => {
                return Err(invalid_variable("row batches changed categorical class"));
            }
        };
        check_liveness(runtime, allocation)?;
        Ok(rows)
    }

    pub(in crate::builtins::table) async fn finish(
        &self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        values: Vec<Value>,
    ) -> BuiltinResult<Value> {
        check_liveness(runtime, allocation)?;
        let value = match &self.0 {
            ArrayAppendLayout::Array(schema) => schema.finish(runtime, allocation, values)?,
            ArrayAppendLayout::Categorical(schema) => schema.finish(runtime, values).await?,
        };
        check_liveness(runtime, allocation)?;
        Ok(value)
    }
}

pub(in crate::builtins::table) struct TabularRowAppend {
    class: runmat_types::StaticClassIdentity,
    names: Vec<String>,
    columns: Vec<ArrayRowAppend>,
    row_times: Option<ColumnRows>,
    metadata: Vec<(&'static str, RootedValue)>,
}

impl TabularRowAppend {
    pub(in crate::builtins::table) async fn start(
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        source: &ObjectInstance,
    ) -> BuiltinResult<(Self, usize)> {
        check(runtime, allocation)?;
        let class = if source.is_class(TABLE_CLASS) {
            TABLE_CLASS
        } else if source.is_class(TIMETABLE_CLASS) {
            TIMETABLE_CLASS
        } else {
            return Err(invalid_variable("row append requires a table or timetable"));
        };
        let names = table_variable_names_from_object(source)?;
        let variables = variables(source)?;
        let columns = names
            .iter()
            .map(|name| {
                variable(variables, name)
                    .and_then(|value| ArrayRowAppend::new(runtime, allocation, value))
            })
            .collect::<BuiltinResult<_>>()?;
        let row_times = timetable_row_times_ref(source)?
            .map(|times| ColumnRows::read(times).map(|(schema, _)| schema))
            .transpose()?;
        let mut plan = Self {
            class,
            names,
            columns,
            row_times,
            metadata: Vec::new(),
        };
        let height = plan.observe(runtime, allocation, source).await?;
        Ok((plan, height))
    }

    pub(in crate::builtins::table) async fn observe(
        &mut self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        source: &ObjectInstance,
    ) -> BuiltinResult<usize> {
        check(runtime, allocation)?;
        if !source.is_class(self.class)
            || source.selected_class().is_some()
            || source.has_native_payload()
            || source.dynamic_property_count() != 0
            || source.properties().keys().any(|name| {
                !matches!(
                    name,
                    TABLE_VARIABLES_FIELD
                        | TABLE_PROPERTIES_FIELD
                        | PROPERTIES_MEMBER
                        | TABLE_EMPTY_HEIGHT_FIELD
                )
            })
        {
            return Err(invalid_variable(
                "row append batches changed tabular class or backing",
            ));
        }
        validate_persisted_tabular_geometry(source)?;
        let height = table_height(source)?;
        let names = table_variable_names_from_object(source)?;
        if names.len() != self.names.len() {
            return Err(invalid_variable(
                "row append batches changed variable names",
            ));
        }
        let variables = variables(source)?;
        for (name, schema) in self.names.iter().zip(&mut self.columns) {
            schema
                .observe(runtime, allocation, variable(variables, name)?)
                .await?;
        }
        if self.class == TIMETABLE_CLASS {
            let times = timetable_row_times_ref(source)?.ok_or_else(|| {
                invalid_variable("row append requires explicit timetable RowTimes")
            })?;
            validate_explicit_row_times(times, height)?;
            if Some(ColumnRows::read(times)?.0) != self.row_times {
                return Err(invalid_variable(
                    "row append batches changed RowTimes class or format",
                ));
            }
        }
        let props = table_public_properties(source)?;
        if !matches!(props.fields.get(ROW_NAMES), Some(Value::StringArray(names)) if names.data().is_empty())
            && !matches!(props.fields.get(ROW_NAMES), Some(Value::Cell(names)) if names.data().is_empty())
        {
            return Err(invalid_variable(
                "streamed row append requires unnamed rows; unique names across discarded batches need a separate index",
            ));
        }
        if props.fields.iter().any(|(name, _)| {
            !APPEND_METADATA.contains(&name)
                && !matches!(name, VARIABLE_NAMES | ROW_NAMES | ROW_TIMES)
        }) {
            return Err(invalid_variable(
                "row append has no owner for additional table metadata",
            ));
        }
        self.observe_metadata(runtime, allocation, &props, &names)?;
        check(runtime, allocation)?;
        Ok(height)
    }

    fn observe_metadata(
        &mut self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        props: &StructValue,
        names: &[String],
    ) -> BuiltinResult<()> {
        let defaults = default_properties_for_class(self.class, Vec::new(), None);
        for &field in APPEND_METADATA {
            if self.metadata.iter().any(|(name, _)| *name == field) {
                continue;
            }
            let Some(input) = props.fields.get(field) else {
                continue;
            };
            let output = if matches!(field, VARIABLE_UNITS | VARIABLE_DESCRIPTIONS) {
                let Value::StringArray(elements) = input else {
                    return Err(invalid_variable(
                        "row append requires typed variable metadata",
                    ));
                };
                if elements.data().len() != names.len() {
                    return Err(invalid_variable(
                        "row append variable metadata has the wrong width",
                    ));
                }
                if elements
                    .data()
                    .iter()
                    .all(|entry| entry.as_str() == Some(""))
                {
                    continue;
                }
                let ordered = self
                    .names
                    .iter()
                    .map(|name| {
                        names
                            .iter()
                            .position(|candidate| candidate == name)
                            .map(|index| elements.data()[index].clone())
                            .ok_or_else(|| {
                                invalid_variable("row append variable metadata cannot be aligned")
                            })
                    })
                    .collect::<BuiltinResult<_>>()?;
                Value::StringArray(
                    StringArray::from_elements_unbounded(ordered, vec![1, names.len()])
                        .map_err(invalid_variable)?,
                )
            } else {
                let empty_text = field == DESCRIPTION
                    && matches!(input, Value::String(value) if value.as_str() == Some(""));
                let empty = empty_text
                    || value_dimensions_borrowed(input)
                        .is_ok_and(|dimensions| dimensions.as_slice().contains(&0));
                if empty || defaults.fields.get(field) == Some(input) {
                    continue;
                }
                input.clone()
            };
            self.metadata.push((
                field,
                RootedValue::in_captured_context(output, runtime, allocation)?,
            ));
        }
        Ok(())
    }

    /// Publish from only the still-rooted batches. Class, order and property
    /// decisions were made while visiting all input, before rows were dropped.
    pub(in crate::builtins::table) async fn finish(
        self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        batches: Vec<&RootedValue>,
        height: usize,
    ) -> BuiltinResult<RootedValue> {
        check(runtime, allocation)?;
        let sources: Vec<_> = batches
            .iter()
            .map(|batch| {
                table_object(batch.value())
                    .ok_or_else(|| invalid_variable("missing tabular row batch"))
            })
            .collect::<BuiltinResult<_>>()?;
        let records = sources
            .iter()
            .map(|source| variables(source))
            .collect::<BuiltinResult<Vec<_>>>()?;
        let mut columns = Vec::with_capacity(self.names.len());
        for (name, schema) in self.names.iter().zip(&self.columns) {
            let collected = records
                .iter()
                .map(|record| variable(record, name).cloned())
                .collect::<BuiltinResult<_>>()?;
            let output = schema.finish(runtime, allocation, collected).await?;
            columns.push(RootedValue::in_captured_context(
                output, runtime, allocation,
            )?);
        }
        let times = if let Some(schema) = self.row_times {
            let inputs = sources
                .iter()
                .map(|source| {
                    timetable_row_times_ref(source).and_then(|value| {
                        value
                            .cloned()
                            .ok_or_else(|| invalid_variable("missing timetable row batch times"))
                    })
                })
                .collect::<BuiltinResult<_>>()?;
            Some(RootedValue::in_captured_context(
                schema.finish(runtime, allocation, inputs)?,
                runtime,
                allocation,
            )?)
        } else {
            None
        };
        let result = super::structure::publish_retained_columns(
            Some((runtime, allocation)),
            self.class,
            self.names,
            columns.iter().map(RootedValue::value),
            None,
            Some(height),
        )?;
        let Value::Object(object) = result.value() else {
            unreachable!("tabular constructor returned a non-object")
        };
        let mut object = object.clone();
        let props = table_public_properties(&object)?;
        let mut updates: Vec<_> = self
            .metadata
            .iter()
            .map(|(key, value)| (*key, value.value().clone()))
            .collect();
        if let Some(times) = &times {
            updates.push((ROW_TIMES, times.value().clone()));
        }
        let (props, _lease) = replace_struct_fields(Some(runtime), &props, &updates)?;
        sync_table_properties(Some(runtime), &mut object, props)?;
        check(runtime, allocation)?;
        RootedValue::in_captured_context(Value::Object(object), runtime, allocation)
    }
}

fn check(runtime: &RuntimeContext, allocation: &CapturedHostAllocation) -> BuiltinResult<()> {
    if allocation.is_managed() {
        return Err(invalid_variable(
            "row append does not have a managed column concatenation owner",
        ));
    }
    check_liveness(runtime, allocation)
}

fn check_liveness(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
) -> BuiltinResult<()> {
    allocation
        .check(runtime)
        .map_err(|cause| allocation_error(runtime, cause))
}

fn allocation_error(runtime: &RuntimeContext, cause: HostAllocationError) -> crate::RuntimeError {
    crate::context::host_allocation::host_allocation_runtime_error(
        Some(runtime),
        "RunMat:table:HostAllocation",
        "row append allocation authority changed or was insufficient",
        cause,
    )
}

fn variables(object: &ObjectInstance) -> BuiltinResult<&StructValue> {
    table_variables_ref(object)?
        .ok_or_else(|| invalid_variable("row append variable storage is missing"))
}

fn variable<'a>(variables: &'a StructValue, name: &str) -> BuiltinResult<&'a Value> {
    variables
        .fields
        .get(name)
        .ok_or_else(|| invalid_variable(format!("row append variable '{name}' is missing")))
}
