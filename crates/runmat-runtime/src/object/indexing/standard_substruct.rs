use super::{
    ObjectIndexComponent, ObjectIndexKind, ObjectIndexSelector, ObjectSubscript,
    ObjectSubscriptPath,
};
use crate::runtime_error::semantic_error;
use crate::RuntimeError;
use runmat_value::Value;

pub fn parse_standard_substruct(value: &Value) -> Result<ObjectSubscriptPath, RuntimeError> {
    parse_standard_substruct_with_context(None, value)
}

/// Decode directly into the admitted path and selector owners. The caller keeps
/// the original descriptor rooted while consuming its retained selector Values.
pub(crate) fn parse_standard_substruct_with_context(
    runtime: Option<&crate::context::RuntimeContext>,
    value: &Value,
) -> Result<ObjectSubscriptPath, RuntimeError> {
    let owner = crate::context::host_allocation::HostAllocationReceipt::capture_owner(runtime)
        .map_err(|cause| super::allocation_error(runtime, cause))?;
    let check = || -> Result<(), RuntimeError> {
        if let Some(owner) = &owner {
            owner
                .check(runtime.expect("managed parser owner"))
                .map_err(|cause| super::allocation_error(runtime, cause))?;
        }
        Ok(())
    };
    let (types, selectors): (&[Value], &[Value]) = match value {
        Value::Struct(structure) => (
            std::slice::from_ref(required_field(structure.fields.get("type"), "type")?),
            std::slice::from_ref(required_field(structure.fields.get("subs"), "subs")?),
        ),
        Value::StructArray(array) => (
            required_column(array.field_values("type"), "type")?,
            required_column(array.field_values("subs"), "subs")?,
        ),
        _ => return Err(invalid("subscript descriptor must be a structure array")),
    };
    if types.len() != selectors.len() {
        return Err(invalid(
            "subscript descriptor fields have inconsistent lengths",
        ));
    }
    let steps = super::array_in_context(runtime, types.len(), |index| {
        check()?;
        parse_step(runtime, &types[index], &selectors[index])
    })?;
    let path = ObjectSubscriptPath::from_storage(steps)?;
    check()?;
    Ok(path)
}

impl ObjectSubscript {
    /// A dynamic dot selector can be a column index. Keep non-text
    /// selectors intact until the receiver can apply its own indexing rules.
    pub fn dynamic_member(
        runtime: Option<&crate::context::RuntimeContext>,
        value: &Value,
    ) -> Result<Self, RuntimeError> {
        match value {
            Value::String(_) | Value::CharArray(_) if !matches!(value,Value::CharArray(a) if a.rows>1) =>
                {}
            Value::StringArray(a) if a.data().len() == 1 => {}
            _ => {
                let components = super::array_in_context(runtime, 1, |_| {
                    Ok::<_, RuntimeError>(ObjectIndexComponent::Value(value.clone()))
                })?;
                let mut step = Self::parentheses(ObjectIndexSelector::IndexValues { components });
                step.kind = ObjectIndexKind::Member;
                return Ok(step);
            }
        }
        crate::call::argument_text::convert(value, runtime).map(Self::member_retained)
    }

    fn selector_value_in_context(
        &self,
        runtime: &crate::context::RuntimeContext,
    ) -> Result<crate::execution::RootedValue, RuntimeError> {
        use crate::execution::{RootedValue, RootedValues};
        let slots = match &self.selector {
            ObjectIndexSelector::ScalarIndices { indices } => {
                RootedValues::try_initialize_in_context(indices.len(), runtime, |index| {
                    Ok::<_, RuntimeError>(Value::Num(indices[index] as f64))
                })?
            }
            ObjectIndexSelector::IndexValues { components } => {
                if self.kind == ObjectIndexKind::Member {
                    return RootedValue::in_context(self.selector_value()?, runtime);
                }
                RootedValues::try_initialize_in_context(components.len(), runtime, |index| {
                    components[index].protocol_value_in_context(Some(runtime))
                })?
            }
            ObjectIndexSelector::Member(name) => {
                return RootedValue::in_context(Value::String(name.clone().into()), runtime);
            }
        };
        let count = slots.len();
        crate::execution::structure::cell::from_rooted_values(runtime, &[1, count], slots)
    }

    pub fn selector_value(&self) -> Result<Value, RuntimeError> {
        match &self.selector {
            ObjectIndexSelector::ScalarIndices { indices } => protocol_index_cell(
                indices
                    .iter()
                    .map(|index| Value::Num(*index as f64))
                    .collect(),
            ),
            ObjectIndexSelector::IndexValues { components }
                if self.kind == ObjectIndexKind::Member =>
            {
                match components.as_slice() {
                    [ObjectIndexComponent::Value(value)] => Ok(value.clone()),
                    _ => Err(invalid("expected one dynamic member selector")),
                }
            }
            ObjectIndexSelector::IndexValues { components } => protocol_index_cell(
                components
                    .iter()
                    .map(ObjectIndexComponent::protocol_value)
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            ObjectIndexSelector::Member(name) => Ok(Value::String(name.clone().into())),
        }
    }
}

impl ObjectSubscriptPath {
    /// The managed protocol boundary constructs directly into canonical final
    /// columns/cells. The path's original GC children stay rooted throughout
    /// all initializer calls, including previously initialized selector cells.
    pub(crate) fn to_standard_substruct_value_in_context(
        &self,
        runtime: &crate::context::RuntimeContext,
    ) -> Result<crate::execution::RootedValue, RuntimeError> {
        self.descriptor_in_context(runtime, ["type", "subs"])
    }

    pub(crate) fn indexing_operations(
        &self,
        runtime: &crate::context::RuntimeContext,
    ) -> Result<crate::execution::RootedValue, RuntimeError> {
        self.descriptor_in_context(runtime, ["Type", "Indices", "Name"])
    }

    fn descriptor_in_context<const N: usize>(
        &self,
        runtime: &crate::context::RuntimeContext,
        fields: [&'static str; N],
    ) -> Result<crate::execution::RootedValue, RuntimeError> {
        let source_values = self.0.iter().flat_map(|step| {
            let components: &[ObjectIndexComponent] = match &step.selector {
                ObjectIndexSelector::IndexValues { components } => components,
                _ => &[],
            };
            components.iter().filter_map(|component| match component {
                ObjectIndexComponent::Value(value) => Some(value),
                ObjectIndexComponent::Colon | ObjectIndexComponent::End => None,
            })
        });
        let _source_roots = crate::execution::RootedValueLease::for_values_iterator_in_context(
            source_values,
            runtime,
        )?;
        crate::execution::structure::construct_generated_structure_owned(
            Some(runtime),
            fields.into_iter(),
            &[1, self.0.len()],
            |field, index| {
                let step = &self.0[index];
                if field == fields[0] {
                    crate::call::argument_text::copy_str(
                        standard_subscript_type(step.kind),
                        Some(runtime),
                    )
                    .map(|text| Value::String(text.into()))
                } else if field == "Name" && step.kind != ObjectIndexKind::Member {
                    Ok(Value::String("".into()))
                } else if field == "Indices" && step.kind == ObjectIndexKind::Member {
                    crate::execution::structure::cell::from_rooted_values(
                        runtime,
                        &[0, 0],
                        crate::execution::RootedValues::in_context(Vec::new(), runtime)?,
                    )
                    .map(|v| v.with_owned(|value| value))
                } else {
                    step.selector_value_in_context(runtime)
                        .map(|value| value.with_owned(|value| value))
                }
            },
        )
    }

    pub fn to_standard_substruct_value(&self) -> Result<Value, RuntimeError> {
        let mut types = Vec::with_capacity(self.0.len());
        let mut selectors = Vec::with_capacity(self.0.len());
        for step in &self.0 {
            types.push(Value::String(standard_subscript_type(step.kind).into()));
            selectors.push(step.selector_value()?);
        }
        let length = types.len();
        types.extend(selectors);
        runmat_value::StructArray::normalize_field_major(
            vec!["type".to_string(), "subs".to_string()],
            types,
            vec![1, length],
        )
        .map_err(|error| semantic_error("InvalidObjectSubscriptPath", error))
    }
}

fn protocol_index_cell(values: Vec<Value>) -> Result<Value, RuntimeError> {
    let cols = values.len();
    let cell = runmat_value::CellArray::new(values, 1, cols)
        .map_err(|error| semantic_error("ShapeMismatch", format!("standard substruct: {error}")))?;
    Ok(Value::Cell(cell))
}

fn standard_subscript_type(kind: ObjectIndexKind) -> &'static str {
    match kind {
        ObjectIndexKind::Paren => "()",
        ObjectIndexKind::Brace => "{}",
        ObjectIndexKind::Member => ".",
    }
}

fn parse_step(
    runtime: Option<&crate::context::RuntimeContext>,
    kind: &Value,
    selector: &Value,
) -> Result<ObjectSubscript, RuntimeError> {
    let kind = scalar_text(kind, runtime)?;
    match ObjectIndexKind::from_protocol_name(kind.as_str()) {
        Some(ObjectIndexKind::Paren) => Ok(ObjectSubscript::parentheses(index_values(
            selector, runtime,
        )?)),
        Some(ObjectIndexKind::Brace) => {
            Ok(ObjectSubscript::braces(index_values(selector, runtime)?))
        }
        Some(ObjectIndexKind::Member) => ObjectSubscript::dynamic_member(runtime, selector),
        None => Err(invalid(format!(
            "unsupported subscript type '{}'",
            kind.as_str()
        ))),
    }
}

fn index_values(
    value: &Value,
    runtime: Option<&crate::context::RuntimeContext>,
) -> Result<ObjectIndexSelector, RuntimeError> {
    let Value::Cell(cell) = value else {
        return Err(invalid(
            "parentheses and brace subscripts must be a cell array",
        ));
    };
    cell.validate_layout().map_err(invalid)?;
    let owner = crate::context::host_allocation::HostAllocationReceipt::capture_owner(runtime)
        .map_err(|cause| super::allocation_error(runtime, cause))?;
    let components = super::array_in_context(runtime, cell.data().len(), |index| {
        if let Some(owner) = &owner {
            owner
                .check(runtime.expect("managed selector owner"))
                .map_err(|cause| super::allocation_error(runtime, cause))?;
        }
        Ok(ObjectIndexComponent::from_protocol_value(
            cell.data()[index].clone(),
        ))
    })?;
    Ok(ObjectIndexSelector::IndexValues { components })
}

fn scalar_text(
    value: &Value,
    runtime: Option<&crate::context::RuntimeContext>,
) -> Result<runmat_value::Utf8Text, RuntimeError> {
    match value {
        Value::String(text) if text.as_str().is_some() => {
            crate::call::argument_text::convert(value, runtime)
        }
        Value::CharArray(text) if text.rows == 1 => {
            text.validate_layout().map_err(invalid)?;
            crate::call::argument_text::copy_chars(text.data(), runtime)
        }
        _ => Err(invalid(
            "subscript type and member selectors must be scalar text",
        )),
    }
}

fn required_field<'a>(value: Option<&'a Value>, field: &str) -> Result<&'a Value, RuntimeError> {
    value.ok_or_else(|| invalid(format!("subscript descriptor is missing field '{field}'")))
}

fn required_column<'a>(
    value: Option<&'a [Value]>,
    field: &str,
) -> Result<&'a [Value], RuntimeError> {
    value.ok_or_else(|| invalid(format!("subscript descriptor is missing field '{field}'")))
}

fn invalid(message: impl Into<String>) -> RuntimeError {
    semantic_error("InvalidObjectSubscriptPath", message)
}
