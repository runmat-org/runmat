//! The signature distinguishes a tick query, a numeric setter, and two text forms.
use crate::{BuiltinCatalogEntry, BuiltinParamType, BuiltinSignatureDescriptor};
use runmat_types::{
    standard, DimensionFact, LiteralContext, LiteralValue, NumericDomain, ResidencyFact, ShapeFact,
    StorageFact, ValueFact, ValueKindFact,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TickAction {
    Read,
    ReadMode,
    Auto,
    Manual,
    Set,
}

impl TickAction {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "mode" => Some(Self::ReadMode),
            "manual" => Some(Self::Manual),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }

    pub fn signature(
        self,
        entry: &BuiltinCatalogEntry,
        explicit: bool,
    ) -> Option<&'static BuiltinSignatureDescriptor> {
        entry.descriptor.signatures.iter().find(|form| {
            let (target, control) = split(form);
            target == explicit
                && match self {
                    Self::Read => control.is_none(),
                    Self::Set => matches!(
                        control,
                        Some(BuiltinParamType::NumericArray | BuiltinParamType::Any)
                    ),
                    Self::ReadMode => {
                        control == Some(BuiltinParamType::StringScalar) && !form.outputs.is_empty()
                    }
                    Self::Auto | Self::Manual => {
                        control == Some(BuiltinParamType::StringScalar) && form.outputs.is_empty()
                    }
                }
        })
    }
}

fn split(form: &BuiltinSignatureDescriptor) -> (bool, Option<BuiltinParamType>) {
    let explicit = form
        .inputs
        .first()
        .is_some_and(|p| p.ty == BuiltinParamType::AxesHandle);
    (
        explicit,
        form.inputs.get(usize::from(explicit)).map(|p| p.ty),
    )
}

pub fn possible_tick_shape(shape: &ShapeFact) -> bool {
    let ShapeFact::Shaped { dims } = shape else {
        return true;
    };
    if dims
        .iter()
        .skip(2)
        .any(|d| matches!(d,DimensionFact::Known(n) if *n!=1))
    {
        return false;
    }
    match dims.as_slice() {
        [DimensionFact::Known(m), DimensionFact::Known(n), ..] => {
            *m == 1 || *n == 1 || (*m == 0 && *n == 0)
        }
        _ => true,
    }
}

pub fn ordered(values: impl IntoIterator<Item = Option<f64>>) -> bool {
    let mut last = None;
    for value in values.into_iter().flatten() {
        if !value.is_finite() || last.is_some_and(|x| value <= x) {
            return false;
        }
        last = Some(value);
    }
    true
}

fn valid_ticks(value: &LiteralValue) -> bool {
    let number = |v: &LiteralValue| {
        v.integer_value_i128()
            .map(|n| n as f64)
            .or_else(|| LiteralContext::numeric_from_literal(v))
    };
    match value {
        LiteralValue::Vector(v) => ordered(v.iter().map(number)),
        LiteralValue::Matrix(rows) => ordered(rows.iter().flatten().map(number)),
        value => ordered([number(value)]),
    }
}

pub fn candidates<'a>(
    entry: &'a BuiltinCatalogEntry,
    args: &'a [ValueFact],
    literals: &'a LiteralContext,
) -> impl Iterator<Item = &'static BuiltinSignatureDescriptor> + 'a {
    entry.descriptor.signatures.iter().filter(move |form| {
        let (explicit, control) = split(form);
        if args.len() != form.inputs.len() {
            return false;
        }
        if explicit
            && !super::tick_property::accepts(
                true,
                BuiltinParamType::AxesHandle,
                &args[0],
                literals.literal_args.first(),
            )
        {
            return false;
        }
        let Some(ty) = control else { return true };
        let i = usize::from(explicit);
        let arg = &args[i];
        let literal = literals.literal_args.get(i);
        if !super::tick_property::accepts(false, ty, arg, literal) {
            return false;
        }
        match ty {
            BuiltinParamType::NumericArray => {
                possible_tick_shape(&arg.shape) && literal.is_none_or(valid_ticks)
            }
            BuiltinParamType::StringScalar => literals.literal_string_at(i).is_none_or(|s| {
                TickAction::parse(&s).is_some_and(|action| {
                    matches!(action, TickAction::ReadMode) != form.outputs.is_empty()
                })
            }),
            _ => false,
        }
    })
}

fn label_data(value: &ValueFact) -> bool {
    if matches!(
        value.residency,
        ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
    ) || value.storage == StorageFact::Sparse
    {
        return false;
    }
    match &value.kind {
        ValueKindFact::Unknown | ValueKindFact::String => true,
        ValueKindFact::Character => {
            !matches!(&value.shape,ShapeFact::Shaped{dims} if dims.iter().skip(2).any(|d|matches!(d,DimensionFact::Known(n) if *n!=1)))
        }
        ValueKindFact::Cell(cell) => {
            cell.elements.iter().all(label_data)
                && (value.shape.may_be_empty() || label_data(&cell.element))
        }
        ValueKindFact::Numeric(n) => n.domain == NumericDomain::Real && value.shape.may_be_empty(),
        ValueKindFact::Object(obj) => obj
            .runtime_class
            .as_ref()
            .is_none_or(|c| c.is(standard::CATEGORICAL) || c.is(standard::NOMINAL)),
        _ => false,
    }
}

/// A one-element string array still supplies labels. Only scalar text and
/// character rows can select a mode. Uncertain storage leaves both routes open.
pub fn label_candidates<'a>(
    entry: &'a BuiltinCatalogEntry,
    args: &'a [ValueFact],
    literals: &'a LiteralContext,
) -> impl Iterator<Item = &'static BuiltinSignatureDescriptor> + 'a {
    entry.descriptor.signatures.iter().filter(move |form| {
        let (explicit, control) = split(form);
        if form.inputs.len() != args.len() {
            return false;
        }
        if explicit
            && !super::tick_property::accepts(
                true,
                BuiltinParamType::AxesHandle,
                &args[0],
                literals.literal_args.first(),
            )
        {
            return false;
        }
        let Some(ty) = control else { return true };
        let i = usize::from(explicit);
        let value = &args[i];
        if !label_data(value) {
            return false;
        }
        let text = literals.literal_string_at(i);
        let mode = text.as_deref().and_then(TickAction::parse);
        let (may_mode, must_mode) = match &value.kind {
            ValueKindFact::Unknown => (true, false),
            ValueKindFact::String => (
                value.storage != StorageFact::Dense,
                value.storage == StorageFact::Scalar,
            ),
            ValueKindFact::Character => {
                let rows = match &value.shape {
                    ShapeFact::Scalar => Some(1),
                    ShapeFact::Shaped { dims } => match dims.first() {
                        Some(DimensionFact::Known(n)) => Some(*n),
                        _ => None,
                    },
                    _ => None,
                };
                (rows.is_none_or(|n| n == 1), rows == Some(1))
            }
            _ => (false, false),
        };
        match ty {
            BuiltinParamType::Any => !must_mode || mode.is_none(),
            BuiltinParamType::StringScalar => {
                may_mode
                    && (text.is_none()
                        || mode.is_some_and(|action| {
                            matches!(action, TickAction::ReadMode) != form.outputs.is_empty()
                        }))
            }
            _ => false,
        }
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisScaleMode {
    Linear,
    Log,
}

impl AxisScaleMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "linear" => Some(Self::Linear),
            "log" => Some(Self::Log),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Log => "log",
        }
    }

    pub fn is_log(self) -> bool {
        matches!(self, Self::Log)
    }
}

fn scale_form(form: &BuiltinSignatureDescriptor) -> Option<(bool, bool)> {
    let (explicit, control) = split(form);
    let setter = control == Some(BuiltinParamType::StringScalar);
    (form.inputs.len() == usize::from(explicit) + usize::from(setter)).then_some((explicit, setter))
}

pub fn scale_signature(
    entry: &BuiltinCatalogEntry,
    explicit: bool,
    setter: bool,
) -> Option<&'static BuiltinSignatureDescriptor> {
    entry
        .descriptor
        .signatures
        .iter()
        .find(|form| scale_form(form) == Some((explicit, setter)))
}

pub fn scale_candidates<'a>(
    entry: &'a BuiltinCatalogEntry,
    args: &'a [ValueFact],
    literals: &'a LiteralContext,
) -> impl Iterator<Item = &'static BuiltinSignatureDescriptor> + 'a {
    entry.descriptor.signatures.iter().filter(move |form| {
        scale_form(form).is_some()
            && form.inputs.len() == args.len()
            && form
                .inputs
                .iter()
                .zip(args)
                .enumerate()
                .all(|(i, (p, arg))| {
                    if p.ty == BuiltinParamType::AxesHandle {
                        return crate::semantics::tick_property::accepts(
                            true,
                            p.ty,
                            arg,
                            literals.literal_args.get(i),
                        );
                    }
                    if matches!(
                        arg.residency,
                        ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
                    ) {
                        return false;
                    }
                    let text = match arg.kind {
                        ValueKindFact::Character | ValueKindFact::Unknown => true,
                        ValueKindFact::String => {
                            matches!(arg.storage, StorageFact::Unknown | StorageFact::Scalar)
                                && !crate::known_invalid_text_scalar(arg)
                        }
                        _ => false,
                    };
                    text && literals
                        .literal_string_at(i)
                        .is_none_or(|v| AxisScaleMode::parse(&v).is_some())
                })
    })
}
