//! Canonical conditions supported by the selected Axes commit observer.

use super::axes_stored::{AxesStoredProperty, AxesStoredValue};
use super::*;
use crate::builtins::plotting::op_common::limits::limits_from_value;
use crate::builtins::plotting::state::{committed_axes_limit, AxesLimitProperty};
use runmat_plot::core::plot_utils::MajorTicks;
use runmat_plot::plots::figure::{AxisTickDimension, AxisTickLabels, AxisTickValues};
use runmat_plot::plots::{AxesMetadata, Figure};

#[derive(Clone, Copy)]
enum AxesWaitProperty {
    Stored(AxesStoredProperty),
    Limit(AxesLimitProperty),
    Ticks(AxisTickDimension),
    ManualLabels(AxisTickDimension),
}

pub(crate) enum ObservedAxesValue<'a> {
    Stored(AxesStoredValue<'a>),
    /// Missing geometry is represented by the outer Option of `read`.
    /// The inner None here is the exact canonical empty Axes limit.
    Limit(Option<(f64, f64)>),
    Ticks(AxisTickValues),
    AutomaticTicks(&'a MajorTicks),
    InitialAutomaticTicks(Box<MajorTicks>),
    Labels(AxisTickLabels),
}

impl<'a, 'b> PartialEq<ObservedAxesValue<'b>> for ObservedAxesValue<'a> {
    fn eq(&self, other: &ObservedAxesValue<'b>) -> bool {
        if let (Some(left), Some(right)) = (self.ticks(), other.ticks()) {
            return std::ptr::eq(left, right) || left == right;
        }
        match (self, other) {
            (Self::Stored(left), ObservedAxesValue::Stored(right)) => left == right,
            (Self::Limit(left), ObservedAxesValue::Limit(right)) => left == right,
            (Self::Labels(left), ObservedAxesValue::Labels(right)) => {
                let (left, right): (&[String], &[String]) = (left, right);
                std::ptr::eq(left, right) || left == right
            }
            _ => false,
        }
    }
}

impl ObservedAxesValue<'_> {
    fn ticks(&self) -> Option<&[f64]> {
        match self {
            Self::Ticks(values) => Some(values),
            Self::AutomaticTicks(values) => Some(values.as_slice()),
            Self::InitialAutomaticTicks(values) => Some(values.as_slice()),
            _ => None,
        }
    }

    pub(crate) fn into_owned(self) -> ObservedAxesValue<'static> {
        match self {
            Self::Stored(value) => ObservedAxesValue::Stored(value.into_owned()),
            Self::Limit(value) => ObservedAxesValue::Limit(value),
            Self::Ticks(value) => ObservedAxesValue::Ticks(value),
            Self::AutomaticTicks(value) => {
                ObservedAxesValue::InitialAutomaticTicks(Box::new(*value))
            }
            Self::InitialAutomaticTicks(value) => ObservedAxesValue::InitialAutomaticTicks(value),
            Self::Labels(value) => ObservedAxesValue::Labels(value),
        }
    }
}

pub(crate) struct AxesWaitCondition {
    key: String,
    property: AxesWaitProperty,
    pub(crate) target: Option<ObservedAxesValue<'static>>,
}

impl AxesWaitCondition {
    /// `Ok(None)`: not an Axes property name. waitfor.html: "If the
    /// specified property name is invalid, execution remains blocked", so
    /// the caller waits only for deletion or cancellation.
    pub(crate) fn parse(name: &Value, target: Option<&Value>) -> BuiltinResult<Option<Self>> {
        const NAME: &str = "waitfor";
        let key = property_name(name, NAME)?;
        let property = match key.as_str() {
            "xlim" => AxesWaitProperty::Limit(AxesLimitProperty::X),
            "ylim" => AxesWaitProperty::Limit(AxesLimitProperty::Y),
            "zlim" => AxesWaitProperty::Limit(AxesLimitProperty::Z),
            "clim" | "colorlimits" => AxesWaitProperty::Limit(AxesLimitProperty::Color),
            "xtick" => AxesWaitProperty::Ticks(AxisTickDimension::X),
            "ytick" => AxesWaitProperty::Ticks(AxisTickDimension::Y),
            "xticklabel" => AxesWaitProperty::ManualLabels(AxisTickDimension::X),
            "yticklabel" => AxesWaitProperty::ManualLabels(AxisTickDimension::Y),
            name => match AxesStoredProperty::from_name(name) {
                Some(property) => AxesWaitProperty::Stored(property),
                None => return Ok(None),
            },
        };
        let target = target
            .map(|value| -> BuiltinResult<_> {
                match property {
                    AxesWaitProperty::Stored(property) => {
                        Ok(ObservedAxesValue::Stored(property.normalize(value, &key)?))
                    }
                    AxesWaitProperty::Limit(_) => Ok(ObservedAxesValue::Limit(Some(
                        limits_from_value(value, NAME)?,
                    ))),
                    AxesWaitProperty::Ticks(_) => Ok(ObservedAxesValue::Ticks(
                        ticks_from_value(value, NAME)?.into(),
                    )),
                    AxesWaitProperty::ManualLabels(_) => Ok(ObservedAxesValue::Labels(
                        parse_tick_label_values(value, NAME, true)?.into(),
                    )),
                }
            })
            .transpose()?;
        Ok(Some(Self {
            key,
            property,
            target,
        }))
    }

    pub(crate) fn read<'a>(
        &self,
        figure: &'a Figure,
        index: usize,
        meta: &'a AxesMetadata,
        layout: &'a AxesMetadata,
    ) -> Option<ObservedAxesValue<'a>> {
        match self.property {
            AxesWaitProperty::Stored(property) => {
                property.read(meta, layout).map(ObservedAxesValue::Stored)
            }
            AxesWaitProperty::Limit(property) => {
                committed_axes_limit(figure, index, meta, property).map(ObservedAxesValue::Limit)
            }
            AxesWaitProperty::Ticks(axis) => {
                let manual = match axis {
                    AxisTickDimension::X => meta.x_ticks.as_ref(),
                    AxisTickDimension::Y => meta.y_ticks.as_ref(),
                };
                if let Some(manual) = manual {
                    Some(ObservedAxesValue::Ticks(manual.clone()))
                } else {
                    figure
                        .committed_automatic_axis_ticks(index, axis)
                        .map(ObservedAxesValue::AutomaticTicks)
                }
            }
            AxesWaitProperty::ManualLabels(axis) => {
                let (labels, ticks, format) = match axis {
                    AxisTickDimension::X => (
                        meta.x_tick_labels.as_ref(),
                        meta.x_ticks.as_ref(),
                        meta.x_tick_format.as_deref(),
                    ),
                    AxisTickDimension::Y => (
                        meta.y_tick_labels.as_ref(),
                        meta.y_ticks.as_ref(),
                        meta.y_tick_format.as_deref(),
                    ),
                };
                if let Some(labels) = labels {
                    return labels.retain_prepared().map(ObservedAxesValue::Labels);
                }
                // Automatic labels: format the ticks of this same committed
                // scene the way get(ax,'XTickLabel') does, so a short-lived
                // label match is latched at the commit that produced it.
                let formatter = runmat_plot::core::plot_utils::TickLabelFormatter::new(format);
                let ticks: &[f64] = match ticks {
                    Some(manual) => &manual[..],
                    None => figure
                        .committed_automatic_axis_ticks(index, axis)?
                        .as_slice(),
                };
                let labels: Vec<String> =
                    ticks.iter().map(|tick| formatter.format(*tick)).collect();
                Some(ObservedAxesValue::Labels(labels.into()))
            }
        }
    }

    pub(crate) fn unavailable(&self) -> crate::RuntimeError {
        unavailable(&self.key)
    }
}

fn unavailable(property: &str) -> crate::RuntimeError {
    crate::build_runtime_error(format!(
        "waitfor: no commit-time observer for Axes property `{property}` in this scene"
    ))
    .with_builtin("waitfor")
    .with_identifier("RunMat:waitfor:PropertyUnavailable")
    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
    .build()
}
