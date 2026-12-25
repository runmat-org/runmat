//! The number a picture colors by: the component a view shows of one field, read from a stored
//! value set by the same [`Reduction`] the probe and the extrema use, so a model's colors, its
//! legend and the numbers beside it are one calculation.
use super::*;
use runmat_analysis_core::{
    FieldStatistic, ObservationComponent as Part, ObservationQuantity as Quantity,
};

/// A symmetric tensor's stored entries, in published order.
const TENSOR_ENTRIES: [&str; 6] = ["XX", "YY", "ZZ", "YZ", "XZ", "XY"];
const AXES: [&str; 3] = ["X", "Y", "Z"];
/// The largest value set read without an allocation: a full 3 x 3 tensor.
const INLINE_VALUES: usize = 9;

pub(in crate::analysis) struct ShownComponent {
    field: SelectedField,
    /// `None` colors by the norm of the stored values: a value shape with no default component,
    /// drawn without one being picked.
    reduction: Option<Reduction>,
}

impl ShownComponent {
    /// `component` of the field `descriptor` describes; without one, the component a point read
    /// defaults to. A component the point reads refuse is refused here with the same message.
    pub fn of(
        descriptor: &AnalysisFieldDescriptor,
        complex: bool,
        component: Option<AnalysisResultsComponent>,
    ) -> Result<Self, String> {
        // Only the description is read here; the view passes the values.
        let field = SelectedField {
            field_id: descriptor.field_id.clone(),
            quantity: descriptor.layout.quantity,
            unit: descriptor.unit.clone().unwrap_or_default(),
            location: descriptor.location,
            value_shape: descriptor.layout.value_shape.clone(),
            components: descriptor.component_count.unwrap_or(1).max(1),
            entity_count: descriptor.entity_count,
            complex,
            statistic: descriptor.layout.statistic,
            second_side: None,
            values: FieldValues::Session(Vec::new()),
        };
        // A vector, a stress and a strain always show one of their numbers, or say why they have
        // none by default. A shape with no default component is drawn by its norm, and its
        // legend says so.
        let shows_scalar = component.is_some()
            || field.components == 3
            || field.value_shape == runmat_analysis_core::ObservationValueShape::SymmetricTensor3;
        let reduction = match reduction(&field, component, false) {
            Ok(reduction) => Some(reduction),
            Err(error) if shows_scalar => return Err(error.message),
            Err(_) => None,
        };
        Ok(Self { field, reduction })
    }

    /// Why a view of the field needs a component to be picked, and which ones there are. `None`
    /// for a field that shows a number of its own accord.
    pub fn needs_a_pick(descriptor: &AnalysisFieldDescriptor) -> Option<String> {
        let complex = is_complex(descriptor);
        let refusal = Self::of(descriptor, complex, None).err()?;
        let (entries, why): (&[&str], _) = match descriptor.component_count {
            Some(3) => (&AXES, refusal),
            _ if complex => (
                &TENSOR_ENTRIES,
                format!(
                    "Each component of this {} has a phase of its own, so there is no single \
                     value to show. Choose one of the six components.",
                    quantity_name(descriptor.layout.quantity)
                ),
            ),
            _ => (&TENSOR_ENTRIES, refusal),
        };
        let why = why.trim_end_matches('.');
        Some(format!("{why}: {}.", entries.join(", ")))
    }

    #[cfg(test)]
    pub fn component(
        quantity: Quantity,
        components: usize,
        component: Option<AnalysisResultsComponent>,
        statistic: Option<FieldStatistic>,
    ) -> Result<Self, String> {
        use runmat_analysis_core::ObservationValueShape as Shape;
        let field = SelectedField {
            field_id: "test".into(),
            quantity,
            unit: "Pa".into(),
            location: AnalysisFieldLocation::Element,
            value_shape: match components {
                1 => Shape::Scalar,
                3 => Shape::Vector3,
                6 => Shape::SymmetricTensor3,
                count => Shape::Tensor {
                    extents: vec![count],
                },
            },
            components,
            entity_count: 1,
            complex: false,
            statistic,
            second_side: None,
            values: FieldValues::Session(Vec::new()),
        };
        let reduction = reduction(&field, component, false).map_err(|error| error.message)?;
        Ok(Self {
            field,
            reduction: Some(reduction),
        })
    }

    /// The number shown of one entity's stored values. A complex field passes its moduli.
    pub fn value(&self, set: &[f64]) -> f64 {
        let Some(reduction) = self.reduction else {
            return norm(set);
        };
        if set.len() > INLINE_VALUES {
            let pairs = set.iter().map(|&value| [value, 0.0]).collect::<Vec<_>>();
            return self.field.scalar(&pairs, reduction);
        }
        let mut pairs = [[0.0; 2]; INLINE_VALUES];
        for (pair, &value) in pairs.iter_mut().zip(set) {
            pair[0] = value;
        }
        self.field.scalar(&pairs[..set.len()], reduction)
    }

    /// Whether the number carries a sign that means something: a principal value, a trace or one
    /// entry of a stress, or a vector along an axis. A modulus, a norm and a statistic have none.
    pub fn signed(&self) -> bool {
        !self.field.complex
            && self.field.statistic.is_none()
            && self.field.components > 1
            && match self.reduction {
                Some(Reduction::Component(_)) => true,
                Some(Reduction::Tensor(part)) => part != Part::VonMises,
                Some(Reduction::Magnitude | Reduction::Vector) | None => false,
            }
    }

    /// Whether the run's stored plot range of the field, taken over scalars and norms, is this
    /// number's range.
    pub fn is_stored_range(&self) -> bool {
        self.field.components == 1
            || matches!(
                self.reduction,
                None | Some(Reduction::Magnitude | Reduction::Vector)
            )
    }

    /// Whether a study's color range for the field was written for this number: a scalar, a
    /// vector's magnitude, or a stress's von Mises value.
    pub fn is_field_default(&self) -> bool {
        self.field.components == 1
            || matches!(
                self.reduction,
                Some(Reduction::Magnitude | Reduction::Vector | Reduction::Tensor(Part::VonMises))
            )
    }

    /// Whether the number is one stored value, whose modulus is an amplitude, and not one worked
    /// out of several.
    fn shows_one_value(&self) -> bool {
        self.field.components == 1 || matches!(self.reduction, Some(Reduction::Component(_)))
    }

    pub fn statistic(&self) -> Option<FieldStatistic> {
        self.field.statistic
    }

    /// The number shown, for comparison with the one a limit was set on: the quantity, and the
    /// component read of it. A stress's von Mises value is the von Mises stress, which has none.
    /// `None` for an entry of a tensor, which no study output reads.
    pub fn quantity(&self) -> Option<(Quantity, Option<Part>)> {
        let quantity = self.field.quantity;
        if self.field.components == 1 {
            return Some((quantity, None));
        }
        match self.reduction? {
            Reduction::Tensor(Part::VonMises) if quantity == Quantity::Stress => {
                Some((Quantity::VonMisesStress, None))
            }
            Reduction::Tensor(part) => Some((quantity, Some(part))),
            Reduction::Magnitude | Reduction::Vector => Some((quantity, Some(Part::Magnitude))),
            Reduction::Component(axis) if self.field.components == 3 => {
                Some((quantity, [Part::X, Part::Y, Part::Z].get(axis).copied()))
            }
            Reduction::Component(_) => None,
        }
    }

    /// What a legend calls the number: "Von Mises stress", "Maximum principal stress",
    /// "Stress XY", "Displacement magnitude", "RMS stress XX".
    pub fn title(&self) -> String {
        let name = self.name();
        let mut letters = name.chars();
        letters
            .next()
            .map(|first| first.to_uppercase().chain(letters).collect())
            .unwrap_or_default()
    }

    /// [`Self::title`] in running text: "von Mises stress".
    pub fn name(&self) -> String {
        let quantity = quantity_name(self.field.quantity);
        let strain = matches!(
            self.field.quantity,
            Quantity::Strain | Quantity::PlasticStrain
        );
        let name = match self.reduction {
            _ if self.field.components == 1 => quantity,
            Some(Reduction::Tensor(part)) => match part {
                Part::VonMises => format!("von Mises {quantity}"),
                Part::MaximumPrincipal => format!("maximum principal {quantity}"),
                Part::MinimumPrincipal => format!("minimum principal {quantity}"),
                Part::Hydrostatic => format!("hydrostatic {quantity}"),
                _ => format!("{quantity} trace"),
            },
            // The size of a complex vector is worked out from its components' amplitudes.
            Some(Reduction::Magnitude | Reduction::Vector) if self.field.complex => {
                format!("{quantity} amplitude")
            }
            Some(Reduction::Magnitude | Reduction::Vector) => format!("{quantity} magnitude"),
            Some(Reduction::Component(index)) => {
                let entries: &[&str] = match self.field.components {
                    3 => &AXES,
                    6 => &TENSOR_ENTRIES,
                    _ => &[],
                };
                match entries.get(index) {
                    // Strain is stored with engineering shear, twice the tensor component.
                    Some(entry) if strain && index > 2 => {
                        format!("{quantity} {entry} (engineering)")
                    }
                    Some(entry) => format!("{quantity} {entry}"),
                    None => format!("{quantity} component {}", index + 1),
                }
            }
            None => format!("{quantity}, norm of {} components", self.field.components),
        };
        match self.field.statistic {
            Some(FieldStatistic::RootMeanSquare) => format!("RMS {name}"),
            Some(FieldStatistic::ComponentMagnitudeEnvelope) => format!("peak {name}"),
            Some(FieldStatistic::Variance) => format!("{name} variance"),
            None if self.field.complex && self.shows_one_value() => format!("{name} amplitude"),
            None => name,
        }
    }
}

/// Whether the field's stored values are complex amplitudes.
pub(in crate::analysis) fn is_complex(descriptor: &AnalysisFieldDescriptor) -> bool {
    descriptor.layout.representation == runmat_analysis_core::ComplexRepresentation::Complex
}

fn norm(set: &[f64]) -> f64 {
    set.iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// A quantity's name in running text: `von_mises_stress` reads "von Mises stress".
fn quantity_name(quantity: Quantity) -> String {
    serde_json::to_value(quantity)
        .ok()
        .and_then(|name| name.as_str().map(str::to_string))
        .unwrap_or_default()
        .replace('_', " ")
        .replace("von mises", "von Mises")
}

#[cfg(test)]
#[path = "shown/tests.rs"]
mod tests;
