//! A field legend in the study's own terms: the unit, fixed range and precision of the study's
//! display of the field output (`display <output> { … }`, or the unit the study writes that
//! quantity in), and the line that states the run's result against the study's limit on it.
//! The snapshot posters and the live result view both write their legend here.
use runmat_analysis_core::{
    AssessedOutput, AssessmentRule, AssessmentStatus, AuthoredOutputDisplay, FieldStatistic,
    ObservationComponent, ObservationQuantity,
};
use runmat_analysis_fea::results::field::RecoveredFieldSample;
use runmat_plot::geometry_scene::{GeometrySceneScalarLegend, ScalarRangeSource};
use runmat_types::physical::parse_unit_expression;
use serde::{Deserialize, Serialize};

use crate::analysis::assessment::summary_line::{bound_line, bounds_of, location_names, tightest};
use crate::analysis::assessment::PublishedStudyAssessment;
use crate::analysis::operations::{is_complex, ShownComponent};
use crate::analysis::{AnalysisFieldDescriptor, AnalysisFieldLocation, AnalysisResultsComponent};

/// What a field legend is written in terms of: the study's display of the shown output (from
/// the compiled study's `displays`) and the run's published assessments.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldLegendTerms {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display: Option<AuthoredOutputDisplay>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assessments: Vec<PublishedStudyAssessment>,
    /// What each assessed output of the study reads of its field (`assessed_output`), so a limit
    /// on a displacement's z is drawn on that and not on its magnitude.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assessed: Vec<AssessedOutput>,
    /// The component of a vector or a stress the view shows, as the point reads take it: it
    /// colors the surface and gives the legend its name and range. Without one the view shows
    /// the component a point read defaults to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<AnalysisResultsComponent>,
}

impl FieldLegendTerms {
    /// The study's fixed colour range, canonical; the scene colours by it and clips.
    pub fn fixed_range(&self) -> Option<(f64, f64)> {
        self.display
            .as_ref()
            .and_then(|display| display.range)
            .map(|range| (range.minimum, range.maximum))
    }

    /// The terms that hold for what the view shows. The study writes a color range for its
    /// output's own number (a von Mises stress, a magnitude), so another component of the field
    /// takes the range of its values. An assessment holds for the number it reads: a von Mises
    /// limit is not a limit on a principal stress or a contact pressure, though all are in MPa.
    /// `describe` gives the run field an assessment reads; one reduced over the times or
    /// frequencies of a run names none, and its output says what it reads. An assessment of a
    /// field or a component that isn't known states no limit here. The unit and precision hold for every
    /// component.
    pub fn applying_to(
        &self,
        shown: ShownQuantity,
        describe: &dyn Fn(&str) -> Option<AnalysisFieldDescriptor>,
    ) -> Self {
        let mut terms = self.clone();
        if !shown.field_default {
            if let Some(display) = terms.display.as_mut() {
                display.range = None;
            }
        }
        terms.assessments.retain(|assessment| {
            let Some(evidence) = &assessment.evidence else {
                return false;
            };
            let output = self
                .assessed
                .iter()
                .find(|output| output.output_id == assessment.definition.output_id);
            match &evidence.source_field_id {
                Some(field_id) => describe(field_id)
                    .and_then(|field| assessed_quantity(output, &field))
                    .is_some_and(|read| {
                        read.number.is_some()
                            && read.number == shown.number
                            && read.statistic == shown.statistic
                    }),
                None => output.is_some_and(|output| shown.is_read_by(output)),
            }
        });
        terms
    }
}

/// The number an assessed `output` reads of `field`: the component it projects. Without the
/// output (a run stored before it was kept), a scalar field is its own number and a vector,
/// stress or strain has none.
fn assessed_quantity(
    output: Option<&AssessedOutput>,
    field: &AnalysisFieldDescriptor,
) -> Option<ShownQuantity> {
    let projection = output.and_then(|output| output.projection);
    let component = projection.and_then(|projection| projection.component());
    let scalar = field.component_count.unwrap_or(1) == 1;
    // The real part or the phase of a complex value is not the modulus a view shows.
    if component.is_none() && (projection.is_some() || !scalar) {
        return None;
    }
    let component = component.map(AnalysisResultsComponent::Named);
    ShownComponent::of(field, is_complex(field), component)
        .ok()
        .map(|read| ShownQuantity::of(&read))
}

/// The number a view shows or an assessment reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShownQuantity {
    /// The quantity and the component read of it; `None` for a component no study output reads.
    number: Option<(ObservationQuantity, Option<ObservationComponent>)>,
    statistic: Option<FieldStatistic>,
    /// The number a study's display of the field is written for.
    field_default: bool,
}

impl ShownQuantity {
    pub(in crate::analysis) fn of(shown: &ShownComponent) -> Self {
        Self {
            number: shown.quantity(),
            statistic: shown.statistic(),
            field_default: shown.is_field_default(),
        }
    }

    /// Whether `output` reads this number, when no field of the run tells its shape.
    fn is_read_by(&self, output: &AssessedOutput) -> bool {
        let Some((quantity, component)) = self.number.filter(|_| self.statistic.is_none()) else {
            return false;
        };
        let read = match output.projection.map(|projection| projection.component()) {
            // The real part or the phase of a complex value is not the modulus a view shows.
            Some(None) => return false,
            Some(component) => component,
            None => None,
        };
        let mises = read == Some(ObservationComponent::VonMises)
            && output.quantity == ObservationQuantity::Stress;
        if mises {
            return quantity == ObservationQuantity::VonMisesStress;
        }
        // The magnitude of a complex scalar is the scalar's own number in a view.
        let whole = component.is_none() && read == Some(ObservationComponent::Magnitude);
        quantity == output.quantity && (component == read || whole)
    }

    /// The number a view of the field shows when no component is picked.
    pub fn unpicked(field: &AnalysisFieldDescriptor) -> Option<Self> {
        let shown = ShownComponent::of(field, is_complex(field), None).ok()?;
        Some(Self::of(&shown))
    }
}

/// The field a legend colours: its run field id and where its values sit.
#[derive(Debug, Clone, Copy)]
pub struct ShownField<'a> {
    pub field_id: &'a str,
    pub location: AnalysisFieldLocation,
    /// The state the drawn values belong to, in a frequency study.
    pub frequency: Option<DrawnFrequency>,
}

/// The one frequency a picture of a frequency study shows.
#[derive(Debug, Clone, Copy)]
pub struct DrawnFrequency {
    pub hertz: f64,
    /// The field's extremes there, in the field's unit; without them the legend's range counts.
    pub extremes: Option<(f64, f64)>,
}

/// Whether the result of `assessment` may stand beside values drawn at the frequency `hertz`,
/// whose extremes are `drawn` (canonical). A result at another frequency may not. One reduced
/// over the frequencies may, unless it meets a bound the drawn values break: it then rests on
/// other frequencies or on another part of the body.
fn belongs_to_frequency(
    assessment: &PublishedStudyAssessment,
    hertz: f64,
    drawn: (f64, f64),
) -> bool {
    let Some(evidence) = &assessment.evidence else {
        return false;
    };
    if evidence.sample == Some(RecoveredFieldSample::FrequencyHertz(hertz)) {
        return true;
    }
    // Only a reduction over a history reads no single run field.
    if evidence.source_field_id.is_some() {
        return false;
    }
    let (minimum, maximum) = match &assessment.definition.rule {
        AssessmentRule::Function { .. } => return false,
        rule => rule.bounds(),
    };
    let broken = minimum.is_some_and(|bound| drawn.0 < *bound.canonical_values())
        || maximum.is_some_and(|bound| drawn.1 > *bound.canonical_values());
    !(broken && assessment.result.status == AssessmentStatus::Passed)
}

/// How a title names a frequency.
pub fn frequency_label(hertz: f64) -> String {
    if hertz != 0.0 && !(0.01..100_000.0).contains(&hertz) {
        format!("{hertz:.3e} Hz")
    } else {
        format!("{hertz:.2} Hz")
    }
}

/// Write `legend` (built in `field_unit`) in the display unit and precision of `terms`, convert
/// its range, overflow values and limit to that unit, and state the result against the tightest
/// assessment bound of the shown quantity, in the line publication also writes on each
/// assessment. Returns the display unit when it differs from `field_unit`.
///
/// `drawn` is the coloured field and `locate` gives a run field's location. The assessment line
/// names where its result is evaluated (the location of the field the assessment reads); when
/// the legend colours another location of the quantity, its label names that location too.
pub fn present(
    legend: &mut GeometrySceneScalarLegend,
    field_unit: &str,
    terms: &FieldLegendTerms,
    drawn: Option<ShownField<'_>>,
    locate: &dyn Fn(&str) -> Option<AnalysisFieldLocation>,
) -> Result<Option<String>, String> {
    let Ok(field) = parse_unit_expression(field_unit) else {
        return Ok(None);
    };
    let display = terms.display.as_ref();
    let (symbol, unit) = display
        .and_then(|display| display.unit.as_deref())
        .and_then(|symbol| {
            let unit = parse_unit_expression(symbol).ok()?;
            (unit.dimension() == field.dimension()).then(|| (symbol.to_string(), unit))
        })
        .unwrap_or_else(|| (field_unit.to_string(), field));
    let shown = |value: f64| -> Result<f64, String> {
        let canonical = field.to_canonical(value).map_err(|e| e.to_string())?;
        unit.from_canonical(canonical).map_err(|e| e.to_string())
    };
    let frequency = drawn.as_ref().and_then(|drawn| drawn.frequency);
    let frequency = frequency
        .map(|DrawnFrequency { hertz, extremes }| -> Result<_, String> {
            let (low, high) = extremes.unwrap_or((legend.minimum, legend.maximum));
            let canonical = |value: f64| field.to_canonical(value).map_err(|e| e.to_string());
            Ok((hertz, (canonical(low)?, canonical(high)?)))
        })
        .transpose()?;
    legend.minimum = shown(legend.minimum)?;
    legend.maximum = shown(legend.maximum)?;
    legend.below = legend.below.map(shown).transpose()?;
    legend.above = legend.above.map(shown).transpose()?;
    legend.unit = symbol.clone();
    legend.precision = display.and_then(|display| display.precision);
    // The bound the run comes closest to (or breaks furthest); without a result, the first.
    let tightest = tightest(
        terms
            .assessments
            .iter()
            .filter(|assessment| {
                frequency
                    .is_none_or(|(hertz, drawn)| belongs_to_frequency(assessment, hertz, drawn))
            })
            .flat_map(|assessment| bounds_of(assessment, field.dimension())),
    );
    if let Some(bound) = tightest {
        let assessed = bound.source_field_id.and_then(|id| Some((id, locate(id)?)));
        if let (Some(drawn), Some((assessed_id, assessed_location))) = (drawn, assessed) {
            if drawn.field_id != assessed_id && drawn.location != assessed_location {
                if let Some((_, label)) = location_names(drawn.location) {
                    legend.label = format!("{}, {label}", legend.label);
                }
            }
        }
        let location = assessed
            .and_then(|(_, location)| location_names(location))
            .map(|(name, _)| name);
        let (limit, line) = bound_line(
            &bound,
            &symbol,
            &unit,
            legend.precision.unwrap_or(3),
            location,
        )?;
        legend.limit = Some(limit);
        legend.note = Some(line);
    }
    Ok((symbol != field_unit).then_some(symbol))
}

/// The colour scale of a field scene.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScalarScale {
    /// The field's true extremes when known, such as [`super::extrema::field_extrema`]; the drawn
    /// samples widen them. Without them the drawn samples give them.
    pub extremes: Option<(f64, f64)>,
    /// A fixed colour range the study sets (`display <output> { range = … }`), canonical. The
    /// legend shows it, values outside it take the end colours, and the legend states the true
    /// extremes beyond it ([`GeometrySceneScalarLegend::above`] and `below`).
    pub fixed: Option<(f64, f64)>,
}

/// Mark `legend`, drawn over a study's fixed range, as such and state the field's true
/// `extremes` that lie outside it (canonical, like the legend's range at this point).
pub fn mark_fixed_range(legend: &mut GeometrySceneScalarLegend, extremes: (f64, f64)) {
    legend.range_source = ScalarRangeSource::Study;
    legend.below = (extremes.0 < legend.minimum).then_some(extremes.0);
    legend.above = (extremes.1 > legend.maximum).then_some(extremes.1);
}

impl ScalarScale {
    /// The scale over the field's `extremes` (when known), with no fixed range.
    pub fn of_extremes(extremes: Option<(f64, f64)>) -> Self {
        Self {
            extremes,
            fixed: None,
        }
    }
}

impl super::SceneStats {
    /// These stats with the study's fixed range from `terms`.
    pub(super) fn with_terms(mut self, terms: &FieldLegendTerms) -> Self {
        self.scale.fixed = terms.fixed_range();
        self.fixed_deformation = terms
            .display
            .as_ref()
            .and_then(|display| display.deformation);
        self
    }
}

/// The unit a mode shape's legend reads in.
pub const RELATIVE_AMPLITUDE_UNIT: &str = "relative";

/// The legend title of mode `mode_number` (one-based) of a run's mode shapes.
pub fn mode_amplitude_label(mode_number: usize) -> String {
    format!("Mode {mode_number} relative amplitude")
}

/// Write a mode shape's `legend` as its relative amplitude, titled `label`. An eigenvector's
/// amplitude is a normalization, not a physical value, so the legend reads against the shape's
/// `peak` (the drawn values' own largest amount without one), with no unit, study range or limit.
/// A component of the shape is given the peak of the whole shape: a mode that moves along y alone
/// then reads zero along x and z. Returns the factor that took the drawn values to the legend's
/// scale. The snapshot posters and the live result view both call this.
pub fn present_relative_amplitude(
    legend: &mut GeometrySceneScalarLegend,
    label: String,
    peak: Option<f64>,
) -> Result<f64, String> {
    let peak = peak.unwrap_or(legend.maximum.max(-legend.minimum));
    if !(peak.is_finite() && peak > 0.0) {
        return Err("mode shape has no nonzero amplitude".into());
    }
    let scale = 1.0 / peak;
    legend.label = label;
    legend.unit = RELATIVE_AMPLITUDE_UNIT.into();
    legend.minimum /= peak;
    legend.maximum /= peak;
    Ok(scale)
}

/// [`present`] the scalar legend of a scene's `overlay`, drawn in `field_unit`, when it has one.
pub fn present_overlay(
    overlay: &mut runmat_plot::geometry_scene::GeometrySceneOverlay,
    field_unit: Option<&str>,
    terms: &FieldLegendTerms,
    shown: Option<ShownField<'_>>,
    locate: &dyn Fn(&str) -> Option<AnalysisFieldLocation>,
) -> Result<(), String> {
    if let (Some(legend), Some(unit)) = (overlay.scalar_legend.as_mut(), field_unit) {
        present(legend, unit, terms, shown, locate)?;
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests;
