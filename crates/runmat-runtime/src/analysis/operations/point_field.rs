//! Shared reading for the point operations, `fea.results_probe` and `fea.results_extrema`: one
//! selected field's stored values (saved pages or the current session's run), the run's solver
//! mesh, component selection and the operations' error envelope.
use super::super::*;
use runmat_analysis_core::{AnalysisFieldValues, ComplexRepresentation, FieldOrdinal};
use runmat_analysis_fea::results::field::RecoveredFieldSample;
use std::collections::VecDeque;

mod mesh;
pub(super) use mesh::PointMesh;

/// Logical values (complex values count once) read per saved field page.
const PAGE_VALUES: usize = ANALYSIS_FIELD_DEFAULT_PAGE_SIZE;
/// Pages a probe keeps decoded: 64 x 4,096 values, 4 MiB with imaginary parts.
const CACHED_PAGES: usize = 64;

/// The operation a point read answers for: its name, version and error-code prefix.
pub(super) const ANALYSIS_RESULTS_PROBE_OPERATION: &str = "fea.results_probe";
pub(super) const ANALYSIS_RESULTS_PROBE_OP_VERSION: &str = "fea.results_probe/v1";
pub(super) const ANALYSIS_RESULTS_EXTREMA_OPERATION: &str = "fea.results_extrema";
pub(super) const ANALYSIS_RESULTS_EXTREMA_OP_VERSION: &str = "fea.results_extrema/v1";

#[derive(Clone, Copy)]
pub(super) struct PointOperation {
    pub name: &'static str,
    pub version: &'static str,
    pub code_prefix: &'static str,
}

pub(super) const PROBE: PointOperation = PointOperation {
    name: ANALYSIS_RESULTS_PROBE_OPERATION,
    version: ANALYSIS_RESULTS_PROBE_OP_VERSION,
    code_prefix: "RM.FEA.RESULTS_PROBE",
};

pub(super) const EXTREMA: PointOperation = PointOperation {
    name: ANALYSIS_RESULTS_EXTREMA_OPERATION,
    version: ANALYSIS_RESULTS_EXTREMA_OP_VERSION,
    code_prefix: "RM.FEA.RESULTS_EXTREMA",
};

/// A refusal before it is put in an envelope.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PointError {
    pub code: &'static str,
    pub error_type: OperationErrorType,
    pub retryable: bool,
    pub message: String,
    pub details: BTreeMap<String, String>,
}

impl PointError {
    pub fn input(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            error_type: OperationErrorType::Input,
            retryable: false,
            message: message.into(),
            details: BTreeMap::new(),
        }
    }

    pub fn internal(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            error_type: OperationErrorType::Internal,
            retryable: true,
            message: message.into(),
            details: BTreeMap::new(),
        }
    }

    pub fn with(mut self, key: &str, value: impl ToString) -> Self {
        self.details.insert(key.to_string(), value.to_string());
        self
    }

    pub fn envelope(
        self,
        operation: PointOperation,
        context: &OperationContext,
    ) -> OperationErrorEnvelope {
        let code = format!("{}.{}", operation.code_prefix, self.code);
        operation_error(
            operation.name,
            operation.version,
            context,
            OperationErrorSpec {
                error_code: &code,
                error_type: self.error_type,
                retryable: self.retryable,
                severity: OperationErrorSeverity::Error,
            },
            self.message,
            self.details,
        )
    }
}

/// Answer a saved-results point operation from one consistent snapshot of the result store.
pub(super) fn with_saved_results<T>(
    operation: PointOperation,
    context: &OperationContext,
    run_id: &str,
    read: impl FnOnce() -> Result<T, OperationErrorEnvelope>,
) -> Result<T, OperationErrorEnvelope> {
    storage::with_result_reads(read).map_err(|error| {
        PointError::internal(
            "ARTIFACT_STORE_FAILED",
            format!("failed to open the saved FEA results: {error}"),
        )
        .with("run_id", run_id)
        .envelope(operation, context)
    })?
}

enum FieldValues {
    Saved {
        run_id: String,
        selection: AnalysisFieldSelection,
        cache: RefCell<PageCache>,
    },
    Session(Vec<[f64; 2]>),
}

#[derive(Default)]
struct PageCache {
    pages: HashMap<usize, Vec<[f64; 2]>>,
    order: VecDeque<usize>,
}

/// One selected field: its typed description and its values as (real, imaginary) pairs, entity
/// major (`entity * components + component`).
pub(super) struct SelectedField {
    pub field_id: String,
    pub quantity: runmat_analysis_core::ObservationQuantity,
    pub unit: String,
    pub location: AnalysisFieldLocation,
    pub value_shape: runmat_analysis_core::ObservationValueShape,
    pub components: usize,
    pub entity_count: usize,
    pub complex: bool,
    /// The statistic the values are; `None` when they are one state of the solution.
    pub statistic: Option<runmat_analysis_core::FieldStatistic>,
    /// The second side's values, of a run whose joints have a temperature on each side.
    pub second_side: Option<Box<SecondSideField>>,
    values: FieldValues,
}

/// The values on the second side of a run's joints and the bodies that lie there.
pub(super) struct SecondSideField {
    pub field: SelectedField,
    pub bodies: Vec<runmat_meshing_core::PersistentEntityId>,
}

/// The state of mode `mode`, or without one the state a view shows of the field.
fn selection(
    run_id: &str,
    field_id: &str,
    mode: Option<usize>,
) -> Result<AnalysisFieldSelection, PointError> {
    if let Some(mode) = mode {
        let sample = Some(RecoveredFieldSample::ModeIndex(mode));
        return Ok(AnalysisFieldSelection::new(field_id, sample));
    }
    shown_frequency::shown_selection(run_id, field_id).map_err(|error| {
        PointError::internal(
            "FIELD_ARTIFACT_FAILED",
            format!("failed to load FEA field artifact: {error}"),
        )
        .with("run_id", run_id)
        .with("field_id", field_id)
    })
}

fn page_pairs(values: AnalysisFieldPageValues) -> Vec<[f64; 2]> {
    match values {
        AnalysisFieldPageValues::Real(values) => values.into_iter().map(|v| [v, 0.0]).collect(),
        AnalysisFieldPageValues::ComplexInterleaved(values) => values
            .chunks_exact(2)
            .map(|pair| [pair[0], pair[1]])
            .collect(),
    }
}

fn read_saved_page(
    run_id: &str,
    selection: &AnalysisFieldSelection,
    offset: usize,
) -> Result<AnalysisFieldPageResult, PointError> {
    let field_id = selection.field_id.as_str();
    let lookup = storage::load_field_page(
        run_id,
        selection,
        AnalysisFieldRequestOptions {
            offset: Some(offset),
            limit: Some(PAGE_VALUES),
        },
    )
    .map_err(|error| {
        PointError::internal(
            "FIELD_ARTIFACT_FAILED",
            format!("failed to load FEA field artifact: {error}"),
        )
        .with("run_id", run_id)
        .with("field_id", field_id)
    })?;
    match lookup {
        storage::AnalysisFieldPageLookup::Page(page) => Ok(*page),
        storage::AnalysisFieldPageLookup::RunNotFound => Err(PointError::input(
            "RUN_NOT_FOUND",
            format!("FEA run_id '{run_id}' was not found"),
        )
        .with("run_id", run_id)),
        storage::AnalysisFieldPageLookup::FieldNotFound => Err(PointError::input(
            "FIELD_NOT_FOUND",
            format!("requested FEA field '{field_id}' was not produced by run"),
        )
        .with("run_id", run_id)
        .with("requested_field", field_id)),
        storage::AnalysisFieldPageLookup::FieldSelectionAmbiguous(available) => {
            Err(PointError::input(
                "FIELD_AMBIGUOUS",
                format!("requested FEA field '{field_id}' matches more than one produced field"),
            )
            .with("requested_field", field_id)
            .with("available_fields", available.join(",")))
        }
        storage::AnalysisFieldPageLookup::SampleSelectionRequired(samples) => {
            Err(PointError::input(
                "SAMPLE_REQUIRED",
                format!(
                    "requested FEA field '{field_id}' has more than one published sample; give `mode`"
                ),
            )
            .with("requested_field", field_id)
            .with(
                "available_samples",
                serde_json::to_string(&samples).unwrap_or_default(),
            ))
        }
        storage::AnalysisFieldPageLookup::SampleNotFound => Err(PointError::input(
            "SAMPLE_NOT_FOUND",
            format!("requested mode was not produced for FEA field '{field_id}'"),
        )
        .with("requested_field", field_id)),
    }
}

fn supported_location(field_id: &str, location: AnalysisFieldLocation) -> Result<(), PointError> {
    match location {
        AnalysisFieldLocation::Node
        | AnalysisFieldLocation::Element
        | AnalysisFieldLocation::IntegrationPoint => Ok(()),
        other => Err(PointError::input(
            "LOCATION_UNSUPPORTED",
            format!(
                "field '{field_id}' lives at {}; point reads take node, element and integration-point fields",
                serde_json::to_string(&other).unwrap_or_default().trim_matches('"')
            ),
        )
        .with("requested_field", field_id)),
    }
}

impl SelectedField {
    /// The field `field_id` (the sample of mode `mode`) of the saved run `run_id`.
    pub fn saved(run_id: &str, field_id: &str, mode: Option<usize>) -> Result<Self, PointError> {
        let mut selected = Self::saved_values(run_id, field_id, mode)?;
        let side = second_side::of_run(run_id).map_err(|error| {
            PointError::internal(
                "FIELD_ARTIFACT_FAILED",
                format!("failed to load FEA field artifact: {error}"),
            )
            .with("run_id", run_id)
            .with("field_id", field_id)
        })?;
        let companion = side.as_ref().and_then(|side| side.companion_of(field_id));
        if let Some(second) = companion {
            let field = Self::saved_values(run_id, second, mode)?;
            let bodies = side.as_ref().map_or(Vec::new(), |side| side.bodies.clone());
            selected.second_side = Some(Box::new(SecondSideField { field, bodies }));
        }
        Ok(selected)
    }

    fn saved_values(run_id: &str, field_id: &str, mode: Option<usize>) -> Result<Self, PointError> {
        let selection = selection(run_id, field_id, mode)?;
        let first = read_saved_page(run_id, &selection, 0)?;
        let descriptor = &first.descriptor;
        supported_location(field_id, descriptor.location)?;
        let complex = matches!(first.values, AnalysisFieldPageValues::ComplexInterleaved(_));
        let mut cache = PageCache::default();
        cache.order.push_back(0);
        let field = Self {
            field_id: first.field_id.clone(),
            quantity: descriptor.layout.quantity,
            unit: descriptor.unit.clone().unwrap_or_default(),
            location: descriptor.location,
            value_shape: descriptor.layout.value_shape.clone(),
            components: descriptor.component_count.unwrap_or(1).max(1),
            entity_count: descriptor.entity_count,
            complex,
            statistic: descriptor.layout.statistic,
            second_side: None,
            values: FieldValues::Saved {
                run_id: run_id.to_string(),
                selection,
                cache: RefCell::new(cache),
            },
        };
        if let FieldValues::Saved { cache, .. } = &field.values {
            cache.borrow_mut().pages.insert(0, page_pairs(first.values));
        }
        Ok(field)
    }

    /// The field `field_id` (the state of mode `mode`) of a run held by the current session.
    pub fn session(
        run_result: &AnalysisRunResult,
        field_id: &str,
        mode: Option<usize>,
    ) -> Result<Self, PointError> {
        let mut selected = Self::session_values(run_result, field_id, mode)?;
        let side = run_result
            .render_topology
            .iter()
            .flat_map(|topology| &topology.meshes)
            .find_map(|mesh| mesh.second_side.as_ref());
        if let Some((side, second)) = side.and_then(|s| Some((s, s.companion_of(field_id)?))) {
            let field = Self::session_values(run_result, second, mode)?;
            let bodies = side.bodies.clone();
            selected.second_side = Some(Box::new(SecondSideField { field, bodies }));
        }
        Ok(selected)
    }

    fn session_values(
        run_result: &AnalysisRunResult,
        field_id: &str,
        mode: Option<usize>,
    ) -> Result<Self, PointError> {
        let mut matches = collect_analysis_result_fields(run_result)
            .into_iter()
            .filter(|field| field.field_id == field_id)
            .filter(|field| {
                mode.is_none_or(|mode| field.layout.ordinal == FieldOrdinal::Mode(mode))
            })
            .collect::<Vec<_>>();
        let field = match matches.len() {
            0 if mode.is_some() => {
                return Err(PointError::input(
                    "SAMPLE_NOT_FOUND",
                    format!("requested mode was not produced for FEA field '{field_id}'"),
                )
                .with("requested_field", field_id))
            }
            0 => {
                return Err(PointError::input(
                    "FIELD_NOT_FOUND",
                    format!("requested FEA field '{field_id}' was not produced by run"),
                )
                .with("run_id", &run_result.run_id)
                .with("requested_field", field_id))
            }
            1 => matches.remove(0),
            _ => {
                return Err(PointError::input(
                    "SAMPLE_REQUIRED",
                    format!(
                        "requested FEA field '{field_id}' has more than one published state; give `mode`"
                    ),
                )
                .with("requested_field", field_id))
            }
        };
        let descriptor = AnalysisFieldDescriptor::from_field(&field);
        supported_location(field_id, descriptor.location)?;
        let complex = field.layout.representation == ComplexRepresentation::Complex;
        let AnalysisFieldValues::HostF64(values) = field.values else {
            return Err(PointError::input(
                "FIELD_UNAVAILABLE",
                format!("field '{field_id}' is held on a device and has no host values"),
            ));
        };
        let pairs = if complex {
            values.chunks_exact(2).map(|p| [p[0], p[1]]).collect()
        } else {
            values.into_iter().map(|v| [v, 0.0]).collect()
        };
        Ok(Self {
            field_id: field.field_id,
            quantity: descriptor.layout.quantity,
            unit: descriptor.unit.unwrap_or_default(),
            location: descriptor.location,
            value_shape: descriptor.layout.value_shape.clone(),
            components: descriptor.component_count.unwrap_or(1).max(1),
            entity_count: descriptor.entity_count,
            complex,
            statistic: descriptor.layout.statistic,
            second_side: None,
            values: FieldValues::Session(pairs),
        })
    }

    /// The field the cells on the second side of a joint read, or this one for the first side.
    pub fn seen_by(&self, on_second_side: bool) -> &Self {
        let second = self.second_side.as_ref().map(|side| &side.field);
        second_side::seen_by(self, second, on_second_side)
    }

    /// The value set of one entity.
    pub fn entity(&self, entity: usize) -> Result<Vec<[f64; 2]>, PointError> {
        let start = entity * self.components;
        let end = start + self.components;
        if entity >= self.entity_count {
            return Err(PointError::internal(
                "FIELD_ARTIFACT_FAILED",
                format!("field '{}' has no entity {entity}", self.field_id),
            ));
        }
        match &self.values {
            FieldValues::Session(values) => {
                values.get(start..end).map(<[_]>::to_vec).ok_or_else(|| {
                    PointError::internal(
                        "FIELD_ARTIFACT_FAILED",
                        format!("field '{}' is shorter than its layout", self.field_id),
                    )
                })
            }
            FieldValues::Saved {
                run_id,
                selection,
                cache,
            } => {
                let mut out = Vec::with_capacity(self.components);
                for index in start..end {
                    let page_start = index / PAGE_VALUES * PAGE_VALUES;
                    let mut cache = cache.borrow_mut();
                    if !cache.pages.contains_key(&page_start) {
                        let page = read_saved_page(run_id, selection, page_start)?;
                        if cache.pages.len() >= CACHED_PAGES {
                            if let Some(oldest) = cache.order.pop_front() {
                                cache.pages.remove(&oldest);
                            }
                        }
                        cache.order.push_back(page_start);
                        cache.pages.insert(page_start, page_pairs(page.values));
                    }
                    let value = cache.pages[&page_start]
                        .get(index - page_start)
                        .copied()
                        .ok_or_else(|| {
                            PointError::internal(
                                "FIELD_ARTIFACT_FAILED",
                                format!("field '{}' page is incomplete", self.field_id),
                            )
                        })?;
                    out.push(value);
                }
                Ok(out)
            }
        }
    }

    /// Visit every entity's value set in order, reading saved pages once each.
    pub fn scan(
        &self,
        mut visit: impl FnMut(usize, &[[f64; 2]]) -> Result<(), PointError>,
    ) -> Result<(), PointError> {
        let total = self.entity_count * self.components;
        let mut emit = |values: &[[f64; 2]], first_value: usize| -> Result<(), PointError> {
            if !first_value.is_multiple_of(self.components)
                || !values.len().is_multiple_of(self.components)
            {
                return Err(PointError::internal(
                    "FIELD_ARTIFACT_FAILED",
                    format!("field '{}' page splits a value set", self.field_id),
                ));
            }
            for (offset, set) in values.chunks_exact(self.components).enumerate() {
                visit(first_value / self.components + offset, set)?;
            }
            Ok(())
        };
        match &self.values {
            FieldValues::Session(values) => {
                if values.len() < total {
                    return Err(PointError::internal(
                        "FIELD_ARTIFACT_FAILED",
                        format!("field '{}' is shorter than its layout", self.field_id),
                    ));
                }
                emit(&values[..total], 0)
            }
            FieldValues::Saved {
                run_id, selection, ..
            } => {
                // Pages hold whole value sets: read a multiple of the component count each time.
                let step = (PAGE_VALUES / self.components).max(1) * self.components;
                let mut offset = 0;
                while offset < total {
                    let page = storage::load_field_page(
                        run_id,
                        selection,
                        AnalysisFieldRequestOptions {
                            offset: Some(offset),
                            limit: Some(step.min(total - offset)),
                        },
                    )
                    .map_err(|error| {
                        PointError::internal(
                            "FIELD_ARTIFACT_FAILED",
                            format!("failed to load FEA field artifact: {error}"),
                        )
                    })?;
                    let storage::AnalysisFieldPageLookup::Page(page) = page else {
                        return Err(PointError::internal(
                            "FIELD_ARTIFACT_FAILED",
                            format!("field '{}' page disappeared", self.field_id),
                        ));
                    };
                    let values = page_pairs(page.values);
                    if values.is_empty() || page.offset != offset {
                        return Err(PointError::internal(
                            "FIELD_ARTIFACT_FAILED",
                            format!("field '{}' page is incomplete", self.field_id),
                        ));
                    }
                    emit(&values, offset)?;
                    offset += values.len();
                }
                Ok(())
            }
        }
    }
}

/// What a point read returns from one value set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Reduction {
    /// The three components of a vector (`all`).
    Vector,
    /// The Euclidean norm of a vector (the modulus of a complex vector).
    Magnitude,
    /// One stored component: its real value, or its modulus for a complex field.
    Component(usize),
    /// A scalar of a real symmetric tensor (von Mises, a principal value, trace, hydrostatic).
    Tensor(runmat_analysis_core::ObservationComponent),
}

/// The reduction a request's `component` asks for: a vector defaults to its magnitude, a
/// symmetric tensor to von Mises, and a scalar ignores the component. `allow_all` admits `all`
/// on a vector (the probe returns its three components). A field of statistics has no
/// combination that needs its components at one moment (see [`undefined_combination`]).
pub(super) fn reduction(
    field: &SelectedField,
    component: Option<AnalysisResultsComponent>,
    allow_all: bool,
) -> Result<Reduction, PointError> {
    use runmat_analysis_core::{ObservationComponent as C, ObservationValueShape as Shape};
    use AnalysisResultsComponent::{Index, Named};
    let count = field.components;
    let shape_name = serde_json::to_string(&field.value_shape).unwrap_or_default();
    let invalid = |what: String| {
        PointError::input(
            "COMPONENT_INVALID",
            format!(
                "component {what} does not apply to field '{}' (value shape {shape_name}, {count} stored component(s))",
                field.field_id
            ),
        )
        .with("requested_field", &field.field_id)
        .with("component_count", count)
        .with("value_shape", shape_name.trim_matches('"'))
    };
    let named = |component: C| serde_json::to_string(&component).unwrap_or_default();
    if count == 1 {
        return Ok(Reduction::Component(0));
    }
    let vector = count == 3;
    let symmetric = count == 6 && field.value_shape == Shape::SymmetricTensor3;
    let asked = match component {
        None if vector => Some(C::Magnitude),
        None if symmetric => Some(C::VonMises),
        Some(Named(named)) => Some(named),
        _ => None,
    };
    if let Some(message) = asked.and_then(|asked| undefined_combination(field, asked)) {
        let code = match component {
            None => "COMPONENT_REQUIRED",
            Some(_) => "COMPONENT_INVALID",
        };
        return Err(PointError::input(code, message)
            .with("requested_field", &field.field_id)
            .with("component_count", count));
    }
    match component {
        None if vector => Ok(Reduction::Magnitude),
        None if symmetric && !field.complex => Ok(Reduction::Tensor(C::VonMises)),
        None => Err(PointError::input(
            "COMPONENT_REQUIRED",
            format!(
                "field '{}' has {count} stored components per value; give `component`",
                field.field_id
            ),
        )
        .with("requested_field", &field.field_id)
        .with("component_count", count)),
        Some(Index(index)) if index < count => Ok(Reduction::Component(index)),
        Some(Index(index)) => Err(invalid(format!("index {index}"))),
        Some(Named(C::All)) if vector && allow_all => Ok(Reduction::Vector),
        Some(Named(C::Magnitude)) if vector => Ok(Reduction::Magnitude),
        Some(Named(C::X)) if vector => Ok(Reduction::Component(0)),
        Some(Named(C::Y)) if vector => Ok(Reduction::Component(1)),
        Some(Named(C::Z)) if vector => Ok(Reduction::Component(2)),
        Some(Named(
            component @ (C::VonMises
            | C::MaximumPrincipal
            | C::MinimumPrincipal
            | C::Trace
            | C::Hydrostatic),
        )) if symmetric && !field.complex => Ok(Reduction::Tensor(component)),
        Some(Named(component)) => Err(invalid(named(component))),
    }
}

/// Why `component` cannot be formed from a field of statistics, or `None` when it can.
///
/// Each component of a statistic is combined over the modes or the spectrum on its own and is
/// never negative, so the six components of a tensor are not a tensor at one moment and have no
/// invariants. A root-mean-square or envelope vector keeps its magnitude: the root of the sum
/// of its squared components is the statistic of the magnitude, or bounds it. The components of
/// a variance are squares already, so the root of the sum of their squares means nothing.
fn undefined_combination(
    field: &SelectedField,
    component: runmat_analysis_core::ObservationComponent,
) -> Option<String> {
    use runmat_analysis_core::{
        FieldStatistic, ObservationComponent as C, ObservationQuantity, ObservationValueShape,
    };
    let statistic = field.statistic?;
    if field.value_shape == ObservationValueShape::SymmetricTensor3 {
        let strain = field.quantity == ObservationQuantity::Strain;
        let of = if strain { "strain" } else { "stress" };
        let asked = match component {
            C::VonMises if strain => "equivalent strain".to_string(),
            C::VonMises => "von Mises stress".to_string(),
            C::MaximumPrincipal => format!("maximum principal {of}"),
            C::MinimumPrincipal => format!("minimum principal {of}"),
            C::Trace => format!("the trace of the {of}"),
            C::Hydrostatic => format!("hydrostatic {of}"),
            _ => return None,
        };
        return Some(format!(
            "RunMat can't work out {asked} from this field, because its components were combined \
             separately and have no signs. Choose one of the six components."
        ));
    }
    (component == C::Magnitude && field.components == 3 && statistic == FieldStatistic::Variance)
        .then(|| {
            "RunMat can't work out a magnitude from this field, because its values are variances. \
             Choose one of the three components."
                .to_string()
        })
}

impl SelectedField {
    fn part(&self, value: [f64; 2]) -> f64 {
        if self.complex {
            value[0].hypot(value[1])
        } else {
            value[0]
        }
    }

    /// One number from a value set (`Vector` gives its magnitude).
    pub fn scalar(&self, set: &[[f64; 2]], reduction: Reduction) -> f64 {
        match reduction {
            Reduction::Component(index) => self.part(set[index]),
            Reduction::Magnitude | Reduction::Vector => set
                .iter()
                .map(|[re, im]| re * re + im * im)
                .sum::<f64>()
                .sqrt(),
            Reduction::Tensor(component) => {
                let tensor: [f64; 6] = std::array::from_fn(|k| set[k][0]);
                runmat_analysis_fea::results::observation::symmetric_tensor_scalar(
                    self.quantity,
                    tensor,
                    component,
                )
                .unwrap_or(f64::NAN)
            }
        }
    }

    pub fn quantity_value(
        &self,
        set: &[[f64; 2]],
        reduction: Reduction,
    ) -> AnalysisResultsProbeQuantity {
        match reduction {
            Reduction::Vector => {
                AnalysisResultsProbeQuantity::Vector([0, 1, 2].map(|axis| self.part(set[axis])))
            }
            other => AnalysisResultsProbeQuantity::Scalar(self.scalar(set, other)),
        }
    }
}
