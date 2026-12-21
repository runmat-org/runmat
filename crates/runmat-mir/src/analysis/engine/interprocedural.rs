use std::collections::{BTreeMap, BTreeSet};

use runmat_hir::{FunctionArgumentValidation, FunctionId};
use runmat_types::{
    standard, CertaintyFact, ClassIdentity, DynamicReason, FactJoin, FunctionArgDim,
    FunctionArgValidator, NumericClass, NumericDomain, NumericFact, ShapeFact, StorageFact,
    ValueFact, ValueKindFact,
};

use crate::{MirAssembly, MirBody};

use super::{call_graph, flow};
use crate::analysis::inference::FunctionSummary;

pub(super) const MAX_SUMMARY_UPDATES: usize = 24;

#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct ProgramAnalysis {
    pub summaries: BTreeMap<FunctionId, FunctionSummary>,
    pub parameters: BTreeMap<FunctionId, Vec<ValueFact>>,
    pub captures: BTreeMap<FunctionId, Vec<ValueFact>>,
    pub nonconverged: BTreeSet<FunctionId>,
    pub widened: BTreeSet<FunctionId>,
    pub diagnostics: Vec<crate::MirDiagnostic>,
}

/// Caller ordinals in the same order as the body's lexical parameter facts.
/// `None` represents the variadic cell, whose contents are not one argument.
pub(super) struct OrderedParameterPositions {
    fixed: usize,
    minimum: usize,
    variadic: bool,
    ordinals: Vec<Option<usize>>,
}

impl OrderedParameterPositions {
    pub(super) fn for_function(assembly: &MirAssembly, function: FunctionId) -> Option<Self> {
        let layout = assembly.retained_ordered_function_inputs(function).ok()??;
        let targets = layout.targets();
        let positions: BTreeMap<_, _> = targets
            .bound_positions()
            .map(|(ordinal, local)| (local, ordinal))
            .collect();
        let ordinals = layout
            .body()
            .locals
            .iter()
            .filter(|local| matches!(local.kind, crate::MirLocalKind::Parameter))
            .map(|local| positions.get(&local.id).copied())
            .collect();
        Some(Self {
            fixed: targets.fixed().len(),
            minimum: targets.minimum_fixed(),
            variadic: targets.varargin().is_some(),
            ordinals,
        })
    }

    fn admits(&self, call: &flow::CallObservation) -> bool {
        call.complete_arguments
            && call.arguments.len() >= self.minimum
            && (self.variadic || call.arguments.len() <= self.fixed)
    }

    pub(super) fn contextual_parameters(
        &self,
        call: &flow::CallObservation,
    ) -> Option<Vec<ValueFact>> {
        // Specialization needs concrete facts for every parameter. Generic
        // inference handles omitted inputs and variadic calls separately.
        if self.variadic || !self.admits(call) {
            return None;
        }
        self.ordinals
            .iter()
            .map(|ordinal| call.arguments.get((*ordinal)?).cloned())
            .collect()
    }
}

struct ObservedSummaries<'a> {
    facts: &'a BTreeMap<FunctionId, FunctionSummary>,
    reads: std::cell::RefCell<BTreeSet<FunctionId>>,
}

impl crate::analysis::inference::SummaryLookup for ObservedSummaries<'_> {
    fn get(&self, id: &FunctionId) -> Option<&FunctionSummary> {
        self.reads.borrow_mut().insert(*id);
        self.facts.get(id)
    }
}

pub(crate) fn analyze_program(assembly: &MirAssembly) -> ProgramAnalysis {
    solve::<true>(assembly)
}

#[cfg(test)]
pub(super) fn full_scan(assembly: &MirAssembly) -> ProgramAnalysis {
    solve::<false>(assembly)
}

fn solve<const INCREMENTAL: bool>(assembly: &MirAssembly) -> ProgramAnalysis {
    let externally_reachable = call_graph::externally_reachable_functions(assembly);
    let mut parameters = assembly
        .bodies
        .iter()
        .map(|(function, body)| {
            (
                *function,
                parameter_facts(
                    body,
                    assembly
                        .functions
                        .get(function)
                        .map(|value| &value.argument_validations),
                    externally_reachable.contains(function),
                ),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let declared_parameters = parameters.clone();
    let ordered_parameters: BTreeMap<_, _> = assembly
        .bodies
        .iter()
        .filter(|(_, body)| body.abi.ordered_inputs.is_some())
        .map(|(&function, _)| {
            (
                function,
                OrderedParameterPositions::for_function(assembly, function),
            )
        })
        .collect();
    let mut captures = assembly
        .bodies
        .iter()
        .map(|(function, body)| {
            (
                *function,
                body.locals
                    .iter()
                    .filter(|local| matches!(local.kind, crate::MirLocalKind::Capture))
                    .map(|_| ValueFact::never())
                    .collect(),
            )
        })
        .collect::<BTreeMap<_, Vec<_>>>();
    let graph = call_graph::call_graph(assembly);
    let components = call_graph::strongly_connected_components(&graph);
    let analysis_order = components.iter().flatten().copied().collect::<Vec<_>>();
    let mut summaries = initial_summaries(assembly);
    let mut nonconverged = BTreeSet::new();
    let mut widened = BTreeSet::new();
    let mut diagnostics = BTreeMap::new();

    // Preserve SCC order and the original update numbers. A later body
    // can consume a change this round, an earlier one on the next round.
    let mut readers = BTreeMap::<FunctionId, BTreeSet<FunctionId>>::new();
    let mut dirty = BTreeSet::new();
    let mut stabilized = false;
    for update in 0..MAX_SUMMARY_UPDATES {
        let mut changed = false;
        let mut changed_functions = BTreeSet::new();
        // Widening changes the join operation even for identical inputs.
        // Revisit every observation at that transition.
        for function in &analysis_order {
            if !dirty.remove(function) && INCREMENTAL && update != 0 && update != 4 {
                continue;
            }
            let Some(body) = assembly.bodies.get(function) else {
                continue;
            };
            let Some(program_function) = u32::try_from(function.0)
                .ok()
                .map(runmat_types::ProgramFunctionId)
            else {
                continue;
            };
            let observed = ObservedSummaries {
                facts: &summaries,
                reads: Default::default(),
            };
            let result = flow::analyze_body(
                body,
                program_function,
                parameters.get(function).map_or(&[], Vec::as_slice),
                captures.get(function).map_or(&[], Vec::as_slice),
                super::super::constructor_entry::instance_output_local(assembly, body),
                if INCREMENTAL {
                    &observed as &dyn crate::analysis::inference::SummaryLookup
                } else {
                    &summaries
                },
                if INCREMENTAL {
                    flow::FlowPurpose::Summary
                } else {
                    flow::FlowPurpose::Publish
                },
            );
            for dependency in observed.reads.into_inner() {
                readers.entry(dependency).or_default().insert(*function);
            }
            for observation in &result.calls {
                let ordered = match ordered_parameters.get(&observation.callee) {
                    Some(Some(positions)) if positions.admits(observation) => Some(positions),
                    // An expanded, invalid, or unverified call cannot identify
                    // each following caller position in an ordered declaration.
                    Some(_) => continue,
                    None => None,
                };
                if let Some(expected) = declared_parameters.get(&observation.callee) {
                    let source = assembly
                        .functions
                        .get(function)
                        .map(|metadata| metadata.source);
                    collect_argument_diagnostics(
                        observation,
                        expected,
                        ordered,
                        source,
                        &mut diagnostics,
                    );
                }
                let Some(target) = parameters.get_mut(&observation.callee) else {
                    continue;
                };
                if join_parameter_observation(target, &observation.arguments, ordered, update > 3) {
                    changed = true;
                    changed_functions.insert(observation.callee);
                    dirty.insert(observation.callee);
                    if update > 3 {
                        widened.insert(observation.callee);
                    }
                }
            }
            if propagate_capture_observations(
                assembly,
                *function,
                body,
                &result.final_state,
                &mut captures,
                &mut dirty,
                update > 3,
                &mut widened,
            ) {
                changed = true;
            }
            let next_outputs = joined_outputs(&result.return_facts);
            let current = summaries.get(function).expect("summary initialized");
            let outputs = join_output_vectors(&current.outputs, &next_outputs, update > 3);
            let next = FunctionSummary {
                outputs,
                contextual_outputs: Vec::new(),
                outputs_complete: body.abi.varargout.is_none(),
                variadic_outputs: body.abi.varargout.is_some(),
                effects: union_effects(&current.effects, &result.final_state.effects),
                capabilities: union_capabilities(
                    &current.capabilities,
                    &result.final_state.capabilities,
                ),
            };
            if current != &next {
                summaries.insert(*function, next);
                if let Some(dependents) = readers.get(function) {
                    dirty.extend(dependents.iter().copied());
                }
                changed = true;
                changed_functions.insert(*function);
                if update > 3 {
                    widened.insert(*function);
                }
            }
        }
        if !changed {
            stabilized = true;
            break;
        }
        nonconverged = changed_functions;
    }
    if stabilized {
        nonconverged.clear();
    }

    ProgramAnalysis {
        summaries,
        parameters,
        captures,
        nonconverged,
        widened,
        diagnostics: diagnostics.into_values().collect(),
    }
}

fn collect_argument_diagnostics(
    observation: &flow::CallObservation,
    expected: &[ValueFact],
    ordered: Option<&OrderedParameterPositions>,
    source: Option<runmat_types::ProgramSourceId>,
    diagnostics: &mut BTreeMap<
        (Option<runmat_types::ProgramSourceId>, usize, usize, usize),
        crate::MirDiagnostic,
    >,
) {
    for (parameter, expected) in expected.iter().enumerate() {
        let Some(index) =
            ordered.map_or(Some(parameter), |positions| positions.ordinals[parameter])
        else {
            continue;
        };
        let Some(argument) = observation.arguments.get(index) else {
            continue;
        };
        let kind_mismatch = match (&argument.kind, &expected.kind) {
            (_, ValueKindFact::Unknown | ValueKindFact::Never) => false,
            (ValueKindFact::Unknown | ValueKindFact::Never, _) => false,
            (ValueKindFact::Numeric(left), ValueKindFact::Numeric(right)) => left != right,
            (left, right) => std::mem::discriminant(left) != std::mem::discriminant(right),
        };
        let shape_mismatch = match (argument.shape.known_dims(), expected.shape.known_dims()) {
            (Some(left), Some(right)) if left.iter().chain(&right).all(Option::is_some) => {
                !argument.shape.is_proven_equivalent(&expected.shape)
            }
            _ => false,
        };
        if !kind_mismatch && !shape_mismatch {
            continue;
        }
        let span = observation
            .argument_spans
            .get(index)
            .copied()
            .unwrap_or(observation.span);
        diagnostics
            .entry((source, span.start, span.end, index))
            .or_insert_with(|| {
                let diagnostic = crate::MirDiagnostic::new(
                    "RM-MIR0012",
                    crate::MirDiagnosticSeverity::Error,
                    "argument is incompatible with the callee's arguments block",
                    span,
                )
                .with_runtime_check()
                .with_primary_label(format!(
                    "argument {} cannot satisfy its declared contract",
                    index + 1
                ))
                .with_help("pass a value with the declared class and shape")
                .with_category("argument-validation");
                match source {
                    Some(source) => diagnostic.with_source(source),
                    None => diagnostic,
                }
            });
    }
}

fn initial_summaries(assembly: &MirAssembly) -> BTreeMap<FunctionId, FunctionSummary> {
    assembly
        .bodies
        .iter()
        .map(|(function, body)| {
            (
                *function,
                FunctionSummary {
                    contextual_outputs: Vec::new(),
                    outputs: body
                        .abi
                        .fixed_outputs
                        .iter()
                        .map(|_| ValueFact::never())
                        .collect(),
                    outputs_complete: body.abi.varargout.is_none(),
                    variadic_outputs: body.abi.varargout.is_some(),
                    effects: Default::default(),
                    capabilities: Default::default(),
                },
            )
        })
        .collect()
}

fn parameter_facts(
    body: &MirBody,
    validations: Option<&Vec<FunctionArgumentValidation>>,
    externally_reachable: bool,
) -> Vec<ValueFact> {
    body.locals
        .iter()
        .filter(|local| matches!(local.kind, crate::MirLocalKind::Parameter))
        .map(|local| {
            validations
                .into_iter()
                .flatten()
                .find(|validation| Some(validation.binding) == local.binding)
                .map(validation_fact)
                .unwrap_or_else(|| {
                    if externally_reachable {
                        ValueFact::unknown(DynamicReason::RuntimeValue)
                    } else {
                        ValueFact::never()
                    }
                })
        })
        .collect()
}

fn validation_fact(validation: &FunctionArgumentValidation) -> ValueFact {
    let kind = validation
        .class_name
        .as_deref()
        .and_then(class_fact)
        .or_else(|| {
            validation.validators.iter().find_map(|validator| {
                let FunctionArgValidator::A(classes) = validator else {
                    return None;
                };
                (classes.len() == 1)
                    .then(|| class_fact(&classes[0]))
                    .flatten()
            })
        })
        .unwrap_or(ValueKindFact::Unknown);
    let shape = validation.size.as_ref().map_or_else(
        || validator_shape(&validation.validators),
        |size| {
            let dims = [&size.rows, &size.cols]
                .into_iter()
                .map(|dimension| match dimension {
                    FunctionArgDim::Any => runmat_types::DimensionFact::Unknown,
                    FunctionArgDim::Exact(value) => runmat_types::DimensionFact::Known(*value),
                })
                .collect::<Vec<_>>();
            if dims
                .iter()
                .all(|dimension| matches!(dimension, runmat_types::DimensionFact::Known(1)))
            {
                ShapeFact::Scalar
            } else {
                ShapeFact::Shaped { dims }
            }
        },
    );
    let storage = if validation
        .validators
        .iter()
        .any(|validator| matches!(validator, FunctionArgValidator::Sparse))
    {
        StorageFact::Sparse
    } else {
        match shape {
            ShapeFact::Scalar => StorageFact::Scalar,
            ShapeFact::Unknown => StorageFact::Unknown,
            _ => StorageFact::Dense,
        }
    };
    let mut fact = ValueFact::unknown(DynamicReason::RuntimeValue);
    fact.kind = kind;
    fact.shape = shape;
    fact.storage = storage;
    fact.certainty = CertaintyFact::Symbolic;
    fact
}

fn class_fact(class: &str) -> Option<ValueKindFact> {
    let identity = ClassIdentity::new(class.to_ascii_lowercase()).ok()?;
    let numeric = NumericClass::from_class_identity(&identity);
    if let Some(class) = numeric {
        return Some(ValueKindFact::Numeric(NumericFact {
            class,
            domain: NumericDomain::Real,
        }));
    }
    if identity.is(standard::LOGICAL) {
        Some(ValueKindFact::Logical)
    } else if identity.is(standard::CHAR) {
        Some(ValueKindFact::Character)
    } else if identity.is(standard::STRING) {
        Some(ValueKindFact::String)
    } else {
        None
    }
}

fn validator_shape(validators: &[FunctionArgValidator]) -> ShapeFact {
    if validators
        .iter()
        .any(|validator| matches!(validator, FunctionArgValidator::Column))
    {
        ShapeFact::Shaped {
            dims: vec![
                runmat_types::DimensionFact::Unknown,
                runmat_types::DimensionFact::Known(1),
            ],
        }
    } else if validators
        .iter()
        .any(|validator| matches!(validator, FunctionArgValidator::TextScalar))
    {
        ShapeFact::Scalar
    } else if validators
        .iter()
        .any(|validator| matches!(validator, FunctionArgValidator::Vector { .. }))
    {
        ShapeFact::Ranked { rank: 2 }
    } else {
        ShapeFact::Unknown
    }
}

fn join_parameter_observation(
    current: &mut [ValueFact],
    observed: &[ValueFact],
    ordered: Option<&OrderedParameterPositions>,
    widen: bool,
) -> bool {
    let mut changed = false;
    let unknown = ValueFact::unknown(DynamicReason::RuntimeValue);
    for (parameter, slot) in current.iter_mut().enumerate() {
        let observed = match ordered {
            Some(positions) => positions.ordinals[parameter]
                .and_then(|ordinal| observed.get(ordinal))
                .unwrap_or(&unknown),
            None => match observed.get(parameter) {
                Some(fact) => fact,
                None => break,
            },
        };
        let joined = if widen {
            runmat_types::FactWiden::widen(slot, observed)
        } else {
            slot.join(observed)
        };
        if *slot != joined {
            *slot = joined;
            changed = true;
        }
    }
    changed
}

fn propagate_capture_observations(
    assembly: &MirAssembly,
    parent: FunctionId,
    parent_body: &MirBody,
    state: &super::FlowState,
    captures: &mut BTreeMap<FunctionId, Vec<ValueFact>>,
    dirty: &mut BTreeSet<FunctionId>,
    widen: bool,
    widened: &mut BTreeSet<FunctionId>,
) -> bool {
    let mut changed = false;
    for (function, metadata) in &assembly.functions {
        let Some(target) = captures.get_mut(function) else {
            continue;
        };
        for (index, capture) in metadata.captures.iter().enumerate() {
            if capture.from_function != parent {
                continue;
            }
            let Some(source) = parent_body
                .locals
                .iter()
                .find(|local| local.binding == Some(capture.binding))
                .and_then(|local| state.locals.get(local.id.0))
                .and_then(|local| local.fact.as_ref())
            else {
                continue;
            };
            let Some(slot) = target.get_mut(index) else {
                continue;
            };
            let joined = if widen {
                runmat_types::FactWiden::widen(slot, source)
            } else {
                slot.join(source)
            };
            if *slot != joined {
                *slot = joined;
                dirty.insert(*function);
                changed = true;
                if widen {
                    widened.insert(*function);
                }
            }
        }
    }
    changed
}

pub(super) fn joined_outputs(returns: &[Vec<ValueFact>]) -> Vec<ValueFact> {
    let width = returns.iter().map(Vec::len).max().unwrap_or(0);
    (0..width)
        .map(|index| {
            returns
                .iter()
                .filter_map(|outputs| outputs.get(index))
                .cloned()
                .reduce(|left, right| left.join(&right))
                .unwrap_or_else(ValueFact::never)
        })
        .collect()
}

fn join_output_vectors(current: &[ValueFact], next: &[ValueFact], widen: bool) -> Vec<ValueFact> {
    let width = current.len().max(next.len());
    (0..width)
        .map(|index| match (current.get(index), next.get(index)) {
            (Some(left), Some(right)) if widen => runmat_types::FactWiden::widen(left, right),
            (Some(left), Some(right)) => left.join(right),
            (Some(value), None) | (None, Some(value)) => value.clone(),
            (None, None) => unreachable!(),
        })
        .collect()
}

fn union_effects(
    left: &runmat_types::EffectSet,
    right: &runmat_types::EffectSet,
) -> runmat_types::EffectSet {
    runmat_types::EffectSet(left.0.union(&right.0).copied().collect())
}

fn union_capabilities(
    left: &runmat_types::CapabilitySet,
    right: &runmat_types::CapabilitySet,
) -> runmat_types::CapabilitySet {
    runmat_types::CapabilitySet(left.0.union(&right.0).copied().collect())
}
