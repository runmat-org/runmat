//! Observe the immutable body selected by the existing semantic-call owner.
use super::*;
use runmat_runtime::context::{ProfilerLineInstructionSite, RuntimeContext, RuntimeProfilerFrame};

pub(super) fn enter_workspace(
    runtime: RuntimeContext,
    bytecode: &mut crate::interpreter::bytecode_owner::BytecodeOwner,
) -> Result<(RuntimeContext, Option<RuntimeProfilerFrame>), RuntimeError> {
    if !runtime.profiler_may_enter_frame()? {
        return Ok((runtime, None));
    }
    // Compiled script roots carry a synthetic active_function. Selected script
    // invocation arity identifies this workspace route; the actual immutable
    // BytecodeOwner still supplies identity, never the mutable marker.
    let (runtime, frame) = if runtime.invocation_arity()
        == Some(runmat_runtime::context::RuntimeInvocationArity::Script)
    {
        let definition = bytecode.profiler_script_definition(&runtime)?;
        runtime.enter_selected_profiler_script(definition)?
    } else {
        runtime.enter_unidentified_profiler_frame()?
    };
    Ok((runtime, Some(frame)))
}

pub(super) fn enter(
    runtime: RuntimeContext,
    function: usize,
    registry: &FunctionRegistry,
) -> Result<(RuntimeContext, Option<RuntimeProfilerFrame>), RuntimeError> {
    // Inactive collection performs no clock selection, metadata allocation,
    // definition issuance or source lookup. Existing call behavior stays owned
    // by the ordinary semantic invocation path below this observer.
    if !runtime.profiler_may_enter_frame()? {
        return Ok((runtime, None));
    }
    let body = registry
        .get(runmat_hir::FunctionId(function))
        .ok_or_else(|| {
            mex(
                "UndefinedSemanticFunction",
                &format!("Undefined semantic function: {function}"),
            )
        })?;
    let source = if let Some(owner) = &body.selected_source_owner {
        let source = body
            .source_id
            .and_then(crate::BytecodeSourceRef::runtime)
            .ok_or_else(|| {
                runmat_runtime::build_runtime_error(
                    "profiled semantic frame lacks its selected issued source",
                )
                .with_identifier("RunMat:Profiler:CollectionFailed")
                .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                .with_source(runmat_runtime::context::ProfilerCollectorError::InvalidSemanticSource)
                .build()
            })?;
        Some((owner.clone(), source))
    } else {
        None
    };
    let definition = runmat_value::FunctionDefinitionOwner::issue(&body.definition_owner, function);
    let name_owner = if let Some(metadata) = definition.observation_metadata() {
        // The exact immutable definition already owns this fact (or its
        // explicit absence). Repeated calls do not rescan source membership.
        metadata
            .name_owner()
            .map(|owner| runmat_runtime::context::ProfilerNameOwnerRecipe {
                display_name: owner.display_name(),
                source_role: owner.source_role(),
                origin: owner.origin(),
                kind: owner.kind(),
            })
    } else {
        registry
            .profiler_name_owner(body.function)
            .map(
                |(kind, owner)| runmat_runtime::context::ProfilerNameOwnerRecipe {
                    display_name: &owner.display_name,
                    source_role: owner.source_role,
                    origin: owner
                        .binding_origin
                        .expect("selected declaration origin checked by registry"),
                    kind,
                },
            )
            .or_else(|| registry.profiler_script_name_owner(body.function))
    };
    use runmat_types::FunctionSourceRole;
    runtime.prepare_profiler_function_metadata(
        &definition,
        runmat_runtime::context::ProfilerFunctionMetadataRecipe {
            display_name: &body.display_name,
            qualified_binding_name: matches!(body.source_role, FunctionSourceRole::Primary)
                .then_some(body.display_name.as_str()),
            local_name: matches!(
                body.source_role,
                FunctionSourceRole::Local | FunctionSourceRole::Nested
            )
            .then_some(body.display_name.as_str()),
            source_role: body.source_role,
            class_owner: body.class_method_owner.as_ref(),
            name_owner,
        },
    )?;
    let (runtime, frame) = runtime.enter_semantic_profiler_frame(definition, source)?;
    Ok((runtime, Some(frame)))
}

/// A borrowed compiler projection follows forward PCs without a plan Vec.
/// Backedges restart only this immutable cursor, not the invocation identity.
pub(super) enum LineDefinition<'a> {
    Function(&'a std::sync::Arc<runmat_value::FunctionDefinitionOwner>),
    Script(runmat_runtime::context::ProfilerScriptDefinition),
}
impl LineDefinition<'_> {
    fn target(&self) -> runmat_runtime::context::ProfilerDefinitionTarget<'_> {
        match self {
            Self::Function(definition) => (*definition).into(),
            Self::Script(definition) => definition.into(),
        }
    }
}
#[allow(clippy::large_enum_variant)]
pub(super) enum LineSites<'a> {
    Disabled,
    Active {
        definition: LineDefinition<'a>,
        projection: crate::bytecode::StatementPcProjection<'a>,
        cursor: crate::bytecode::StatementPcRanges<'a>,
        current: Option<crate::bytecode::StatementPcRange>,
        previous: Option<usize>,
        spans: &'a [runmat_hir::Span],
    },
}
impl<'a> LineSites<'a> {
    pub(super) fn prepare(
        bytecode: &'a Bytecode,
        runtime: &RuntimeContext,
        script_owner: Option<&crate::interpreter::bytecode_owner::BytecodeLease>,
    ) -> Result<Self, RuntimeError> {
        if !runtime.profiler_observes_semantic_frames() {
            return Ok(Self::Disabled);
        }
        let definition = if let Some(definition) = script_owner
            .and_then(|owner| owner.observed_script_definition())
            .cloned()
        {
            // This receipt was issued for the actual immutable workspace
            // product, including compiled synthetic script entrypoints.
            LineDefinition::Script(definition)
        } else if let Some(function) = bytecode.active_function {
            let Some(body) = bytecode.function_registry.get(function) else {
                return Ok(Self::Disabled);
            };
            LineDefinition::Function(&body.definition_owner)
        } else {
            return Ok(Self::Disabled);
        };
        let target = definition.target();
        if !runtime.profiler_observes_lines_for_definition(target) {
            return Ok(Self::Disabled);
        }
        if !runtime.profiler_definition_has_line_source(target) || bytecode.resume_points.is_empty()
        {
            if !bytecode.instructions.is_empty() {
                runtime.profiler_unavailable_line_span(target, 0, bytecode.instructions.len())?;
            }
            return Ok(Self::Disabled);
        }
        let projection = crate::bytecode::StatementPcProjection::new(
            &bytecode.resume_points,
            bytecode.instructions.len(),
        )
        .map_err(|error| {
            runtime.invalidate_profiler_line_metadata();
            runmat_runtime::build_runtime_error(error.to_string())
                .with_identifier("RunMat:Profiler:LineMetadata")
                .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                .with_source(error)
                .build()
        })?;
        // Compiler SpanGuard attaches the owning statement span to every
        // instruction in the range. Some instructions outside those ranges
        // have separately issued spans (currently MIR branch conditions).
        for range in projection.iter().filter(|range| range.start < range.end) {
            let spans = bytecode.instr_spans.get(range.start..range.end);
            if spans.is_none_or(|spans| spans.iter().any(|span| Some(span) != spans.first())) {
                runtime.invalidate_profiler_line_metadata();
                return Err(runmat_runtime::build_runtime_error(
                    "profiler statement spans disagree with compiler PC authority",
                )
                .with_identifier("RunMat:Profiler:LineMetadata")
                .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                .build());
            }
        }
        runtime.profiler_install_line_sites(target);
        Ok(Self::Active {
            definition,
            projection,
            cursor: projection.iter(),
            current: None,
            previous: None,
            spans: &bytecode.instr_spans,
        })
    }
    #[cfg(feature = "native-accel")]
    pub(super) fn definition(
        &self,
    ) -> Option<runmat_runtime::context::ProfilerDefinitionTarget<'_>> {
        match self {
            Self::Disabled => None,
            Self::Active { definition, .. } => Some(definition.target()),
        }
    }
    pub(super) fn before_instruction(
        &mut self,
        runtime: &RuntimeContext,
        pc: usize,
    ) -> Result<bool, RuntimeError> {
        let Self::Active {
            definition,
            projection,
            cursor,
            current,
            previous,
            spans,
        } = self
        else {
            return Ok(false);
        };
        if previous.is_some_and(|previous| pc < previous) {
            *cursor = projection.iter();
            *current = None;
        }
        *previous = Some(pc);
        loop {
            match current {
                Some(range) if range.end > pc => break,
                _ => {
                    *current = cursor.next();
                    if current.is_none() {
                        break;
                    }
                }
            }
        }
        let statement = current
            .as_ref()
            .filter(|range| range.start <= pc && pc < range.end);
        let span = spans
            .get(statement.map_or(pc, |range| range.start))
            .filter(|span| span.start < span.end)
            .map(|span| (span.start, span.end));
        let site = match (statement, span) {
            (Some(range), Some(span)) if pc == range.start => {
                ProfilerLineInstructionSite::StatementEntry(span)
            }
            (Some(_), Some(span)) => ProfilerLineInstructionSite::StatementBody(span),
            (None, Some(span)) => ProfilerLineInstructionSite::OutsideStatement(span),
            (_, None) => {
                // Synthetic dispatch with no compiler-issued source stays a gap.
                runtime.profiler_unavailable_line_span(definition.target(), pc, pc + 1)?;
                ProfilerLineInstructionSite::Unmapped
            }
        };
        runtime.profiler_begin_line_instruction(definition.target(), pc, site)
    }
}

pub(super) fn finish_instruction<T>(
    runtime: &RuntimeContext,
    started: bool,
    result: Result<T, RuntimeError>,
) -> Result<T, RuntimeError> {
    if !started {
        return result;
    }
    let completion = runtime.profiler_finish_line_instruction(result.is_err());
    runmat_runtime::runtime_error::complete_with_cleanup(result, completion)
}
