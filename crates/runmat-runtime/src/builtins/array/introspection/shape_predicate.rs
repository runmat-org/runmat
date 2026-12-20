use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_builtins::{BuiltinCatalogEntry, BuiltinErrorDescriptor, ShapePredicate};
use runmat_value::Value;

use super::dimension_metadata::{effective_rank, visible_dimensions};

pub(super) struct ShapePredicateBoundary {
    entry: &'static BuiltinCatalogEntry,
    internal: &'static BuiltinErrorDescriptor,
    too_many_outputs: &'static BuiltinErrorDescriptor,
    predicate: ShapePredicate,
}

impl ShapePredicateBoundary {
    pub(super) const fn new(
        entry: &'static BuiltinCatalogEntry,
        internal: &'static BuiltinErrorDescriptor,
        too_many_outputs: &'static BuiltinErrorDescriptor,
        predicate: ShapePredicate,
    ) -> Self {
        Self {
            entry,
            internal,
            too_many_outputs,
            predicate,
        }
    }

    pub(super) async fn execute(&self, value: Value) -> BuiltinResult<Value> {
        self.reject_excess_outputs()?;
        let dimensions = self.dimensions(&value).await?;
        Ok(Value::Bool(self.classify(&dimensions)))
    }

    async fn dimensions(&self, value: &Value) -> BuiltinResult<Vec<u64>> {
        visible_dimensions(value)
            .await
            .map_err(|error| self.internal(error))
    }

    fn classify(&self, dimensions: &[u64]) -> bool {
        let rank = effective_rank(dimensions);
        let rows = dimensions.first().copied().unwrap_or(1);
        let columns = dimensions.get(1).copied().unwrap_or(1);
        match self.predicate {
            ShapePredicate::Empty => dimensions.contains(&0),
            ShapePredicate::Scalar => dimensions.iter().all(|dimension| *dimension == 1),
            ShapePredicate::Vector => rank <= 2 && (rows == 1 || columns == 1),
            ShapePredicate::Matrix => rank <= 2,
            ShapePredicate::Row => rank <= 2 && rows == 1,
            ShapePredicate::Column => rank <= 2 && columns == 1,
        }
    }

    fn reject_excess_outputs(&self) -> BuiltinResult<()> {
        if matches!(crate::output_count::current_output_count(), Some(count) if count > 1) {
            return Err(self.error(self.too_many_outputs, "only one output is defined"));
        }
        Ok(())
    }

    fn internal(&self, detail: impl std::fmt::Display) -> RuntimeError {
        self.error(self.internal, detail)
    }

    fn error(
        &self,
        descriptor: &'static BuiltinErrorDescriptor,
        detail: impl std::fmt::Display,
    ) -> RuntimeError {
        let mut builder = build_runtime_error(format!("{}: {detail}", descriptor.message))
            .with_builtin(self.entry.identity.name);
        if let Some(identifier) = descriptor.identifier {
            builder = builder.with_identifier(identifier);
        }
        builder.build()
    }
}

macro_rules! define_shape_predicate_runtime {
    (
        builtin_fn: $builtin_fn:ident,
        name: $name:literal,
        predicate: $predicate:expr,
        entry: $entry:path,
        internal_error: $internal_error:path,
        output_error: $output_error:path,
        builtin_path: $builtin_path:literal
    ) => {
        use crate::builtins::common::spec::{
            BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
            ReductionNaN, ResidencyPolicy, ShapeRequirements,
        };
        use runmat_macros::runtime_builtin;
        use runmat_value::Value;

        #[runmat_macros::register_gpu_spec(builtin_path = $builtin_path)]
        pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
            name: $name,
            op_kind: GpuOpKind::Custom("metadata"),
            supported_precisions: &[],
            broadcast: BroadcastSemantics::None,
            provider_hooks: &[],
            constant_strategy: ConstantStrategy::InlineLiteral,
            residency: ResidencyPolicy::GatherImmediately,
            nan_mode: ReductionNaN::Include,
            two_pass_threshold: None,
            workgroup_size: None,
            accepts_nan_mode: false,
            notes: "Reads validated host, resident, or distributed shape metadata without provider dispatch or payload transfer; returns one host logical scalar.",
        };
        #[runmat_macros::register_fusion_spec(builtin_path = $builtin_path)]
        pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
            name: $name,
            shape: ShapeRequirements::Any,
            constant_strategy: ConstantStrategy::InlineLiteral,
            elementwise: None,
            reduction: None,
            emits_nan: false,
            notes: "Host scalar metadata query that forms a fusion boundary.",
        };
        const BOUNDARY: super::shape_predicate::ShapePredicateBoundary =
            super::shape_predicate::ShapePredicateBoundary::new(
                &$entry,
                &$internal_error,
                &$output_error,
                $predicate,
            );
        #[runtime_builtin(
            name = $name,
            binding_variant = "default",
            builtin_path = $builtin_path
        )]
        async fn $builtin_fn(value: Value) -> crate::BuiltinResult<Value> {
            BOUNDARY.execute(value).await
        }
    };
}

pub(super) use define_shape_predicate_runtime;

#[cfg(test)]
mod tests;
