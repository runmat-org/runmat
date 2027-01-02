use runmat_types::{
    standard, AliasFact, ContiguityFact, DynamicReason, LayoutFact, MutationFact, ObjectFact,
    ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact, ViewFact,
};

mod floating;
pub(crate) use floating::materialize_floating_class;
#[cfg(test)]
mod tests;

pub(in crate::catalog::inference) use floating::materialize_floating_result;

pub(crate) fn intrinsic_half_fact(shape: ShapeFact) -> ValueFact {
    // Half has a native value payload, but is not an ordinary Tensor dtype.
    let mut output = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(standard::HALF.owned()),
            properties_complete: false,
            properties: Default::default(),
            handle_semantics: Some(false),
        }),
        shape,
        StorageFact::Opaque,
    );
    output.residency = ResidencyFact::Host;
    output
}

pub(crate) fn is_intrinsic_half(input: &ValueFact) -> bool {
    matches!(&input.kind, ValueKindFact::Object(object)
        if object.runtime_class.as_ref().is_some_and(|class| class.is(standard::HALF)))
}

pub(crate) fn materialize(output: &mut ValueFact) {
    output.storage = if output.is_scalar() {
        StorageFact::Scalar
    } else {
        StorageFact::Dense
    };
    output.layout = LayoutFact::ColumnMajor;
    output.contiguity = ContiguityFact::Contiguous;
    output.view = ViewFact::Materialized;
    output.alias = AliasFact::Unique;
    output.mutation = MutationFact::ValueSemantics;
}

pub(in crate::catalog::inference) fn materialize_preserving_sparse_storage(output: &mut ValueFact) {
    if matches!(output.storage, StorageFact::Sparse) {
        output.view = ViewFact::Materialized;
        output.alias = AliasFact::Unique;
        output.mutation = MutationFact::ValueSemantics;
    } else {
        materialize(output);
    }
}

pub(in crate::catalog::inference) fn preserve_shape_as_dynamic(output: &mut ValueFact) {
    let shape = output.shape.clone();
    *output = ValueFact::unknown(DynamicReason::RuntimeValue);
    output.shape = shape;
}
