use super::super::super::{argument_error, finish_fixed, numeric_kind, preserved_binary_residency};
use super::super::binary_containers::{self, Operation};
use crate::BuiltinCatalogEntry;
use runmat_types::{
    broadcast_shape, CallInference, CallRequest, DynamicReason, NumericClass, NumericDomain,
    StorageFact, ValueFact, ValueKindFact,
};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
    if request.arguments.len() != 2 {
        diagnostics.push(argument_error(
            "RM-CATALOG-NTHROOT-ARITY",
            "nthroot requires a base and a degree",
            request.arguments.len().min(1),
        ));
        return finish_fixed(entry, request, output, diagnostics);
    }
    let x = &request.arguments[0];
    let n = &request.arguments[1];
    let tabular = binary_containers::infer(Operation::NthRoot, x, n, &mut diagnostics);
    if tabular.is_some() && !matches!(x.kind, ValueKindFact::Unknown | ValueKindFact::Object(_)) {
        diagnostics.push(argument_error(
            "RM-CATALOG-NTHROOT-INPUT",
            "tabular degrees require a tabular base",
            1,
        ));
    }
    let mut class = NumericClass::Double;
    let mut unknown = false;
    for (i, arg) in [x, n].into_iter().enumerate() {
        match &arg.kind {
            ValueKindFact::Unknown => unknown = true,
            ValueKindFact::Object(_) if tabular.is_some() => {}
            ValueKindFact::Numeric(v)
                if v.domain == NumericDomain::Real
                    && matches!(v.class, NumericClass::Double | NumericClass::Single)
                    && arg.storage != StorageFact::Sparse =>
            {
                if v.class == NumericClass::Single {
                    class = v.class;
                }
            }
            _ => diagnostics.push(argument_error(
                "RM-CATALOG-NTHROOT-INPUT",
                "nthroot requires real single or double data",
                i,
            )),
        }
    }
    if let Some(table) = tabular {
        output = table;
    } else if diagnostics.is_empty() {
        if !unknown {
            output.kind = numeric_kind(class, NumericDomain::Real);
        }
        match broadcast_shape(&x.shape, &n.shape) {
            Ok(shape) => output.shape = shape,
            Err(error) => diagnostics.push(error),
        }
        super::super::super::support::facts::materialize(&mut output);
        output.residency = preserved_binary_residency(&x.residency, &n.residency);
    }
    finish_fixed(entry, request, output, diagnostics)
}
