use crate::*;
use runmat_types::{CallInference, CallRequest, ValueFact};

const INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "argument",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A typed row-filter receiver, selector, or scalar operand.",
};
const OUTPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "filter",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The typed variable or composed row predicate.",
};
const BAD_PREDICATE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.ROWFILTER.INVALID_PREDICATE",
    identifier: Some("RunMat:RowFilter:InvalidPredicate"),
    when: "A variable, operator, or scalar operand cannot form a typed condition.",
    message: "invalid row predicate",
};
const DOC: BuiltinDocumentation = BuiltinDocumentation {
    title: None,
    slug: None,
    examples: &[],
    example_exemption: Some(
        "The rowfilter reference covers member selection and predicate composition.",
    ),
    ..super::documentation::DOCUMENTATION
};

macro_rules! method {
    ($identity:literal, $arity:literal) => {
        super::super::contract::entry(super::super::contract::Definition {
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            name: $identity,
            category: "table",
            documentation: DOC,
            descriptor: &BuiltinDescriptor {
                signatures: &[BuiltinSignatureDescriptor {
                    label: $identity,
                    inputs: &[INPUT; $arity],
                    outputs: &[OUTPUT],
                }],
                output_mode: BuiltinOutputMode::Fixed,
                completion_policy: BuiltinCompletionPolicy::MethodOnly,
                errors: &[BAD_PREDICATE],
            },
            inference: infer,
            extensions: &[],
            integer_capabilities: &[],
            integer_audit: None,
        })
    };
}
pub(in crate::catalog::entries::table::descriptor_objects) const METHODS: [BuiltinCatalogEntry;
    10] = [
    method!("matlab.io.RowFilter.subsref", 2),
    method!("matlab.io.RowFilter.eq", 2),
    method!("matlab.io.RowFilter.ne", 2),
    method!("matlab.io.RowFilter.lt", 2),
    method!("matlab.io.RowFilter.le", 2),
    method!("matlab.io.RowFilter.gt", 2),
    method!("matlab.io.RowFilter.ge", 2),
    method!("matlab.io.RowFilter.and", 2),
    method!("matlab.io.RowFilter.or", 2),
    method!("matlab.io.RowFilter.not", 1),
];

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let fact: ValueFact = super::super::facts::object(super::ROWFILTER_STANDARD_CLASS, &[]);
    crate::catalog::inference::finish_fixed(entry, request, fact, Vec::new())
}
