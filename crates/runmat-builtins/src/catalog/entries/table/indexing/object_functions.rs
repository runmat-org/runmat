//! Dictionary and categorical object functions called with function syntax:
//! `keys(d)`, `isKey(d,k)`, `numEntries(d)` and `isundefined(A)`.
use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::*;

const IMPLEMENTATION: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Runtime dictionary object functions",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/builtins/dictionary_methods.rs"),
};
const EVIDENCE: BuiltinDocumentationEvidence = BuiltinDocumentationEvidence {
    implementation: &[IMPLEMENTATION],
    verification: &[BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::UnitTest,
        label: "Dictionary and categorical object functions",
        location: "crates/runmat-core/src/tests/data_family_programs.rs",
    }],
    notes: &[],
};
const fn link(label: &'static str, url: &'static str) -> BuiltinDocumentationLink {
    BuiltinDocumentationLink {
        label,
        target: BuiltinDocumentationLinkTarget::External(url),
    }
}
const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}
const D: BuiltinParamDescriptor = param("d", "A dictionary.");
const CELL_OPTION: BuiltinParamDescriptor = param("\"cell\"", "Return the keys in a cell array.");
const QUERY: BuiltinParamDescriptor =
    param("keys", "Keys to look for, as an array of the key type.");
const KEYS_OUT: BuiltinParamDescriptor = param(
    "k",
    "Column vector (or column cell array) of keys in entry order.",
);
const TF: BuiltinParamDescriptor = param("tf", "Logical array the same size as the query.");
const N: BuiltinParamDescriptor = param("n", "Number of entries, as a double.");
const A: BuiltinParamDescriptor = param("A", "A categorical array.");
const ERRORS: &[BuiltinErrorDescriptor] = &[
    super::super::shared::TABLE_ERROR_INVALID_ARGUMENT,
    super::super::shared::TABLE_ERROR_INVALID_INDEX,
    super::super::shared::TABLE_ERROR_INVALID_VARIABLE,
];
const fn descriptor(signatures: &'static [BuiltinSignatureDescriptor]) -> BuiltinDescriptor {
    BuiltinDescriptor {
        signatures,
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::MethodOnly,
        errors: ERRORS,
    }
}
const KEYS_DESCRIPTOR: BuiltinDescriptor = descriptor(&[
    BuiltinSignatureDescriptor {
        label: "k = keys(d)",
        inputs: &[D],
        outputs: &[KEYS_OUT],
    },
    BuiltinSignatureDescriptor {
        label: "k = keys(d, \"cell\")",
        inputs: &[D, CELL_OPTION],
        outputs: &[KEYS_OUT],
    },
]);
const ISKEY_DESCRIPTOR: BuiltinDescriptor = descriptor(&[BuiltinSignatureDescriptor {
    label: "tf = isKey(d, keys)",
    inputs: &[D, QUERY],
    outputs: &[TF],
}]);
const NUMENTRIES_DESCRIPTOR: BuiltinDescriptor = descriptor(&[BuiltinSignatureDescriptor {
    label: "n = numEntries(d)",
    inputs: &[D],
    outputs: &[N],
}]);
const ISUNDEFINED_DESCRIPTOR: BuiltinDescriptor = descriptor(&[BuiltinSignatureDescriptor {
    label: "tf = isundefined(A)",
    inputs: &[A],
    outputs: &[TF],
}]);

const fn example(
    id: &'static str,
    title: &'static str,
    program: &'static str,
    source: &'static str,
) -> BuiltinExample {
    BuiltinExample {
        id,
        title,
        program,
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source },
    }
}

const KEYS_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("dictionary.keys"),
    slug: Some("dictionary.keys"),
    summary: "List the keys of a dictionary.",
    description: "`k = keys(d)` returns the keys of dictionary `d` as a column vector of the key type, in the order the entries were added. `k = keys(d, \"cell\")` returns them in a column cell array.",
    keywords: &["dictionary", "keys", "entries"],
    related: &["dictionary", "dictionary.isKey", "dictionary.numEntries"],
    sections: &[BuiltinDocumentationSection {
        heading: "Key order and type",
        paragraphs: &[
            "Keys keep insertion order; assigning to an existing key keeps its position. Removing an entry removes its key.",
            "Numeric, logical and string keys come back as an array of that class. Keys of other classes, and the \"cell\" form, come back in a cell array. A dictionary with no entries returns a 0-by-1 cell array.",
        ],
    }],
    examples: &[example(
        "list-keys",
        "List keys in entry order",
        "d = dictionary([\"b\" \"a\"], [1 2]); d(\"c\") = 3; k = keys(d); c = keys(d, \"cell\");",
        "assert(isequal(k, [\"b\"; \"a\"; \"c\"])); assert(iscell(c) && isequal(size(c), [3 1]));",
    )],
    example_exemption: None,
    faqs: &[],
    links: &[
        link("MathWorks dictionary keys reference", "https://www.mathworks.com/help/matlab/ref/dictionary.keys.html"),
        IMPLEMENTATION,
    ],
    media: &[],
    evidence: EVIDENCE,
    introduced: None,
    status: None,
};
const ISKEY_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("dictionary.isKey"),
    slug: Some("dictionary.isKey"),
    summary: "Check whether keys are in a dictionary.",
    description: "`tf = isKey(d, keys)` returns a logical array the same size as `keys`. An element is true when that key is in dictionary `d`.",
    keywords: &["dictionary", "isKey", "membership"],
    related: &["dictionary", "dictionary.keys"],
    sections: &[BuiltinDocumentationSection {
        heading: "Key conversion",
        paragraphs: &[
            "Each query key converts to the dictionary's key type before the comparison, as in a lookup with `d(key)`. A key that cannot convert raises an error.",
        ],
    }],
    examples: &[example(
        "check-keys",
        "Check several keys at once",
        "d = dictionary([\"Unicycle\" \"Bicycle\"], [1 2]); tf = isKey(d, [\"Bicycle\" \"Tricycle\"]);",
        "assert(isequal(tf, [true false]));",
    )],
    example_exemption: None,
    faqs: &[],
    links: &[
        link("MathWorks dictionary isKey reference", "https://www.mathworks.com/help/matlab/ref/dictionary.iskey.html"),
        IMPLEMENTATION,
    ],
    media: &[],
    evidence: EVIDENCE,
    introduced: None,
    status: None,
};
const NUMENTRIES_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("dictionary.numEntries"),
    slug: Some("dictionary.numEntries"),
    summary: "Count the entries of a dictionary.",
    description: "`n = numEntries(d)` returns the number of key-value pairs in dictionary `d` as a double. An empty dictionary has 0 entries.",
    keywords: &["dictionary", "numEntries", "count"],
    related: &["dictionary", "dictionary.keys"],
    sections: &[],
    examples: &[example(
        "count-entries",
        "Count entries after adding and removing",
        "d = dictionary([\"a\" \"b\"], [1 2]); d(\"c\") = 3; d(\"a\") = []; n = numEntries(d);",
        "assert(n == 2);",
    )],
    example_exemption: None,
    faqs: &[],
    links: &[
        link("MathWorks dictionary numEntries reference", "https://www.mathworks.com/help/matlab/ref/dictionary.numentries.html"),
        IMPLEMENTATION,
    ],
    media: &[],
    evidence: EVIDENCE,
    introduced: None,
    status: None,
};
const ISUNDEFINED_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("categorical.isundefined"),
    slug: Some("categorical.isundefined"),
    summary: "Find undefined elements of a categorical array.",
    description: "`tf = isundefined(A)` returns a logical array the same size as categorical array `A`, true where an element has no category (`<undefined>`).",
    keywords: &["categorical", "isundefined", "missing", "undefined"],
    related: &["categorical", "categories"],
    sections: &[BuiltinDocumentationSection {
        heading: "Undefined elements",
        paragraphs: &[
            "Elements become undefined when their value is not among the given categories, when they come from `''`, a missing string or `NaN`, or when assignment grows the array. Unused categories do not affect the result.",
        ],
    }],
    examples: &[example(
        "find-undefined",
        "Find values outside the categories",
        "A = categorical({'red' 'blue' 'pink'}, {'red' 'blue'}); tf = isundefined(A);",
        "assert(isequal(tf, [false false true]));",
    )],
    example_exemption: None,
    faqs: &[],
    links: &[
        link("MathWorks isundefined reference", "https://www.mathworks.com/help/matlab/ref/categorical.isundefined.html"),
        IMPLEMENTATION,
    ],
    media: &[],
    evidence: EVIDENCE,
    introduced: None,
    status: None,
};

fn receiver_diagnostics(
    request: &CallRequest,
    class: StaticClassIdentity,
    arity: std::ops::RangeInclusive<usize>,
) -> Vec<InferenceDiagnostic> {
    let mut diagnostics = Vec::new();
    if !arity.contains(&request.arguments.len()) {
        diagnostics.push(argument_error(
            "RM-OBJECT-FUNCTION-ARITY",
            format!("expected {} to {} inputs", arity.start(), arity.end()),
            0,
        ));
    }
    if let Some(receiver) = request.arguments.first() {
        let admissible = match &receiver.kind {
            ValueKindFact::Unknown => true,
            ValueKindFact::Object(object) => object
                .runtime_class
                .as_ref()
                .is_none_or(|actual| actual == &class.owned()),
            _ => false,
        };
        if !admissible {
            diagnostics.push(argument_error(
                "RM-OBJECT-FUNCTION-RECEIVER",
                format!("expected a {} object", class.display_name()),
                0,
            ));
        }
    }
    diagnostics
}

fn keys_inference(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = receiver_diagnostics(request, standard::DICTIONARY, 1..=2);
    finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::DynamicDispatch),
        diagnostics,
    )
}
fn iskey_inference(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = receiver_diagnostics(request, standard::DICTIONARY, 2..=2);
    let shape = request
        .arguments
        .get(1)
        .map_or(ShapeFact::Unknown, |query| query.shape.clone());
    finish_fixed(
        entry,
        request,
        ValueFact::proven(ValueKindFact::Logical, shape, StorageFact::Dense),
        diagnostics,
    )
}
fn numentries_inference(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = receiver_diagnostics(request, standard::DICTIONARY, 1..=1);
    let output = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::Scalar,
        StorageFact::Dense,
    );
    finish_fixed(entry, request, output, diagnostics)
}
fn isundefined_inference(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = receiver_diagnostics(request, standard::CATEGORICAL, 1..=1);
    let shape = if diagnostics.is_empty() {
        request
            .arguments
            .first()
            .map_or(ShapeFact::Unknown, |source| source.shape.clone())
    } else {
        ShapeFact::Unknown
    };
    finish_fixed(
        entry,
        request,
        ValueFact::proven(ValueKindFact::Logical, shape, StorageFact::Dense),
        diagnostics,
    )
}

pub(super) const KEYS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "dictionary.keys",
    KEYS_DOCUMENTATION,
    &KEYS_DESCRIPTOR,
    keys_inference,
    false,
    &[],
);
pub(super) const ISKEY_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "dictionary.isKey",
    ISKEY_DOCUMENTATION,
    &ISKEY_DESCRIPTOR,
    iskey_inference,
    false,
    &[],
);
pub(super) const NUMENTRIES_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "dictionary.numEntries",
    NUMENTRIES_DOCUMENTATION,
    &NUMENTRIES_DESCRIPTOR,
    numentries_inference,
    false,
    &[],
);
pub(super) const ISUNDEFINED_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "categorical.isundefined",
    ISUNDEFINED_DOCUMENTATION,
    &ISUNDEFINED_DESCRIPTOR,
    isundefined_inference,
    false,
    &[],
);

#[path = "dictionary_methods.rs"]
mod dictionary_methods;
pub(super) use dictionary_methods::*;
