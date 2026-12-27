//! Structural queries on graphs and directed graphs.
use super::shared::*;
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, ShapeFact, ValueFact};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let name = entry.identity.name;
    let mut errors = vec![];
    let (min, max) = match name {
        "laplacian" => (1, 1),
        "allpaths" => (3, usize::MAX),
        "isomorphism" => (2, 6),
        _ => (2, 2),
    };
    arity(request, &mut errors, min, max);
    graph_operand(request, &mut errors, matches!(name, "inedges" | "outedges"));
    if request.arguments.len().saturating_sub(min) % 2 != 0 && max > min {
        errors.push(argument_error(
            "RM-CATALOG-GRAPH-OPTIONS",
            "expected name-value pairs",
            request.arguments.len() - 1,
        ));
    }
    let column = double_fact(ShapeFact::from(vec![None, Some(1)]));
    let dynamic = || ValueFact::unknown(DynamicReason::RuntimeValue);
    let outputs = match name {
        "laplacian" => {
            let mut matrix = double_fact(ShapeFact::from(vec![None, None]));
            matrix.storage = runmat_types::StorageFact::Sparse;
            vec![matrix]
        }
        "findnode" => {
            node_list_selector(request, &mut errors, 1);
            vec![column]
        }
        "allpaths" => {
            node_selector(request, &mut errors, 1);
            node_selector(request, &mut errors, 2);
            let list = ValueFact::proven(
                runmat_types::ValueKindFact::Cell(runmat_types::CellFact {
                    element: Box::new(dynamic()),
                    elements: vec![],
                    elements_complete: false,
                }),
                ShapeFact::from(vec![None, Some(1)]),
                runmat_types::StorageFact::Dense,
            );
            vec![list.clone(), list]
        }
        "isomorphism" => {
            if request
                .arguments
                .get(1)
                .is_some_and(|v| !possibly_graph_object(v, false))
            {
                errors.push(argument_error(
                    "RM-CATALOG-GRAPH-OBJECT",
                    "expected second graph or digraph",
                    1,
                ));
            }
            let vector = double_fact(ShapeFact::from(vec![None, None]));
            vec![vector.clone(), vector]
        }
        _ => {
            node_selector(request, &mut errors, 1);
            vec![column, dynamic()]
        }
    };
    finish_fixed_outputs(entry, request, outputs, errors)
}

const G: BuiltinParamDescriptor = param("G", BuiltinParamType::Any, "Input graph.");
const NODE: BuiltinParamDescriptor = param("nodeID", BuiltinParamType::Any, "Node index or name.");
const OPT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Variadic,
    ..param(
        "options",
        BuiltinParamType::NameValuePairs,
        "Name-value options.",
    )
};
const IDS: BuiltinParamDescriptor = param("eid", BuiltinParamType::Any, "Edge indices.");
const NODES: BuiltinParamDescriptor = param(
    "nid",
    BuiltinParamType::Any,
    "Connected nodes in edge order.",
);

macro_rules! query {
    ($entry:ident,$desc:ident,$name:literal,$summary:literal,$sig:literal,$args:expr,$out:expr,$mode:ident,$ints:expr,$example:literal,$check:literal) => {
        pub const $desc: BuiltinDescriptor =
            descriptor(&[signature($sig, $args, $out)], BuiltinOutputMode::$mode);
        pub const $entry: BuiltinCatalogEntry = BuiltinCatalogEntry {
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: BuiltinCatalogIdentity { name: $name },
            descriptor: &$desc,
            contract: BuiltinContractDeclaration {
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
                ..super::FINDEDGE_CATALOG_ENTRY.contract
            },
            integer_capabilities: $ints,
            documentation: BuiltinDocumentation {
                authority: BuiltinDocumentationAuthority::Catalog,
                title: Some($name),
                slug: Some($name),
                summary: $summary,
                description: $summary,
                keywords: &[$name, "graph"],
                related: &["graph", "digraph"],
                examples: &[BuiltinExample {
                    id: concat!("graph-", $name),
                    title: $summary,
                    program: $example,
                    display_output: None,
                    compatibility: BuiltinExampleCompatibility::Matlab,
                    harness: BuiltinExampleHarness::Native,
                    fixture: BuiltinExampleFixture::None,
                    requirements: BuiltinExampleRequirements::NONE,
                    verification: BuiltinExampleVerification::Assertions { source: $check },
                }],
                ..BuiltinDocumentation::EMPTY
            },
            ..super::FINDEDGE_CATALOG_ENTRY
        };
    };
}
query!(
    FINDNODE_CATALOG_ENTRY,
    FINDNODE_DESCRIPTOR,
    "findnode",
    "Look up numeric node IDs and return zero for missing nodes.",
    "k = findnode(G,nodeID)",
    &[
        G,
        param("nodeID", BuiltinParamType::Any, "Node indices or names.")
    ],
    &[param("k", BuiltinParamType::Any, "Numeric IDs.")],
    Fixed,
    &GRAPH_NODE_INTEGER_CAPABILITIES,
    "G=graph({'A'},{'B'}); k=findnode(G,{'B','C'});",
    "assert(isequal(k,[2;0]));"
);
query!(
    INEDGES_CATALOG_ENTRY,
    INEDGES_DESCRIPTOR,
    "inedges",
    "List incoming edges and their source nodes in a directed graph.",
    "[eid,nid] = inedges(G,nodeID)",
    &[G, NODE],
    &[IDS, NODES],
    ByRequestedOutputCount,
    &GRAPH_NODE_INTEGER_CAPABILITIES,
    "G=digraph([1 2],[3 3]); [e,n]=inedges(G,3);",
    "assert(isequal(n,[1;2]) && isequal(e,[1;2]));"
);
query!(
    OUTEDGES_CATALOG_ENTRY,
    OUTEDGES_DESCRIPTOR,
    "outedges",
    "List outgoing edges and their target nodes in a directed graph.",
    "[eid,nid] = outedges(G,nodeID)",
    &[G, NODE],
    &[IDS, NODES],
    ByRequestedOutputCount,
    &GRAPH_NODE_INTEGER_CAPABILITIES,
    "G=digraph([1 1],[2 3]); [e,n]=outedges(G,1);",
    "assert(isequal(n,[2;3]) && isequal(e,[1;2]));"
);
query!(
    LAPLACIAN_CATALOG_ENTRY,
    LAPLACIAN_DESCRIPTOR,
    "laplacian",
    "Compute the sparse unweighted Laplacian of an undirected graph without self-loops.",
    "L = laplacian(G)",
    &[G],
    &[param(
        "L",
        BuiltinParamType::Any,
        "Degree matrix minus adjacency."
    )],
    Fixed,
    &[],
    "G=graph(1,2); L=laplacian(G);",
    "assert(issparse(L) && isequal(full(L),[1 -1;-1 1]));"
);
query!(ALLPATHS_CATALOG_ENTRY,ALLPATHS_DESCRIPTOR,"allpaths","Enumerate simple paths in node order. Limit results with MaxNumPaths, MinPathLength and MaxPathLength.","[paths,edgepaths] = allpaths(G,s,t,...)",&[G,param("s",BuiltinParamType::Any,"Source node."),param("t",BuiltinParamType::Any,"Target node."),OPT],&[param("paths",BuiltinParamType::Any,"Node sequences."),param("edgepaths",BuiltinParamType::Any,"Edge sequences.")],ByRequestedOutputCount,&GRAPH_ENDPOINT_INTEGER_CAPABILITIES,"G=digraph([1 1 2],[2 3 3]); paths=allpaths(G,1,3);","assert(isequal(paths,{[1 2 3];[1 3]}));");
query!(ISOMORPHISM_CATALOG_ENTRY,ISOMORPHISM_DESCRIPTOR,"isomorphism","Find a permutation that maps the second graph to the first. Use NodeVariables and EdgeVariables to preserve attributes.","[p,edgeperm] = isomorphism(G,H,...)",&[G,param("H",BuiltinParamType::Any,"Second graph."),BuiltinParamDescriptor {ty:BuiltinParamType::BoundedNameValuePairs(2),..OPT}],&[param("p",BuiltinParamType::Any,"Node permutation or empty."),param("edgeperm",BuiltinParamType::Any,"Edge permutation after node reordering.")],ByRequestedOutputCount,&[],"G=digraph(1,2); H=digraph(2,1); p=isomorphism(G,H);","assert(isequal(p,[2;1]));");
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &FINDNODE_CATALOG_ENTRY,
    &INEDGES_CATALOG_ENTRY,
    &OUTEDGES_CATALOG_ENTRY,
    &LAPLACIAN_CATALOG_ENTRY,
    &ALLPATHS_CATALOG_ENTRY,
    &ISOMORPHISM_CATALOG_ENTRY,
];
