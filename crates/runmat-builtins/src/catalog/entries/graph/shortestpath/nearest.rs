use crate::*;
use runmat_types::{CallInference, CallRequest, ShapeFact, ValueKindFact};

use super::super::shared::{
    descriptor, double_fact, graph_operand, node_list_fact, node_selector, param, signature,
};

const GRAPH: BuiltinParamDescriptor = param("G", BuiltinParamType::Any, "Graph or digraph object.");
const SOURCE_NODE: BuiltinParamDescriptor = param(
    "s",
    BuiltinParamType::Any,
    "One-based node index or node name.",
);
const RADIUS: BuiltinParamDescriptor = param(
    "radius",
    BuiltinParamType::NumericScalar,
    "Maximum path distance.",
);
const INPUTS: &[BuiltinParamDescriptor] = &[GRAPH, SOURCE_NODE, RADIUS];
const OPTIONS: &[BuiltinParamDescriptor] = &[
    GRAPH,
    SOURCE_NODE,
    RADIUS,
    BuiltinParamDescriptor {
        arity: BuiltinParamArity::Variadic,
        ..param(
            "options",
            BuiltinParamType::BoundedNameValuePairs(2),
            "Method or Direction name-value pairs.",
        )
    },
];
const NODES: BuiltinParamDescriptor = param(
    "nodeIDs",
    BuiltinParamType::Any,
    "Nodes in ascending order of path distance.",
);
const DISTANCE: BuiltinParamDescriptor = param(
    "dist",
    BuiltinParamType::Any,
    "Column vector of path distances.",
);

pub const NEAREST_DESCRIPTOR: BuiltinDescriptor = descriptor(
    &[
        signature("nodeIDs = nearest(G, s, radius)", INPUTS, &[NODES]),
        signature(
            "nodeIDs = nearest(G, s, radius, Name,Value)",
            OPTIONS,
            &[NODES],
        ),
        signature(
            "[nodeIDs, dist] = nearest(G, s, radius)",
            INPUTS,
            &[NODES, DISTANCE],
        ),
        signature(
            "[nodeIDs, dist] = nearest(G, s, radius, Name,Value)",
            OPTIONS,
            &[NODES, DISTANCE],
        ),
    ],
    BuiltinOutputMode::ByRequestedOutputCount,
);

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM-CATALOG-GRAPH-ARITY",
            "nearest expects a graph, source, radius and up to two name-value pairs",
            request.arguments.len().saturating_sub(1),
        ));
    }
    graph_operand(request, &mut diagnostics, false);
    node_selector(request, &mut diagnostics, 1);
    let column = ShapeFact::from(vec![None, Some(1)]);
    let nodes = match request.arguments.get(1).map(|value| &value.kind) {
        Some(ValueKindFact::Numeric(_) | ValueKindFact::Logical) => double_fact(column.clone()),
        _ => node_list_fact(),
    };
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![nodes, double_fact(column)],
        diagnostics,
    )
}

pub const NEAREST_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "nearest" },
    descriptor: &NEAREST_DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            infer as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        maturity: BuiltinContractMaturity::Complete,
        ..super::SHORTESTPATH_CATALOG_ENTRY.contract
    },
    ..super::SHORTESTPATH_CATALOG_ENTRY
};

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Shared shortest-path algorithms",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/graph/domain/paths.rs"),
};

const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a nearest reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/matlab/ref/graph.nearest.html",
    ),
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("nearest"), slug: Some("nearest"),
    summary: "Find graph nodes within a path distance.",
    description: "Use `nearest(G,s,radius)` to find nodes reachable from `s` within the given distance, nearest first. Ask for a second output to get each node's distance. The source node is excluded, even when it has a self-loop.",
    keywords: &["nearest", "graph", "digraph", "shortest path", "neighbors"],
    related: &["graph", "digraph", "shortestpath", "distances"],
    sections: &[
        BuiltinDocumentationSection { heading: "Choose a source and direction", paragraphs: &[
            "Pass a one-based index to get a numeric column. Pass a string scalar or character vector to get a cell column of character vectors. Set the radius to `Inf` for all reachable nodes. With a `digraph`, set `Direction='incoming'` to follow paths into the source; the default follows paths out of it.",
        ] },
        BuiltinDocumentationSection { heading: "Choose a distance method", paragraphs: &[
            "Method defaults to 'auto': use edge weights when present and one per edge otherwise. Use 'unweighted' to count edges even in a weighted graph. Use 'positive' to require nonnegative weights. Use 'mixed' for a digraph with negative weights. A negative-weight cycle makes shortest paths undefined.",
        ] },
        BuiltinDocumentationSection { heading: "Order, radius and empty results", paragraphs: &[
            "Nodes are listed nearest first; nodes at the same distance are listed in increasing node index. A node exactly at the radius is included. Both outputs are columns. When no node lies within the radius, including a negative radius, `nodeIDs` and `dist` are 0-by-1. A NaN or non-scalar radius, an unknown source node, `Direction` with an undirected graph, `Method='mixed'` with an undirected graph, `Method='positive'` with negative weights and a negative-weight cycle raise `RunMat:graph:InvalidArgument`.",
        ] },
        BuiltinDocumentationSection { heading: "Execution", paragraphs: &[
            "Path search runs on the host. In a session with a memory limit, graph scratch and the requested results must fit within that session's budget.",
        ] },
    ],
    examples: &[BuiltinExample {
        id: "weighted-radius", title: "Find nodes within a radius",
        program: "G = graph([1 1 2], [2 3 3], [1 5 2]);\n[nodes, d] = nearest(G, 1, 3);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(nodes, [2;3])); assert(isequal(d, [1;3]));" },
    }],
    example_exemption: None, faqs: &[], links: &[REFERENCE, SOURCE], media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Directed, weighted and named radius queries",
            location: "crates/runmat-runtime/src/builtins/graph/domain/tests.rs",
        }],
        notes: &["Reviewed against the MathWorks nearest reference (www.mathworks.com/help/matlab/ref/graph.nearest.html): the three call forms, Direction (digraph only), every Method value, numeric and named sources, the excluded source node and nearest-first order. The page does not state tie order or empty sizes; RunMat orders ties by node index and returns 0-by-1 columns."],
    },
    introduced: None, status: Some(BuiltinDocumentationStatus::Stable),
};
