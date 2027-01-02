use runmat_hir::{HirDiagnostic, HirDiagnosticSeverity, LoweringContext};

use runmat_runtime as _;

fn diagnostics(code: &str) -> Vec<HirDiagnostic> {
    runmat_static_analysis::frontend::analyze_source(
        code,
        runmat_parser::CompatMode::default(),
        &LoweringContext::empty(),
    )
    .diagnostics
}

#[test]
fn shape_lint_reports_matmul_mismatch() {
    let diags = diagnostics("a = ones(2,3); b = ones(4,2); c = a * b;");
    assert!(diags.iter().any(|d| d.code == "RM-TYPE-MATMUL"));
}

#[test]
fn shape_lint_reports_broadcast_mismatch() {
    let diags = diagnostics("a = ones(2,3); b = ones(4,2); c = a + b;");
    assert!(diags.iter().any(|d| d.code == "RM-TYPE-BROADCAST"));
}

#[test]
fn shape_lint_reports_dot_and_reshape() {
    let diags = diagnostics(
        "a = ones(1,3); b = ones(1,4); c = dot(a, b); d = reshape(a, 2, 2); e = reshape(a, -1, -1);",
    );
    assert!(diags.iter().any(|d| d.code == "RM-CATALOG-DOT-SIZE"));
    assert!(diags.iter().any(|d| d.code == "RM-TYPE-RESHAPE"));
}

#[test]
fn shape_lint_reports_logical_index_mismatch() {
    let diags = diagnostics("a = ones(2,2); m = ones(1,2) > 0; b = a[m];");
    assert!(diags.iter().any(|d| d.code == "RM-TYPE-LOGICAL-INDEX"));
}

#[test]
fn shape_lint_allows_numeric_range_indexing() {
    let diags = diagnostics("a = 0:pi/100:2*pi; b = sin(a); c = a(1:10);");
    assert!(!diags.iter().any(|d| d.code == "RM-TYPE-LOGICAL-INDEX"));
}

#[test]
fn shape_lint_allows_numeric_vector_and_scalar_indexing() {
    let vector_diags = diagnostics("a = ones(1,10); idx = [1 3 5 7]; b = a(idx);");
    assert!(!vector_diags
        .iter()
        .any(|d| d.code == "RM-TYPE-LOGICAL-INDEX"));

    let scalar_diags = diagnostics("a = ones(1,10); b = a(3);");
    assert!(!scalar_diags
        .iter()
        .any(|d| d.code == "RM-TYPE-LOGICAL-INDEX"));
}

#[test]
fn shape_lint_allows_matching_logical_indexing() {
    let diags = diagnostics("a = ones(2,2); m = ones(2,2) > 0; b = a(m);");
    assert!(!diags.iter().any(|d| d.code == "RM-TYPE-LOGICAL-INDEX"));
}

#[test]
fn shape_lint_reports_repmat_and_permute() {
    let bad_diags = diagnostics(
        "a = ones(2,2); b = repmat(a, 1.5, 2); c = permute(a, [1 2 3]); d = permute(a, [1 1]);",
    );
    assert!(bad_diags
        .iter()
        .any(|d| d.code == "RM-CATALOG-SHAPE-DIMENSION"));
    assert!(bad_diags.iter().any(|d| d.code == "RM-TYPE-PERMUTE"));

    let good_diags = diagnostics("a = ones(2,2); b = repmat(a, 2, 3); c = permute(a, [2 1]);");
    assert!(!good_diags
        .iter()
        .any(|d| d.code == "RM-CATALOG-SHAPE-DIMENSION"));
    assert!(
        !good_diags.iter().any(|d| d.code == "RM-TYPE-PERMUTE"),
        "valid permute produced diagnostics: {good_diags:#?}"
    );
}

#[test]
fn shape_lint_reports_concat_mismatches() {
    let bad_diags =
        diagnostics("B = ones(2,3); C = ones(4,3); D = ones(2,4); A = [B, C]; E = [B; D];");
    assert!(bad_diags.iter().any(|d| d.code == "RM-TYPE-CONCAT"));

    let good_diags =
        diagnostics("B = ones(2,3); C = ones(2,4); D = ones(4,3); A = [B, C]; E = [B; D];");
    assert!(!good_diags.iter().any(|d| d.code == "RM-TYPE-CONCAT"));
}

#[test]
fn shape_lint_reports_reduction_dim_out_of_range() {
    // MATLAB permits dimensions beyond ndims and returns the input unchanged.
    let extended_dim = diagnostics("a = ones(2,2); b = sum(a, 3);");
    assert!(!extended_dim
        .iter()
        .any(|d| d.code == "RM-TYPE-REDUCTION-DIMENSION"));

    let invalid_zero = diagnostics("a = ones(2,2); b = sum(a, 0);");
    assert!(invalid_zero
        .iter()
        .any(|d| d.code == "RM-TYPE-REDUCTION-DIMENSION"));
}

#[test]
fn min_max_pairwise_controls_are_not_reduction_dimensions() {
    let pairwise = diagnostics(
        "x = rand(5,1); y = max(exp(x) - 1, 0); A = ones(2,1); B = ones(1,3); z = min(A, B);",
    );
    assert!(
        !pairwise
            .iter()
            .any(|diagnostic| diagnostic.severity == HirDiagnosticSeverity::Error),
        "valid pairwise extrema were rejected: {pairwise:#?}"
    );

    let reduction = diagnostics("A = ones(2,3); [m, i] = max(A, [], 2); [n, j] = min(A, [], 1);");
    assert!(
        !reduction
            .iter()
            .any(|diagnostic| diagnostic.severity == HirDiagnosticSeverity::Error),
        "valid reduction axes were rejected: {reduction:#?}"
    );

    for source in [
        "A = ones(2,3); m = max(A, [], 0);",
        "A = ones(2,3); m = min(A, [], 0);",
    ] {
        let invalid = diagnostics(source);
        assert!(
            invalid
                .iter()
                .any(|diagnostic| diagnostic.code == "RM-TYPE-REDUCTION-DIMENSION"),
            "known zero reduction axis was not diagnosed: {invalid:#?}"
        );
    }
}

#[test]
fn ordinary_half_conversions_and_unindexed_getfield_are_valid() {
    for source in [
        "h = half([1, 2]); a = double(h); b = single(h);",
        "s = struct('label', {'first', 'second'}, 'id', {101, 102}); a = getfield(s, 'label');",
    ] {
        let result = diagnostics(source);
        assert!(
            !result
                .iter()
                .any(|d| d.severity == HirDiagnosticSeverity::Error),
            "{source}: {result:?}"
        );
    }
}

#[test]
fn field_default_does_not_change_dot_comma_list_rules() {
    let result = diagnostics("s = struct('label', {'first', 'second'}); a = s.label;");
    assert!(
        result.iter().any(|d| d.code == "RM-TYPE-COMMA-LIST-ARITY"),
        "{result:?}"
    );
}
