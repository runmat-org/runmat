//! `mtree` through the public engine: parse-tree members and selection.
#![cfg(not(target_arch = "wasm32"))]

use runmat_core::RunMatSession;
use runmat_gc::gc_test_context;

fn run(source: &str) {
    let mut session = gc_test_context(RunMatSession::new).unwrap();
    let result = runmat_core::execute_text_request_for_testing(&mut session, source)
        .expect("engine execution");
    assert!(
        result.error.is_none(),
        "unexpected error: {:?}",
        result.error.as_ref().map(|error| error.to_string())
    );
}

#[test]
fn function_blocks_report_first_and_last_lines() {
    run(r#"
        str = ["function func1(x,y)", " ", " disp(x) ", " disp(y) ", " ", "end ", " ", ...
               "function func2(z) ", " ", " ", "end ", " ", "function func3(z) ", " ", ...
               " disp(z) ", " ", "end "];
        T = mtree(strjoin(str, newline));
        fnSet = T.mtfind('Kind', 'FUNCTION');
        K = fnSet.count;
        kset = fnSet.indices;
        firstLine = zeros(1, K);
        lastLine = zeros(1, K);
        for k = K:-1:1
            fn = fnSet.select(kset(k));
            firstLine(k) = fn.lineno;
            lastLine(k) = fn.lastone;
        end
        assert(isequal(firstLine, [1 8 13]));
        assert(isequal(lastLine, [6 11 17]));
        assert(strcmp(T.select(1).kind, 'FUNCTION'));
    "#);
}

#[test]
fn anonymous_parameters_can_be_renamed_by_position() {
    run(r#"
        fstr = 'f = @(x, yyz) strrep(x, ''x'', yyz)';
        tree = mtree(fstr);
        % RunMat's ismember does not yet accept cell arrays of text, so
        % this computes the same two outputs with strcmp.
        vars = {'x', 'yyz'};
        names = tree.strings;
        whichrep = zeros(numel(names), 1);
        for v = 1:numel(vars)
            whichrep(strcmp(names, vars{v}) & whichrep == 0) = v;
        end
        isrep = whichrep > 0;
        toreplace = strcmp(tree.kinds, 'ANONID') & isrep(:);
        reps = {'str', 'reps'};
        whichrep = reps(whichrep(toreplace));
        varloc = tree.position;
        starts = varloc(toreplace);
        lens = cellfun(@numel, names(toreplace));
        splits = [starts(:)'; starts(:)' + lens(:)'];
        fsplit = mat2cell(fstr, 1, diff([1; splits(:); numel(fstr) + 1]));
        fsplit(2:2:end) = whichrep;
        out = [fsplit{:}];
        assert(strcmp(out, 'f = @(str, reps) strrep(str, ''x'', reps)'));
    "#);
}

#[test]
fn identifiers_select_by_mask_and_kinds_match_file_types() {
    run(r#"
        T = mtree(sprintf('%% comment\ny = sin(x) + 1;'));
        ids = T.mtfind('Kind', 'ID');
        assert(isequal(ids.strings, {'y'; 'sin'; 'x'}));
        keep = ~strcmp(ids.strings, 'sin');
        assert(isequal(ids(keep).position, [11; 19]));
        assert(isequal(ids(keep).lineno, [2; 2]));
        assert(strcmp(T.select(1).kind, 'EXPR'));
        assert(strcmp(mtree(sprintf('classdef C\nend')).select(1).kind, 'CLASSDEF'));
        both = T.mtfind('Kind', {'ID', 'INT'});
        assert(both.count == 4);
        assert(isempty(T.mtfind('Kind', 'FUNCTION').indices));
        bad = mtree('x = (1 + ');
        assert(strcmp(bad.kind, 'ERR'));
        caught = false;
        try
            T.nosuchmember;
        catch err
            caught = strcmp(err.identifier, 'MATLAB:noSuchMethodOrField');
        end
        assert(caught);
    "#);
}
