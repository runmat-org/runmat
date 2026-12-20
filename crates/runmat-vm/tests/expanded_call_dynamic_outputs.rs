#[path = "support/mod.rs"]
mod test_helpers;

#[test]
fn expanded_arguments_with_indexed_output_targets() {
    let source = r#"
        function [x, y] = two(varargin)
            x = numel(varargin);
            y = 10 * sum([varargin{:}]);
        end
        c = {1, [2 3]}; M = cell(1, 2);
        [~, M{2}] = two(c{2});
        assert(M{2} == 50);
        s = struct(); s.w = 5; [a, s.f] = two(s.w);
        assert(a == 1 && s.f == 50);
        outputs = cell(1, 2); [outputs{:}] = two(c{:});
        assert(outputs{1} == 2 && outputs{2} == 60);
        t = struct(); t.f = {1, 5}; N = cell(1, 2); [~, N{2}] = two(t.f{2});
        assert(N{2} == 50);
    "#;
    let bytecode = test_helpers::compile_source(source).expect("expanded calls compile");
    test_helpers::interpret_with_program_source(&bytecode, "/tmp/expanded_outputs.m", source)
        .expect("expanded calls execute");
}
