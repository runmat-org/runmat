//! A function workspace lists only the variables the function holds. MATLAB
//! answers `nargin` and `nargout` as functions of the running call, so `who`
//! omits them while `nargin`, `nargout` and `eval('nargin')` still report the
//! call's counts.

use super::*;

const SOURCE: &str = r#"
function r = workspaceNamesWitness()
  [r, ~] = workspaceNamesCallee(1, 2);
end
function [r, s] = workspaceNamesCallee(a, b)
  x = a + b;
  names = who;
  r = [numel(names), double(any(strcmp(names, 'nargin'))), ...
       double(any(strcmp(names, 'nargout'))), double(any(strcmp(names, 'a')) && any(strcmp(names, 'b')) && any(strcmp(names, 'x'))), ...
       nargin, nargout, eval('nargin'), eval('nargout')];
  s = x;
end
"#;

/// Names listed, `nargin` listed, `nargout` listed, the three real variables
/// listed, then `nargin`, `nargout`, `eval('nargin')` and `eval('nargout')`.
const EXPECTED: [f64; 8] = [3.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0, 2.0];

#[test]
fn function_workspace_omits_implicit_call_counts_in_interpreter() {
    witness(false);
}

#[test]
fn function_workspace_omits_implicit_call_counts_in_forced_native() {
    witness(true);
}

fn witness(force_native: bool) {
    runmat_gc::gc_test_context(|| {
        let mut session = RunMatSession::with_options(false, false).expect("session");
        let unit = block_on(session.compile_executable_unit(
            ExecutableSource::new("workspace-names@1", "workspaceNamesWitness.m", SOURCE),
            None,
        ))
        .expect("compile workspace names witness");
        let control = if force_native {
            InvocationControl::default().force_generic_native()
        } else {
            InvocationControl::default()
        };
        let invocation = ProcedureInvocation {
            target: ProcedureTarget::Function("workspaceNamesWitness".into()),
            arguments: crate::ProcedureArguments::Source(Vec::new()),
            requested_outputs: 1,
        };
        let output = block_on(session.invoke_executable(&unit, invocation, &control))
            .unwrap_or_else(|error| panic!("force_native={force_native}: {error}"));
        assert_eq!(
            output.as_slice(),
            &[runmat_value::Value::Tensor(
                runmat_value::Tensor::new(EXPECTED.to_vec(), vec![1, EXPECTED.len()]).expect("row")
            )],
            "force_native={force_native}"
        );
    });
}
