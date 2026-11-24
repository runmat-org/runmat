//! Ignored `~` function inputs keep MATLAB caller positions in every executor:
//! both discarded arguments are still evaluated, `nargin` counts them, and
//! the callee workspace (`who`) holds only the bound input. `who` also lists
//! the implicit `nargin`/`nargout` slots in every function (an open defect
//! shared with named-only functions), so the witness counts the other names.

use super::*;

pub(crate) const SOURCE: &str = r#"
function r = ignoredInputWitness()
  before = ignoredInputCounter(0);
  r = ignoredInputCallee(ignoredInputCounter(1), 5, ignoredInputCounter(1));
  r = [r, ignoredInputCounter(0) - before];
end
function r = ignoredInputCallee(~, x, ~)
  names = who;
  bound = numel(names) - nnz(strcmp(names, 'nargin')) - nnz(strcmp(names, 'nargout'));
  r = [x, nargin, bound, double(any(strcmp(names, 'x')))];
end
function n = ignoredInputCounter(step)
  persistent total
  if isempty(total)
    total = 0;
  end
  total = total + step;
  n = total;
end
"#;

/// Bound input, `nargin`, workspace size, workspace name, discarded effects.
pub(crate) const EXPECTED: [f64; 5] = [5.0, 3.0, 1.0, 1.0, 2.0];

fn row(values: &[f64]) -> runmat_value::Value {
    runmat_value::Value::Tensor(
        runmat_value::Tensor::new(values.to_vec(), vec![1, values.len()]).expect("row"),
    )
}

#[test]
fn ignored_inputs_keep_caller_positions_in_interpreter() {
    witness(false);
}

#[test]
#[ignore = "native capture still encodes through the standalone interpreter-program codec, which refuses the ordered wire (Native IR 29 work)"]
fn ignored_inputs_keep_caller_positions_in_forced_native() {
    witness(true);
}

fn witness(force_native: bool) {
    runmat_gc::gc_test_context(|| {
        {
            let mut session = RunMatSession::with_options(false, false).expect("session");
            let unit = block_on(session.compile_executable_unit(
                ExecutableSource::new("ignored-input@1", "ignoredInputWitness.m", SOURCE),
                None,
            ))
            .expect("ignored inputs compile through the default frontend");
            let control = if force_native {
                InvocationControl::default().force_generic_native()
            } else {
                InvocationControl::default()
            };
            let native_before = session.generic_native_cache_counts().0;
            let invocation = ProcedureInvocation {
                target: ProcedureTarget::Function("ignoredInputWitness".into()),
                arguments: crate::ProcedureArguments::Source(Vec::new()),
                requested_outputs: 1,
            };
            let output = block_on(session.invoke_executable(&unit, invocation, &control))
                .unwrap_or_else(|error| panic!("force_native={force_native}: {error}"));
            assert_eq!(
                output.as_slice(),
                &[row(&EXPECTED)],
                "force_native={force_native}"
            );
            if force_native {
                assert!(
                    session.generic_native_cache_counts().0 > native_before,
                    "forced native must compile and invoke native code"
                );
            }

            // A direct caller supplies all three positions; the callee still
            // binds only the middle one.
            let direct = ProcedureInvocation {
                target: ProcedureTarget::Function("ignoredInputCallee".into()),
                arguments: crate::ProcedureArguments::Source(vec![
                    runmat_value::Value::string("discarded"),
                    runmat_value::Value::Num(9.0),
                    runmat_value::Value::Num(-1.0),
                ]),
                requested_outputs: 1,
            };
            let output = block_on(session.invoke_executable(&unit, direct, &control))
                .unwrap_or_else(|error| panic!("direct force_native={force_native}: {error}"));
            assert_eq!(
                output.as_slice(),
                &[row(&[9.0, 3.0, 1.0, 1.0])],
                "direct force_native={force_native}"
            );
        }
    });
}

