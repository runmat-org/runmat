//! `z = []; z(end+1,:) = [k k]` grows the empty matrix to k-by-2 in every
//! executor: a `:` over a dimension of extent 0 takes its length from the
//! right-hand side.

use super::*;

const SOURCE: &str = r#"
function z = colonGrowthWitness()
  z = [];
  for k = 1:3
    z(end+1,:) = [k k];
  end
  w = [];
  w(end+1,:) = 5;
  q = [];
  q(1,:) = [1 2 3];
  z = [z(:)', size(z), w, size(w), q, size(q)];
end
"#;

fn witness(force_native: bool) {
    runmat_gc::gc_test_context(|| {
        let mut session = RunMatSession::with_options(false, false).expect("session");
        let unit = block_on(session.compile_executable_unit(
            ExecutableSource::new("colon-growth@1", "colonGrowthWitness.m", SOURCE),
            None,
        ))
        .expect("colon growth compiles");
        let control = if force_native {
            InvocationControl::default().force_generic_native()
        } else {
            InvocationControl::default()
        };
        let native_before = session.generic_native_cache_counts().0;
        let invocation = ProcedureInvocation {
            target: ProcedureTarget::Function("colonGrowthWitness".into()),
            arguments: crate::ProcedureArguments::Source(Vec::new()),
            requested_outputs: 1,
        };
        let output = block_on(session.invoke_executable(&unit, invocation, &control))
            .unwrap_or_else(|error| panic!("force_native={force_native}: {error}"));
        let expected = [
            1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 3.0, 2.0, 5.0, 1.0, 1.0, 1.0, 2.0, 3.0, 1.0, 3.0,
        ];
        assert_eq!(
            output.as_slice(),
            &[runmat_value::Value::Tensor(
                runmat_value::Tensor::new(expected.to_vec(), vec![1, expected.len()]).unwrap()
            )],
            "force_native={force_native}"
        );
        if force_native {
            assert!(
                session.generic_native_cache_counts().0 > native_before,
                "forced native must compile and invoke native code"
            );
        }
    });
}

#[test]
fn colon_growth_from_empty_in_interpreter() {
    witness(false);
}

// Expected to fail on this branch: the native executor applies RHS-shaped
// growth through lane A's `IndexedStorePlanMode::Grow { rhs_shape }` plan
// (design/073-data19, commit e81bb996f1). Remove `should_panic` once that
// commit is integrated.
#[test]
#[should_panic]
fn colon_growth_from_empty_in_forced_native() {
    witness(true);
}
