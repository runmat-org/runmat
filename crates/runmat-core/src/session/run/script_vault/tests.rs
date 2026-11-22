use std::cell::RefCell;

use futures::executor::block_on;
use runmat_execution::CancellationToken;
use runmat_runtime::console::ConsoleStream;
use runmat_runtime::context::{
    RuntimeServiceFuture, ScriptSecretName, ScriptSecretValue, ScriptVaultError, ScriptVaultQuery,
    ScriptVaultReply,
};

use super::*;

const ALIAS: &str = "core/fixture";
const SYNTHETIC_VALUE: &str = "in-memory-synthetic-fixture";
const PUBLIC_LINE: &str = "ordinary public output";

#[derive(Default)]
struct MemoryVault {
    queries: RefCell<Vec<ScriptVaultQuery>>,
}

impl RuntimeScriptSecretVault for MemoryVault {
    fn query(
        &self,
        name: ScriptSecretName,
        query: ScriptVaultQuery,
        _: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ScriptVaultReply, ScriptVaultError>> {
        assert!(name.as_str() == ALIAS, "unexpected fixture alias");
        self.queries.borrow_mut().push(query);
        Box::pin(async move {
            match query {
                ScriptVaultQuery::Probe => Ok(ScriptVaultReply::Found),
                ScriptVaultQuery::Read => {
                    ScriptSecretValue::new(SYNTHETIC_VALUE.to_owned()).map(ScriptVaultReply::Value)
                }
            }
        })
    }
}

#[test]
fn approved_foreground_vault_masks_reads_and_rejects_a_changed_script() {
    crate::tests::with_filesystem_and_gc(exercise_foreground_vault);
}

fn exercise_foreground_vault() {
    let source = format!(
        "getSecret('{ALIAS}')\n\
         getSecret(\"{ALIAS}\");\n\
         intermediate = getSecret('{ALIAS}')\n\
         if strlength(intermediate) ~= {}\n\
             error('the fixture read did not produce its expected string')\n\
         end\n\
         fprintf('{PUBLIC_LINE}\\n');\n\
         terminal = getSecret('{ALIAS}')\n",
        SYNTHETIC_VALUE.len(),
    );
    let directory = tempfile::TempDir::new().unwrap();
    let path = directory.path().join("approvedVaultFixture.m");
    std::fs::write(&path, &source).unwrap();
    let path = path.canonicalize().unwrap();
    let request_for = |session: &RunMatSession| {
        ExecutionRequest::for_source(
            SourceInput::Path(path.to_str().unwrap().into()),
            CompatMode::RunMat,
            HostExecutionPolicy::default(),
            session.workspace_handle(),
        )
    };
    let mut session = RunMatSession::with_options(true, false).unwrap();
    assert!(runmat_builtins::builtin_id_by_name(runmat_mir::SCRIPT_SECRET_BUILTIN).is_none());
    let request = request_for(&session);
    let runtime = session.runtime_context.clone();
    {
        let _callback = runtime.enter();
        let refused = block_on(session.preflight_foreground_script_vault(&request));
        assert!(matches!(refused, Err(RunError::Runtime(ref cause))
            if cause.identifier() == Some("RunMat:getSecret:Denied")));
    }
    let challenge = block_on(session.preflight_foreground_script_vault(&request)).unwrap();
    assert!(challenge.canonical_path() == path.as_path());
    assert_eq!(session.stats().total_executions, 0);
    assert!(session.get_variables().unwrap().is_empty());
    assert_eq!(
        block_on(runtime.query_script_secret(ALIAS, ScriptVaultQuery::Probe))
            .unwrap_err()
            .identifier(),
        Some("RunMat:getSecret:Unavailable"),
    );
    let vault = Rc::new(MemoryVault::default());
    let approval = challenge.approve(vault.clone());
    let response = block_on(session.execute_request_with_approved_script_vault(request, approval));
    // Do not format the outcome or any value even if a future regression
    // accidentally sends the fixture text to a public output channel.
    let outcome = response.result.unwrap_or_else(|error| match error {
        RunError::Runtime(cause) => {
            panic!("approved fixture request failed: {:?}", cause.identifier());
        }
        _ => panic!("approved fixture request failed before execution"),
    });
    assert!(
        !outcome.has_errors(),
        "approved fixture reported a language error"
    );
    assert!(
        outcome.flow.is_no_value(),
        "a vault read became the implicit result"
    );
    assert!(
        outcome.display_events.is_empty(),
        "a vault read became an implicit display event",
    );
    let expected = ["************", "************", PUBLIC_LINE, "************"];
    assert!(
        outcome.streams.len() == expected.len()
            && outcome.streams.iter().zip(expected).all(|(entry, line)| {
                entry.stream == ConsoleStream::Stdout && entry.text.strip_suffix('\n') == Some(line)
            }),
        "public console must contain only literal masks and the explicit ordinary line",
    );
    assert_eq!(
        *vault.queries.borrow(),
        [
            ScriptVaultQuery::Probe,
            ScriptVaultQuery::Probe,
            ScriptVaultQuery::Read,
            ScriptVaultQuery::Read,
        ],
    );

    // A fresh session rules out incidental prior workspace bindings as the
    // reason the same path is refused. A replacement must reach no provider.
    let mut fresh = RunMatSession::with_options(true, false).unwrap();
    let changed = request_for(&fresh);
    let old = block_on(fresh.preflight_foreground_script_vault(&changed))
        .unwrap()
        .approve(vault.clone());
    std::fs::write(&path, format!("changed = true;\n{source}")).unwrap();
    let denied = block_on(fresh.execute_request_with_approved_script_vault(changed, old));
    assert!(
        matches!(denied.result, Err(RunError::Runtime(ref cause))
            if cause.identifier() == Some("RunMat:getSecret:Denied")),
        "changed source must be refused by approval, before execution",
    );
    assert_eq!(
        vault.queries.borrow().len(),
        4,
        "changed source queried the vault"
    );

    // A shadow added after approval must not change the resolution of an
    // already approved call or enter the provider.
    std::fs::write(&path, &source).unwrap();
    let mut path_shadowed = RunMatSession::with_options(true, false).unwrap();
    let shadowed_request = request_for(&path_shadowed);
    let original = block_on(path_shadowed.preflight_foreground_script_vault(&shadowed_request))
        .unwrap()
        .approve(vault.clone());
    let shadow_root = tempfile::TempDir::new().unwrap();
    std::fs::write(
        shadow_root.path().join("getSecret.m"),
        "function y = getSecret(x)\n y = x;\n end\n",
    )
    .unwrap();
    {
        let runtime = path_shadowed.runtime_context.clone();
        let _scope = runtime.enter();
        runmat_runtime::builtins::common::path_state::append_to_path(&[shadow_root
            .path()
            .canonicalize()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned()]);
    }
    let denied = block_on(
        path_shadowed.execute_request_with_approved_script_vault(shadowed_request, original),
    );
    assert!(matches!(denied.result, Err(RunError::Runtime(ref cause))
        if cause.identifier() == Some("RunMat:getSecret:Denied")));
    assert_eq!(vault.queries.borrow().len(), 4);

    // Selected compilation still resolves an ordinary lexical declaration.
    std::fs::write(
        &path,
        "actual = getSecret(41); assert(actual == 42);\n\
         function y = getSecret(x)\n y = x + 1;\n end\n",
    )
    .unwrap();
    let mut lexical = RunMatSession::with_options(true, false).unwrap();
    let lexical_request = request_for(&lexical);
    let denied = block_on(lexical.preflight_foreground_script_vault(&lexical_request));
    assert!(matches!(denied, Err(RunError::Runtime(ref cause))
        if cause.identifier() == Some("RunMat:getSecret:Denied")));
    let outcome = block_on(lexical.execute_request(lexical_request))
        .result
        .unwrap();
    assert!(!outcome.has_errors());
    assert_eq!(vault.queries.borrow().len(), 4);
}
