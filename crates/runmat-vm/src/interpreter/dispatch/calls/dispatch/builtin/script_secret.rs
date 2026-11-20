use super::*;
use runmat_mir::LocalScriptSecretUse;
use std::future::Future;

const STATEMENT_MASK: &str = "************";

enum Publication<T> {
    Nothing,
    Mask,
    Value(T),
}

async fn selected_publication<Probe, Read, T>(
    mode: LocalScriptSecretUse,
    probe: impl FnOnce() -> Probe,
    read: impl FnOnce() -> Read,
) -> Result<Publication<T>, RuntimeError>
where
    Probe: Future<Output = Result<(), RuntimeError>>,
    Read: Future<Output = Result<T, RuntimeError>>,
{
    match mode {
        LocalScriptSecretUse::MaskedProbe => {
            probe().await?;
            Ok(Publication::Mask)
        }
        LocalScriptSecretUse::SilentProbe => {
            probe().await?;
            Ok(Publication::Nothing)
        }
        LocalScriptSecretUse::ReadWithoutEcho => Ok(Publication::Value(read().await?)),
        LocalScriptSecretUse::RefuseAssignmentEcho => Err(secret_error(
            "RunMat:getSecret:OutputUse",
            "Suppress automatic assignment output with a semicolon before reading a secret",
        )),
    }
}

fn secret_error(identifier: &'static str, text: &'static str) -> RuntimeError {
    crate::interpreter::errors::mex(identifier, text)
}

fn publish<T>(
    publication: Publication<T>,
    push_value: impl FnOnce(T) -> Result<(), RuntimeError>,
    emit: impl FnOnce(&'static str) -> Result<(), RuntimeError>,
) -> Result<(), RuntimeError> {
    match publication {
        Publication::Nothing => Ok(()),
        Publication::Mask => emit(STATEMENT_MASK),
        Publication::Value(value) => push_value(value),
    }
}

pub(super) async fn dispatch(
    ctx: CallDispatchContext<'_>,
    mode: LocalScriptSecretUse,
) -> Result<Option<DispatchHandled>, RuntimeError> {
    // The native host is wired independently. Until it explicitly admits a
    // foreground vault, neither branch may open a store or resolve a fallback.
    let unavailable = || {
        secret_error(
            "RunMat:getSecret:Unavailable",
            "The selected host does not provide a script vault",
        )
    };
    let publication = selected_publication(
        mode,
        || std::future::ready(Err(unavailable())),
        || std::future::ready(Err(unavailable())),
    )
    .await?;
    let _argument = crate::call::builtins::collect_call_args(ctx.stack, 1)?;
    publish(
        publication,
        |value: String| ctx.stack.try_push(Value::string(value)),
        |text| {
            runmat_runtime::console::record_console_line(
                runmat_runtime::console::ConsoleStream::Stdout,
                text,
            )
        },
    )?;
    Ok(Some(DispatchHandled::Generic(
        DispatchDecision::FallThrough,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn verified_use_cannot_publish_plaintext_as_automatic_output() {
        const TEXT: &str = "synthetic secret fixture";
        let probes = Cell::new(0);
        let reads = Cell::new(0);
        let mut console = Vec::new();
        let mut values = Vec::new();
        for mode in [
            LocalScriptSecretUse::MaskedProbe,
            LocalScriptSecretUse::SilentProbe,
            LocalScriptSecretUse::ReadWithoutEcho,
            LocalScriptSecretUse::RefuseAssignmentEcho,
        ] {
            let result = futures::executor::block_on(selected_publication(
                mode,
                || {
                    probes.set(probes.get() + 1);
                    std::future::ready(Ok(()))
                },
                || {
                    reads.set(reads.get() + 1);
                    std::future::ready(Ok(TEXT.to_owned()))
                },
            ));
            if mode == LocalScriptSecretUse::RefuseAssignmentEcho {
                assert!(
                    matches!(result, Err(error) if error.identifier() == Some("RunMat:getSecret:OutputUse"))
                );
                continue;
            }
            publish(
                result.unwrap(),
                |value| {
                    values.push(value);
                    Ok(())
                },
                |text| {
                    console.push(text);
                    Ok(())
                },
            )
            .unwrap();
        }
        assert_eq!((probes.get(), reads.get()), (2, 1));
        assert_eq!(values, [TEXT]);
        assert_eq!(console, [STATEMENT_MASK]);
    }
}
