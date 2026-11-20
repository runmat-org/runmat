use super::*;
use crate::interpreter::dispatch::stack::emit_script_secret_mask;
use runmat_mir::LocalScriptSecretUse;
use std::future::Future;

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
        LocalScriptSecretUse::ReadWithoutEcho | LocalScriptSecretUse::ReadWithMaskedEcho => {
            // Both forms return the same ordinary value. The masked form's
            // echo belongs to the instruction after the assignment store.
            Ok(Publication::Value(read().await?))
        }
    }
}

fn secret_error(identifier: &'static str, text: &'static str) -> RuntimeError {
    crate::interpreter::errors::mex(identifier, text)
}

fn publish<T>(
    publication: Publication<T>,
    push_value: impl FnOnce(T) -> Result<(), RuntimeError>,
    emit_mask: impl FnOnce() -> Result<(), RuntimeError>,
) -> Result<(), RuntimeError> {
    match publication {
        Publication::Nothing => Ok(()),
        Publication::Mask => emit_mask(),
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
        emit_script_secret_mask,
    )?;
    Ok(Some(DispatchHandled::Generic(
        DispatchDecision::FallThrough,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interpreter::dispatch::stack::SCRIPT_SECRET_STATEMENT_MASK;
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
            LocalScriptSecretUse::ReadWithMaskedEcho,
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
            publish(
                result.unwrap(),
                |value| {
                    values.push(value);
                    Ok(())
                },
                || {
                    console.push(SCRIPT_SECRET_STATEMENT_MASK);
                    Ok(())
                },
            )
            .unwrap();
        }
        assert_eq!((probes.get(), reads.get()), (2, 2));
        assert_eq!(values, [TEXT, TEXT]);
        // A successful read only publishes a value. Assignment echo is a
        // distinct, fixed-mask instruction following the binding store.
        assert_eq!(console, [SCRIPT_SECRET_STATEMENT_MASK]);
    }
}
