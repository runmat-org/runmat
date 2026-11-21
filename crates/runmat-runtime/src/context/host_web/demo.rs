//! Select known examples destinations before submitting to the original host.

use super::invocation::{scalar_text_argument, ExternalWebAdmission, WebTextArgumentError};
use super::{ExternalWebLaunch, ExternalWebTarget, RuntimeContext};
use crate::context::host_allocation::require_unbounded_workspace;
use crate::RuntimeError;
use runmat_value::Value;

const FEATURED_EXAMPLES: &str = "https://github.com/runmat-org/runmat-examples";

enum ProductKind {
    Matlab,
    Simulink,
    Toolbox,
    Blockset,
}

impl ProductKind {
    fn parse(name: &str) -> Result<Self, RuntimeError> {
        match name {
            "matlab" => Ok(Self::Matlab),
            "simulink" => Ok(Self::Simulink),
            "toolbox" => Ok(Self::Toolbox),
            "blockset" => Ok(Self::Blockset),
            _ => Err(invalid(
                "type must be matlab, simulink, toolbox, or blockset",
            )),
        }
    }

    fn address(self, name: Option<&str>) -> Result<&'static str, RuntimeError> {
        const MATLAB: &str = "https://www.mathworks.com/help/releases/R2026a/matlab/examples.html";
        const SIMULINK: &str =
            "https://www.mathworks.com/help/releases/R2026a/simulink/examples.html";
        const STATS: &str = "https://www.mathworks.com/help/releases/R2026a/stats/examples.html";
        const VISION: &str = "https://www.mathworks.com/help/releases/R2026a/vision/examples.html";
        const SLCONTROL: &str =
            "https://www.mathworks.com/help/releases/R2026a/slcontrol/examples.html";
        const MCB: &str = "https://www.mathworks.com/help/releases/R2026a/mcb/examples.html";
        Ok(match (self, name) {
            (Self::Matlab, None) => MATLAB,
            (Self::Simulink, None) => SIMULINK,
            (Self::Toolbox, Some("stats")) => STATS,
            (Self::Toolbox, Some("vision")) => VISION,
            (Self::Simulink, Some("slcontrol")) => SLCONTROL,
            (Self::Blockset, Some("mcb")) => MCB,
            (Self::Matlab, Some(_)) => return Err(invalid("matlab does not take a short name")),
            (Self::Toolbox | Self::Blockset, None) => {
                return Err(invalid("toolbox and blockset require a product short name"));
            }
            (_, Some(_)) => {
                return Err(error(
                    "RunMat:demo:ExamplesUnavailable",
                    "there is no verified examples destination for this product selection",
                ));
            }
        })
    }
}

impl RuntimeContext {
    /// Dispatch through the session's selected browser, with no Viewer fallback.
    pub(crate) async fn execute_selected_demo_call<'a>(
        &self,
        args: impl IntoIterator<Item = &'a Value>,
        outputs: usize,
    ) -> Result<(), RuntimeError> {
        if outputs != 0 {
            return Err(invalid("demo does not return outputs"));
        }
        require_unbounded_workspace(
            Some(self),
            "demo",
            "the selected browser launch does not support a managed workspace",
        )?;
        let admission = ExternalWebAdmission::capture(self, "demo")?;
        let address = selected_address(args)?;
        let target = ExternalWebTarget::parse(address).map_err(|_| {
            error(
                "RunMat:demo:ExamplesUnavailable",
                "the configured examples destination is invalid",
            )
        })?;
        let launch = admission
            .acknowledge(self, self.launch_external_web(target))
            .await;
        match launch {
            Ok(ExternalWebLaunch::Opened) => Ok(()),
            Ok(ExternalWebLaunch::NoBrowser) => Err(browser_unavailable()),
            Ok(ExternalWebLaunch::LaunchFailed) => Err(error(
                "RunMat:demo:BrowserLaunchFailed",
                "the selected browser could not open the examples",
            )),
            Err(error) if error.identifier() == Some("RunMat:host:ExternalWebUnavailable") => {
                Err(browser_unavailable())
            }
            Err(error) => Err(error),
        }
    }
}

fn selected_address<'a>(
    args: impl IntoIterator<Item = &'a Value>,
) -> Result<&'static str, RuntimeError> {
    let mut args = args.into_iter();
    let Some(kind) = args.next() else {
        return Ok(FEATURED_EXAMPLES);
    };
    let name = args.next();
    if args.next().is_some() {
        return Err(invalid("expected zero, one, or two input arguments"));
    }
    let kind = demo_text(kind)?;
    let product = ProductKind::parse(&kind)?;
    let name = name.map(demo_text).transpose()?;
    product.address(name.as_deref())
}

fn demo_text(value: &Value) -> Result<std::borrow::Cow<'_, str>, RuntimeError> {
    let text = scalar_text_argument(value).map_err(|error| match error {
        WebTextArgumentError::InvalidCodeUnits => invalid("text contains malformed UTF-16"),
        WebTextArgumentError::NotScalarText => {
            invalid("product arguments must be string scalars or character vectors")
        }
    })?;
    if text.is_empty() || text.trim() != text || text.chars().any(char::is_control) {
        return Err(invalid(
            "product arguments must be nonempty text without padding or controls",
        ));
    }
    Ok(text)
}

fn invalid(message: &'static str) -> RuntimeError {
    error("RunMat:demo:InvalidArgument", message)
}

fn browser_unavailable() -> RuntimeError {
    error(
        "RunMat:demo:BrowserUnavailable",
        "opening examples requires an available browser in the selected session",
    )
}

fn error(identifier: &'static str, message: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!("demo: {message}"))
        .with_builtin("demo")
        .with_identifier(identifier)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
