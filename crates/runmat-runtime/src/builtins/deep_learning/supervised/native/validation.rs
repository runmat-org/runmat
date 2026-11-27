//! trainingOptions `ValidationData`: the network is evaluated on held-out
//! predictors every `ValidationFrequency` iterations and after the last
//! iteration, the way `predict` runs it (dropout off, batch normalization with
//! the trained statistics). Validation never changes the network.

use runmat_value::{ObjectInstance, Tensor, Value};

use crate::builtins::deep_learning::model::{
    execution::host::network::HostValue,
    plan::host::{admit_training_geometry, HostNetworkPlan},
};
use crate::BuiltinResult;

use super::super::LossKind;
use super::admission::{TrainingCaller, TrainingTarget};
use super::loss::{self, PredictionDomain};

pub(super) struct Validation<'a> {
    predictors: &'a Value,
    target: Tensor,
}

/// One validation: the loss, and the accuracy in percent for classification.
pub(super) struct ValidationResult {
    pub(super) loss: f64,
    pub(super) accuracy: Option<f64>,
}

impl<'a> Validation<'a> {
    pub(super) async fn admit(
        caller: TrainingCaller,
        loss_kind: LossKind,
        source: &Value,
        layers: &[Value],
        predictors: &'a Value,
        responses: &Value,
    ) -> BuiltinResult<Self> {
        let function = caller.function();
        let geometry = admit_training_geometry(source, predictors, false, function)?;
        let target = TrainingTarget::admit(
            caller,
            Some(loss_kind),
            layers,
            responses,
            &geometry.output_axes,
        )?
        .prepare(geometry.precision)
        .await?;
        loss::admit_target(
            &target,
            &geometry.output_axes,
            loss_kind == LossKind::Classification,
            function,
        )?;
        Ok(Self { predictors, target })
    }

    pub(super) async fn evaluate(
        &self,
        network: &ObjectInstance,
        loss_kind: LossKind,
        domain: PredictionDomain,
        runtime: Option<&crate::context::RuntimeContext>,
        function: &'static str,
    ) -> BuiltinResult<ValidationResult> {
        let plan = HostNetworkPlan::admit(network, self.predictors, "predict")?;
        let prepared = plan.prepare().await?;
        let input = prepared.prepare_input(self.predictors).await?;
        let execution = prepared.execute(input, false, runtime).await?;
        let HostValue::Real(prediction) = &execution.value else {
            return Err(crate::builtins::deep_learning::deep_learning_error(
                function,
                format!("{function}: validation requires a real network output"),
            ));
        };
        Ok(match loss_kind {
            LossKind::Regression => ValidationResult {
                loss: loss::mse(prediction, &self.target, &execution.axes, function)?.value,
                accuracy: None,
            },
            LossKind::Classification => ValidationResult {
                loss: loss::crossentropy(
                    prediction,
                    &self.target,
                    &execution.axes,
                    domain,
                    function,
                )?
                .value,
                accuracy: Some(loss::accuracy(
                    prediction,
                    &self.target,
                    &execution.axes,
                    function,
                )?),
            },
        })
    }
}
