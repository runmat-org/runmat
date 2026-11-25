//! Device-loss bookkeeping for a renderer whose GPU device can be lost at any
//! time (a browser can destroy a WebGPU device, for example after a driver
//! reset). The host reports loss from the device's `lost` notification. Before
//! any GPU work the renderer asks [`DeviceLoss::gate`] what to do:
//!
//! 1. The first call after a loss returns [`LossGate::StartRecreation`]. The
//!    renderer starts requesting a new device and reports the loss as an error
//!    for that call.
//! 2. While the request runs, calls return [`LossGate::Recreating`] and the
//!    renderer reports an error without touching the GPU.
//! 3. Once the new device is ready, the next call returns
//!    [`LossGate::Rebuild`]; the renderer moves onto it and presents.
//! 4. If the request failed, that call reports the failure and the following
//!    call starts a new request.
//!
//! Each device watch has a generation, so a late notification from a device
//! that was already replaced is ignored.

enum Recreation<D> {
    Idle,
    Pending,
    Ready(D),
    Failed(String),
}

pub struct DeviceLoss<D> {
    generation: u64,
    lost: Option<String>,
    recreation: Recreation<D>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum LossGate<D> {
    Live,
    StartRecreation(String),
    Recreating(String),
    Rebuild(D),
    Failed(String),
}

impl<D> Default for DeviceLoss<D> {
    fn default() -> Self {
        Self {
            generation: 0,
            lost: None,
            recreation: Recreation::Idle,
        }
    }
}

impl<D> DeviceLoss<D> {
    /// The generation a new device watch reports with.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Record that the device watched under `generation` was lost.
    pub fn mark_lost(&mut self, generation: u64, message: String) {
        if generation == self.generation && self.lost.is_none() {
            self.lost = Some(message);
        }
    }

    /// Store the outcome of a device request started by `StartRecreation`.
    pub fn finish_recreation(&mut self, outcome: Result<D, String>) {
        if matches!(self.recreation, Recreation::Pending) {
            self.recreation = match outcome {
                Ok(device) => Recreation::Ready(device),
                Err(error) => Recreation::Failed(error),
            };
        }
    }

    pub fn is_lost(&self) -> bool {
        self.lost.is_some()
    }

    /// Decide what the renderer does before its next GPU work.
    pub fn gate(&mut self) -> LossGate<D> {
        let Some(message) = self.lost.as_ref() else {
            return LossGate::Live;
        };
        match std::mem::replace(&mut self.recreation, Recreation::Idle) {
            Recreation::Idle => {
                self.recreation = Recreation::Pending;
                LossGate::StartRecreation(message.clone())
            }
            Recreation::Pending => {
                self.recreation = Recreation::Pending;
                LossGate::Recreating(message.clone())
            }
            Recreation::Ready(device) => {
                self.lost = None;
                self.generation += 1;
                LossGate::Rebuild(device)
            }
            Recreation::Failed(error) => LossGate::Failed(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loss_reports_until_a_recreated_device_is_ready_then_rebuilds_once() {
        let mut loss = DeviceLoss::<u32>::default();
        assert_eq!(loss.gate(), LossGate::Live);
        let first = loss.generation();
        loss.mark_lost(first, "destroyed".into());
        assert_eq!(loss.gate(), LossGate::StartRecreation("destroyed".into()));
        assert_eq!(loss.gate(), LossGate::Recreating("destroyed".into()));
        loss.finish_recreation(Err("no adapter".into()));
        assert_eq!(loss.gate(), LossGate::Failed("no adapter".into()));
        assert_eq!(loss.gate(), LossGate::StartRecreation("destroyed".into()));
        loss.finish_recreation(Ok(7));
        assert_eq!(loss.gate(), LossGate::Rebuild(7));
        assert_eq!(loss.gate(), LossGate::Live);
        // A late notice from the replaced device is ignored.
        loss.mark_lost(first, "late".into());
        assert_eq!(loss.gate(), LossGate::Live);
        loss.mark_lost(loss.generation(), "again".into());
        assert_eq!(loss.gate(), LossGate::StartRecreation("again".into()));
        // An outcome nobody asked for is not kept.
        let mut idle = DeviceLoss::<u32>::default();
        idle.finish_recreation(Ok(1));
        assert_eq!(idle.gate(), LossGate::Live);
    }
}
