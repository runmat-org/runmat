//! Selected Runtime bridge for explicit, already-open native Figure placement.

use super::{error, source_error, NativeGraphicsAttachment, RuntimeGraphicsPresentationService};
use crate::builtins::plotting::{properties, state};
use crate::context::{host_allocation::CapturedHostAllocation, RuntimeContext};
use crate::{build_runtime_error, RuntimeError};
use runmat_plot::gui::host_loop::{
    NativePlacementDisposition, NativePlacementError, NativePlacementReceipt,
};
use runmat_plot::presentation::WindowPlacement;
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef, Value};
use std::future::{poll_fn, Future};
use std::pin::Pin;
use std::task::Poll;

impl NativeGraphicsAttachment {
    /// Move an explicit, already-open Figure in this selected native host.
    /// This staged entry is not exposed as a language builtin.
    pub async fn move_existing_figure_in_context(
        &self,
        runtime: &RuntimeContext,
        target: &Value,
        location: Option<&Value>,
    ) -> Result<NativePlacementReceipt, RuntimeError> {
        if !cfg!(windows) {
            return Err(source_error(
                "native Figure placement is unavailable",
                NativePlacementError::Unsupported,
            ));
        }
        let owner = CapturedHostAllocation::capture(runtime)
            .map_err(|source| source_error("cannot capture placement authority", source))?;
        if owner.is_managed() {
            return Err(error(
                "native Figure placement is not admitted in a finite session",
            ));
        }
        self.check_placement_context(runtime)?;
        let selected = properties::select_graphics_property(target, "movegui")?
            .ok_or_else(|| error("placement requires an exact Figure handle"))?;
        let GraphicsReceiverKind::Figure { figure } = selected.receiver().kind() else {
            return Err(error("placement requires an exact Figure handle"));
        };
        let placement = parse_location(location)?;
        let receiver = selected.receiver();
        owner
            .check(runtime)
            .map_err(|source| source_error("placement authority changed", source))?;
        let mut ticket = {
            let windows = self.0.windows.borrow();
            let window = windows
                .get(&figure)
                .filter(|window| window.receiver.shares_lease(receiver))
                .ok_or_else(|| error("selected Figure has no open native window"))?;
            self.0
                .opener
                .place(&window.receipt, placement)
                .map_err(|source| source_error("native Figure placement was refused", source))?
        };
        let check = || {
            owner
                .check(runtime)
                .map_err(|source| source_error("placement authority changed", source))?;
            self.check_placement_context(runtime)?;
            self.check_placement_receiver(figure, receiver)
        };
        let cpu = runtime.cpu_cooperation();
        let completion = cpu
            .await_cancellable(poll_fn(|cx| {
                if let Err(source) = check() {
                    return Poll::Ready(Err(source));
                }
                match Pin::new(&mut ticket).poll(cx) {
                    Poll::Pending => Poll::Pending,
                    Poll::Ready(result) => Poll::Ready(check().map(|()| result)),
                }
            }))
            .await;

        match completion {
            Ok(Ok(Ok(receipt))) => Ok(receipt),
            Ok(Ok(Err(source))) => Err(placement_failure(ticket.abandon(), source)),
            Ok(Err(source)) => Err(placement_failure(ticket.abandon(), source)),
            Err(source) => Err(placement_failure(ticket.abandon(), source)),
        }
    }

    fn check_placement_context(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        let selected = runtime
            .service_ports()
            .graphics_presentation()
            .is_some_and(|selected| {
                std::ptr::addr_eq(
                    selected.as_ref(),
                    self as &dyn RuntimeGraphicsPresentationService,
                )
            });
        if !selected
            || self.0.closed.get()
            || self.0.opener.is_closed()
            || !self
                .0
                .callbacks
                .upgrade()
                .is_some_and(|queue| queue.belongs_to(runtime.local_identity()))
        {
            return Err(error(
                "the original selected native graphics attachment is unavailable",
            ));
        }
        Ok(())
    }

    fn check_placement_receiver(
        &self,
        figure: u32,
        receiver: &GraphicsReceiverRef,
    ) -> Result<(), RuntimeError> {
        if !state::graphics_receiver_valid(receiver)
            || !self
                .0
                .windows
                .borrow()
                .get(&figure)
                .is_some_and(|owned| owned.receiver.shares_lease(receiver))
        {
            return Err(error("the original native Figure window has retired"));
        }
        Ok(())
    }
}

fn placement_failure(
    disposition: NativePlacementDisposition,
    source: impl crate::runtime_error::RuntimeErrorSourceBound,
) -> RuntimeError {
    let message = match disposition {
        NativePlacementDisposition::NotApplied => "native Figure placement was not applied",
        NativePlacementDisposition::Indeterminate => {
            "native Figure placement may have taken effect"
        }
        NativePlacementDisposition::Observed => {
            "native Figure placement was observed before the invocation retired"
        }
    };
    build_runtime_error(message)
        .with_builtin("movegui")
        .with_identifier("RunMat:graphics:NativeWindowPlacement")
        .with_source(source)
        .build()
}

fn parse_location(location: Option<&Value>) -> Result<WindowPlacement, RuntimeError> {
    let invalid = || {
        build_runtime_error(
            "location must be a placement name or a finite real two-element offset vector",
        )
        .with_builtin("movegui")
        .with_identifier("RunMat:movegui:InvalidLocation")
        .build()
    };
    let Some(location) = location else {
        return Ok(WindowPlacement::Onscreen);
    };
    let name = |name: &str| WindowPlacement::named(name).ok_or_else(invalid);
    match location {
        Value::String(text) => name(text.as_str().ok_or_else(invalid)?),
        Value::StringArray(array) if array.shape() == [1, 1] => {
            array.validate_layout().map_err(|_| invalid())?;
            name(array.data()[0].as_str().ok_or_else(invalid)?)
        }
        Value::CharArray(array) if matches!(array.shape(), [1, 1..=9]) => {
            array.validate_layout().map_err(|_| invalid())?;
            // The longest placement name has nine ASCII letters. Reject
            // everything else before copying or decoding any part of a value.
            let mut ascii = [0u8; 9];
            for (byte, unit) in ascii.iter_mut().zip(array.data()) {
                if !unit.is_ascii() {
                    return Err(invalid());
                }
                *byte = unit.raw() as u8;
            }
            name(std::str::from_utf8(&ascii[..array.data().len()]).map_err(|_| invalid())?)
        }
        Value::Tensor(array) if matches!(array.shape(), [1, 2] | [2, 1]) => {
            array.validate_shape().map_err(|_| invalid())?;
            let offsets = || -> Option<[f64; 2]> {
                if let Some(&[x, y]) = array.as_f64_slice() {
                    Some([x, y])
                } else if let Some(&[x, y]) = array.as_f32_slice() {
                    Some([f64::from(x), f64::from(y)])
                } else {
                    // Bound exact integer offsets to the coordinate width of
                    // this adapter, rather than rounding a wider integer.
                    let integers = array.integer_storage()?;
                    Some([
                        f64::from(integers.value_at(0)?.try_to_i32()?),
                        f64::from(integers.value_at(1)?.try_to_i32()?),
                    ])
                }
            };
            let [x, y] = offsets().ok_or_else(invalid)?;
            if !x.is_finite() || !y.is_finite() {
                return Err(invalid());
            }
            Ok(WindowPlacement::Edges { x, y })
        }
        _ => Err(invalid()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::{CharArray, IntegerStorage, Tensor};

    #[test]
    fn explicit_placement_accepts_bounded_named_and_real_vector_forms() {
        assert_eq!(parse_location(None).unwrap(), WindowPlacement::Onscreen);
        for label in [
            "north",
            "south",
            "east",
            "west",
            "northeast",
            "northwest",
            "southeast",
            "southwest",
            "center",
            "onscreen",
        ] {
            let expected = WindowPlacement::named(label).unwrap();
            assert_eq!(
                parse_location(Some(&Value::String(label.to_owned().into()))).unwrap(),
                expected
            );
            assert_eq!(
                parse_location(Some(&Value::CharArray(CharArray::new_row(label)))).unwrap(),
                expected
            );
        }
        let tensor = Value::Tensor(Tensor::new(vec![-10.5, 20.0], vec![2, 1]).unwrap());
        assert_eq!(
            parse_location(Some(&tensor)).unwrap(),
            WindowPlacement::Edges { x: -10.5, y: 20.0 }
        );
        let integer = Value::Tensor(
            Tensor::new_integer(IntegerStorage::I64(vec![25, -10]), vec![1, 2]).unwrap(),
        );
        assert_eq!(
            parse_location(Some(&integer)).unwrap(),
            WindowPlacement::Edges { x: 25.0, y: -10.0 }
        );
        let wide = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 0]), vec![1, 2]).unwrap(),
        );
        assert!(parse_location(Some(&wide)).is_err());
        let invalid = Value::Tensor(Tensor::new(vec![f64::NAN, 0.0], vec![1, 2]).unwrap());
        assert!(parse_location(Some(&invalid)).is_err());
        assert!(parse_location(Some(&Value::String("centered".to_owned().into()))).is_err());
    }
}
