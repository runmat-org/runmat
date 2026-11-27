//! Borrowed numeric Icon input; the Style still owns the original MATLAB value.

use runmat_plot::plots::figure::UiTableIcon;
use runmat_value::{NumericDType, NumericScalar, Tensor, Value};
use std::sync::Arc;

use super::icon_file::fit_to_renderer_bound;
use crate::builtins::{
    image::color::common::{unit_to_dtype, unit_value},
    plotting::{
        coordinate_admission::{terminal, CoordinateWork},
        plotting_error,
    },
};
use crate::{BuiltinResult, RuntimeError};

#[derive(Debug, PartialEq)]
pub(super) struct IconArray<'a> {
    samples: Samples<'a>,
    rows: usize,
    cols: usize,
    channels: usize,
}

#[derive(Debug, PartialEq)]
enum Samples<'a> {
    Scalar(NumericScalar),
    Dense(&'a Tensor),
}

impl<'a> IconArray<'a> {
    pub(super) fn parse(value: &'a Value, work: &CoordinateWork<'_>) -> BuiltinResult<Self> {
        work.check()?;
        let (samples, rows, cols, channels, dtype) = match value {
            Value::Num(number) => (
                Samples::Scalar(NumericScalar::F64(*number)),
                1,
                1,
                1,
                NumericDType::F64,
            ),
            Value::Int(integer) => {
                let value = NumericScalar::from(integer.clone());
                (Samples::Scalar(value), 1, 1, 1, value.numeric_dtype())
            }
            Value::Tensor(tensor) => {
                let shape = tensor.shape();
                let rows = shape.first().copied().unwrap_or(1);
                let cols = shape.get(1).copied().unwrap_or(1);
                let channels = shape.get(2).copied().unwrap_or(1);
                if rows == 0
                    || cols == 0
                    || u32::try_from(rows.max(cols)).is_err()
                    || !matches!(channels, 1 | 3)
                    || tensor.len() != rows * cols * channels
                {
                    return Err(input_error());
                }
                // MATLAB ignores trailing singleton dimensions. They do not
                // create extra planes or require a new shape allocation.
                for extents in shape.get(3..).unwrap_or_default().chunks(128) {
                    work.check()?;
                    if extents.iter().any(|&extent| extent != 1) {
                        return Err(input_error());
                    }
                }
                (
                    Samples::Dense(tensor),
                    rows,
                    cols,
                    channels,
                    tensor.numeric_dtype(),
                )
            }
            _ => return Err(input_error()),
        };
        if !(matches!(
            dtype,
            NumericDType::U8 | NumericDType::U16 | NumericDType::F32 | NumericDType::F64
        ) || (dtype == NumericDType::I16 && channels == 1))
        {
            return Err(input_error());
        }
        Ok(Self {
            samples,
            rows,
            cols,
            channels,
        })
    }

    /// Validate the authored value before publishing the Style object, without
    /// allocating a second representation. Integer classes are always in range.
    pub(super) fn validate(&self, work: &CoordinateWork<'_>) -> BuiltinResult<()> {
        if let Samples::Dense(tensor) = &self.samples {
            if !matches!(
                tensor.numeric_dtype(),
                NumericDType::F32 | NumericDType::F64
            ) {
                return work.check();
            }
        }
        let len = self.rows * self.cols * self.channels;
        for start in (0..len).step_by(128) {
            work.check()?;
            for index in start..(start + 128).min(len) {
                self.intensity(index)?;
            }
        }
        work.check()
    }

    /// Convert the image to interleaved, row-major RGBA, scaled down to the
    /// renderer bound when it is larger (the same rule as Icon files). The
    /// caller passes the original transaction's allocation authority.
    pub(super) fn prepare(&self, work: &CoordinateWork<'_>) -> BuiltinResult<UiTableIcon> {
        work.check()?;
        let plane = self.rows * self.cols;
        let mut rgba = Vec::with_capacity(plane * 4);
        for row in 0..self.rows {
            work.check()?;
            for col in 0..self.cols {
                let pixel = row + col * self.rows;
                let red = self.intensity(pixel)?;
                let [green, blue] = if self.channels == 3 {
                    [
                        self.intensity(pixel + plane)?,
                        self.intensity(pixel + 2 * plane)?,
                    ]
                } else {
                    [red, red]
                };
                rgba.extend_from_slice(&[red, green, blue, 255]);
            }
        }
        work.check()?;
        let image = image::RgbaImage::from_raw(self.cols as u32, self.rows as u32, rgba)
            .ok_or_else(input_error)?;
        let pixels = fit_to_renderer_bound(image)?;
        work.finish(Ok(UiTableIcon::Raster(Arc::new(pixels))))
    }

    fn intensity(&self, index: usize) -> BuiltinResult<u8> {
        let sample = match &self.samples {
            Samples::Scalar(value) => *value,
            Samples::Dense(tensor) => tensor.numeric_value_at(index).ok_or_else(input_error)?,
        };
        let unit = unit_value(sample.materialize_f64(), sample.numeric_dtype());
        if !(0.0..=1.0).contains(&unit) {
            return Err(plotting_error(
                "uistyle",
                "uistyle: floating-point Icon image samples must be finite and within [0, 1]",
            ));
        }
        Ok(unit_to_dtype(unit, NumericDType::U8) as u8)
    }
}

fn input_error() -> RuntimeError {
    terminal(plotting_error(
        "uistyle",
        "uistyle: Icon must be a status name, an image file name, or a nonempty dense grayscale or RGB image of a supported numeric class",
    ))
}
