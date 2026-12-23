//! Project offline geographic line series and retain the degree inputs for readback.
use super::{numeric_plot_data_pair, plotting_error, BuiltinResult, NumericPlotData, Tensor};
use runmat_plot::plots::line::GeographicCoordinates;

#[derive(Default)]
pub(super) struct Extent {
    bounds: Option<[f64; 4]>,
    origin: Option<f64>,
}

type Ticks = (Vec<f64>, Vec<String>);

fn mercator(lat: f64) -> f64 {
    // Clip pole singularities to the square Web Mercator world.
    lat.to_radians()
        .sin()
        .clamp(-std::f64::consts::PI.tanh(), std::f64::consts::PI.tanh())
        .atanh()
        .to_degrees()
}
fn wrap(x: f64) -> f64 {
    (x + 180.).rem_euclid(360.) - 180.
}

impl Extent {
    pub(super) fn project(
        &mut self,
        lat: Tensor,
        lon: Tensor,
        check: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<(NumericPlotData, NumericPlotData, GeographicCoordinates)> {
        let mut x = lon.materialize_f64();
        let mut y = lat.materialize_f64();
        let shape = lat.shape().to_vec();
        let (latitude, longitude) = numeric_plot_data_pair(lat, lon, "geoplot")?;
        let mut previous = self.origin;
        for (i, (lon, lat)) in x.iter_mut().zip(y.iter_mut()).enumerate() {
            if i % 4096 == 0 {
                check()?;
            }
            if lat.is_infinite() || lon.is_infinite() || lat.abs() > 90. {
                return Err(plotting_error("geoplot","latitude must be within 90 degrees of the equator and longitude must be finite. Use NaN for a gap."));
            }
            if lon.is_nan() || lat.is_nan() {
                *lat = f64::NAN;
                *lon = f64::NAN;
                previous = self.origin;
                continue;
            }
            let canonical = wrap(*lon);
            *lon = previous.map_or(canonical, |last| last + wrap(canonical - last));
            self.origin.get_or_insert(*lon);
            previous = Some(*lon);
            *lat = mercator(*lat);
            let b = self.bounds.get_or_insert([*lon, *lon, *lat, *lat]);
            b[0] = b[0].min(*lon);
            b[1] = b[1].max(*lon);
            b[2] = b[2].min(*lat);
            b[3] = b[3].max(*lat);
        }
        let (x, y) = numeric_plot_data_pair(
            Tensor::new(x, shape.clone()).map_err(|e| plotting_error("geoplot", e))?,
            Tensor::new(y, shape).map_err(|e| plotting_error("geoplot", e))?,
            "geoplot",
        )?;
        Ok((
            x,
            y,
            GeographicCoordinates {
                latitude,
                longitude,
            },
        ))
    }

    pub(super) fn ticks(&self) -> (Ticks, Ticks) {
        let Some([west, east, south, north]) = self.bounds else {
            return Default::default();
        };
        let axis = |lo: f64, hi: f64, latitude: bool| {
            let n = if lo == hi { 1 } else { 5 };
            (0..n)
                .map(|i| {
                    let pos = lo + (hi - lo) * i as f64 / 4.;
                    let angle = if latitude {
                        pos.to_radians().sinh().atan().to_degrees()
                    } else {
                        wrap(pos)
                    };
                    let precision = if hi - lo < 0.1 { 6 } else { 2 };
                    (pos, format!("{angle:.precision$}°"))
                })
                .unzip()
        };
        (axis(west, east, false), axis(south, north, true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geographic_projection_keeps_the_short_crossing_and_breaks_at_missing_points() {
        let mut extent = Extent::default();
        extent
            .project(
                Tensor::new(vec![0., 45., f64::NAN, 0.], vec![1, 4]).unwrap(),
                Tensor::new(vec![179., -179., f64::NAN, 178.], vec![1, 4]).unwrap(),
                &|| Ok(()),
            )
            .unwrap();
        let [west, east, south, north] = extent.bounds.unwrap();
        assert_eq!((west, east, south), (178., 181., 0.));
        assert!((north - 50.49898671052621).abs() < 1e-10);
        let ((_, labels), (_, latitudes)) = extent.ticks();
        assert_eq!(labels[4], "-179.00°");
        assert_eq!(latitudes[4], "45.00°");
    }
}
