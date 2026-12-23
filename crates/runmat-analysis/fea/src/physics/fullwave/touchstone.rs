//! Touchstone version 1.1 export and import of S-parameters.
//!
//! Layout follows the IBIS Open Forum *Touchstone File Format Specification*, version 1.1:
//! - `# <unit> S <format> R <ohm>` option line, one real reference impedance for all ports;
//! - one port: one pair per frequency line;
//! - two ports: S11 S21 S12 S22 on the frequency line (column order, unlike every other
//!   port count);
//! - three or more ports: one matrix row at a time, at most four pairs per line, with the
//!   frequency on the first line only.
use super::reference::{port_references, renormalize};
use super::{c64, invalid, FullWaveError, FullWaveProblem, FullWaveSweepPoint};
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TouchstoneFormat {
    /// Real and imaginary parts.
    RealImaginary,
    /// Linear magnitude and angle in degrees.
    MagnitudeAngle,
    /// 20·log10 of the magnitude and angle in degrees.
    DecibelAngle,
}

impl TouchstoneFormat {
    fn keyword(self) -> &'static str {
        match self {
            Self::RealImaginary => "RI",
            Self::MagnitudeAngle => "MA",
            Self::DecibelAngle => "DB",
        }
    }

    fn encode(self, value: c64) -> [f64; 2] {
        let degrees = value.im.atan2(value.re).to_degrees();
        match self {
            Self::RealImaginary => [value.re, value.im],
            Self::MagnitudeAngle => [value.norm(), degrees],
            // A zero has no finite level; the smallest normal number stands in for it.
            Self::DecibelAngle => [20.0 * value.norm().max(f64::MIN_POSITIVE).log10(), degrees],
        }
    }

    fn decode(self, a: f64, b: f64) -> c64 {
        let polar = |magnitude: f64| {
            let (s, c) = b.to_radians().sin_cos();
            c64::new(magnitude * c, magnitude * s)
        };
        match self {
            Self::RealImaginary => c64::new(a, b),
            Self::MagnitudeAngle => polar(a),
            Self::DecibelAngle => polar(10.0_f64.powf(a / 20.0)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrequencyUnit {
    Hz,
    KHz,
    MHz,
    GHz,
}

impl FrequencyUnit {
    fn keyword(self) -> &'static str {
        match self {
            Self::Hz => "HZ",
            Self::KHz => "KHZ",
            Self::MHz => "MHZ",
            Self::GHz => "GHZ",
        }
    }

    fn hertz(self) -> f64 {
        match self {
            Self::Hz => 1.0,
            Self::KHz => 1e3,
            Self::MHz => 1e6,
            Self::GHz => 1e9,
        }
    }
}

/// S-parameters read from, or about to be written to, a Touchstone file.
#[derive(Debug, Clone, PartialEq)]
pub struct TouchstoneNetwork {
    pub frequencies_hz: Vec<f64>,
    /// s[k][i][j]: wave out of port i when port j is driven, at frequency k.
    pub s: Vec<Vec<Vec<c64>>>,
    pub reference_ohm: f64,
}

impl TouchstoneNetwork {
    /// Collect a sweep. A version 1 file holds one real reference impedance, so every port's
    /// S-parameters are converted to `reference_ohm` from the impedance they were solved with.
    /// A wave port needs an impedance definition for that.
    pub fn from_sweep(
        problem: &FullWaveProblem,
        points: &[FullWaveSweepPoint],
        reference_ohm: f64,
    ) -> Result<Self, FullWaveError> {
        let mut s = Vec::with_capacity(points.len());
        for point in points {
            let from = port_references(problem, point)
                .into_iter()
                .zip(&point.port_ids)
                .map(|(z, id)| {
                    z.ok_or_else(|| {
                        invalid(format!(
                            "wave port {id} has no impedance definition, so its S-parameters have no reference in ohms"
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            s.push(renormalize(
                &point.s,
                &from,
                &vec![reference_ohm; from.len()],
            )?);
        }
        let network = Self {
            frequencies_hz: points.iter().map(|p| p.frequency_hz).collect(),
            s,
            reference_ohm,
        };
        network.ports()?;
        Ok(network)
    }

    /// File extension for this port count, for example `s2p`.
    pub fn extension(&self) -> Result<String, FullWaveError> {
        Ok(format!("s{}p", self.ports()?))
    }

    /// Port count, after checking that the network can be written.
    fn ports(&self) -> Result<usize, FullWaveError> {
        let ports = self.s.first().map_or(0, Vec::len);
        let shaped = self.s.len() == self.frequencies_hz.len()
            && self
                .s
                .iter()
                .all(|m| m.len() == ports && m.iter().all(|row| row.len() == ports));
        if ports == 0 || !shaped {
            return Err(invalid(
                "Touchstone data needs one square S matrix per frequency",
            ));
        }
        if !(self.reference_ohm.is_finite() && self.reference_ohm > 0.0) {
            return Err(invalid(
                "the reference impedance must be positive and finite",
            ));
        }
        let finite = self
            .s
            .iter()
            .flatten()
            .flatten()
            .all(|v| v.re.is_finite() && v.im.is_finite());
        if !finite
            || self
                .frequencies_hz
                .iter()
                .any(|f| !f.is_finite() || *f < 0.0)
        {
            return Err(invalid("Touchstone data must be finite"));
        }
        if self.frequencies_hz.windows(2).any(|w| w[1] <= w[0]) {
            return Err(invalid(
                "Touchstone frequencies must be in increasing order without repeats",
            ));
        }
        Ok(ports)
    }
}

/// Write version 1.1 text. `port_ids` names the ports in the header comment, in matrix
/// order.
pub fn write_touchstone(
    network: &TouchstoneNetwork,
    port_ids: &[String],
    format: TouchstoneFormat,
    unit: FrequencyUnit,
) -> Result<String, FullWaveError> {
    let ports = network.ports()?;
    if port_ids.len() != ports {
        return Err(invalid("Touchstone export needs one name per port"));
    }
    let mut out = String::from("! RunMat full-wave S-parameters\n");
    for (k, id) in port_ids.iter().enumerate() {
        // A line break in a name would end the comment.
        let id: String = id
            .chars()
            .map(|c| {
                if c.is_control() || !c.is_ascii() {
                    '_'
                } else {
                    c
                }
            })
            .collect();
        let _ = writeln!(out, "! Port {} = {id}", k + 1);
    }
    let _ = writeln!(
        out,
        "! All ports are normalized to {} ohm",
        network.reference_ohm
    );
    let _ = writeln!(
        out,
        "# {} S {} R {}",
        unit.keyword(),
        format.keyword(),
        network.reference_ohm
    );
    for (frequency, s) in network.frequencies_hz.iter().zip(&network.s) {
        let _ = write!(out, "{}", number(frequency / unit.hertz()));
        for row in 0..ports {
            if ports > 2 && row > 0 {
                out.push('\n');
            }
            for column in 0..ports {
                if ports > 2 && column > 0 && column % 4 == 0 {
                    out.push('\n');
                }
                let value = if ports == 2 {
                    s[column][row]
                } else {
                    s[row][column]
                };
                let [a, b] = format.encode(value);
                let _ = write!(out, " {} {}", number(a), number(b));
            }
        }
        out.push('\n');
    }
    Ok(out)
}

/// Shortest text that reads back to the same value.
fn number(value: f64) -> String {
    let magnitude = value.abs();
    if magnitude != 0.0 && !(1e-4..1e15).contains(&magnitude) {
        format!("{value:e}")
    } else {
        format!("{value}")
    }
}

/// Read a version 1 S-parameter file with `ports` ports (the N of its `.sNp` extension).
/// Noise data after a two-port network is ignored.
pub fn read_touchstone(text: &str, ports: usize) -> Result<TouchstoneNetwork, FullWaveError> {
    if ports == 0 {
        return Err(invalid("a Touchstone file has at least one port"));
    }
    // Defaults of the specification: GHz, S, MA, 50 ohm.
    let mut unit = FrequencyUnit::GHz;
    let mut format = TouchstoneFormat::MagnitudeAngle;
    let mut reference_ohm = 50.0;
    let mut option_seen = false;
    let mut values = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.split('!').next().unwrap_or_default().trim();
        if line.starts_with('[') {
            return Err(FullWaveError::Unsupported(
                "Touchstone version 2 keywords are not supported".into(),
            ));
        }
        if let Some(options) = line.strip_prefix('#') {
            if option_seen {
                continue; // The specification ignores later option lines.
            }
            option_seen = true;
            let mut words = options.split_whitespace();
            while let Some(word) = words.next() {
                match word.to_ascii_uppercase().as_str() {
                    "HZ" => unit = FrequencyUnit::Hz,
                    "KHZ" => unit = FrequencyUnit::KHz,
                    "MHZ" => unit = FrequencyUnit::MHz,
                    "GHZ" => unit = FrequencyUnit::GHz,
                    "S" => {}
                    "RI" => format = TouchstoneFormat::RealImaginary,
                    "MA" => format = TouchstoneFormat::MagnitudeAngle,
                    "DB" => format = TouchstoneFormat::DecibelAngle,
                    "R" => reference_ohm = parse(words.next().unwrap_or_default(), index)?,
                    other => {
                        return Err(FullWaveError::Unsupported(format!(
                            "Touchstone option {other}"
                        )))
                    }
                }
            }
            continue;
        }
        for word in line.split_whitespace() {
            values.push(parse(word, index)?);
        }
    }
    let record = 1 + 2 * ports * ports;
    let mut network = TouchstoneNetwork {
        frequencies_hz: Vec::new(),
        s: Vec::new(),
        reference_ohm,
    };
    let mut rest = values.as_slice();
    while !rest.is_empty() {
        let frequency = rest[0] * unit.hertz();
        if ports == 2
            && network
                .frequencies_hz
                .last()
                .is_some_and(|&f| frequency <= f)
        {
            break; // A falling frequency starts the two-port noise block.
        }
        if rest.len() < record {
            return Err(invalid("the Touchstone file ends inside a data record"));
        }
        let mut s = vec![vec![c64::new(0.0, 0.0); ports]; ports];
        for (k, pair) in rest[1..record].chunks_exact(2).enumerate() {
            let (row, column) = if ports == 2 {
                (k % 2, k / 2)
            } else {
                (k / ports, k % ports)
            };
            s[row][column] = format.decode(pair[0], pair[1]);
        }
        network.frequencies_hz.push(frequency);
        network.s.push(s);
        rest = &rest[record..];
    }
    network.ports()?;
    Ok(network)
}

fn parse(word: &str, line: usize) -> Result<f64, FullWaveError> {
    word.parse().map_err(|_| {
        invalid(format!(
            "Touchstone line {}: `{word}` is not a number",
            line + 1
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;

    const FORMATS: [TouchstoneFormat; 3] = [
        TouchstoneFormat::RealImaginary,
        TouchstoneFormat::MagnitudeAngle,
        TouchstoneFormat::DecibelAngle,
    ];

    fn network(ports: usize) -> TouchstoneNetwork {
        let s = |k: usize| {
            (0..ports)
                .map(|i| {
                    (0..ports)
                        .map(|j| {
                            let x = (1 + k * 50 + 7 * i + j) as f64;
                            c64::new(0.4 * x.sin(), 0.3 * (1.7 * x).cos())
                        })
                        .collect()
                })
                .collect()
        };
        TouchstoneNetwork {
            frequencies_hz: vec![5.15e9, 5.5e9, 5.85e9],
            s: (0..3).map(s).collect(),
            reference_ohm: 50.0,
        }
    }

    fn names(ports: usize) -> Vec<String> {
        (1..=ports).map(|k| format!("P{k}")).collect()
    }

    #[test]
    fn every_format_unit_and_port_count_round_trips() {
        for ports in [1, 2, 3, 5] {
            for format in FORMATS {
                for unit in [
                    FrequencyUnit::Hz,
                    FrequencyUnit::KHz,
                    FrequencyUnit::MHz,
                    FrequencyUnit::GHz,
                ] {
                    let expected = network(ports);
                    let text = write_touchstone(&expected, &names(ports), format, unit).unwrap();
                    let read = read_touchstone(&text, ports).unwrap();
                    for (a, b) in read.frequencies_hz.iter().zip(&expected.frequencies_hz) {
                        assert!((a / b - 1.0).abs() < 1e-12);
                    }
                    for (a, b) in read
                        .s
                        .iter()
                        .flatten()
                        .flatten()
                        .zip(expected.s.iter().flatten().flatten())
                    {
                        assert!((a - b).norm() <= 1e-9 * b.norm(), "{ports} {format:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn two_port_file_matches_the_specified_text() {
        let c = c64::new;
        let network = TouchstoneNetwork {
            frequencies_hz: vec![1e9, 2.5e9],
            s: vec![
                vec![
                    vec![c(0.5, 0.0), c(0.125, 0.0)],
                    vec![c(0.0, 0.75), c(-0.25, 0.0)],
                ],
                vec![
                    vec![c(0.0, -0.5), c(0.0, 0.0)],
                    vec![c(1e-6, 0.0), c(0.0, 0.25)],
                ],
            ],
            reference_ohm: 50.0,
        };
        let text = write_touchstone(
            &network,
            &names(2),
            TouchstoneFormat::RealImaginary,
            FrequencyUnit::GHz,
        )
        .unwrap();
        // Column order on each line: S11 S21 S12 S22.
        assert_eq!(
            text,
            "! RunMat full-wave S-parameters\n\
             ! Port 1 = P1\n\
             ! Port 2 = P2\n\
             ! All ports are normalized to 50 ohm\n\
             # GHZ S RI R 50\n\
             1 0.5 0 0 0.75 0.125 0 -0.25 0\n\
             2.5 0 -0.5 1e-6 0 0 0 0 0.25\n"
        );
    }

    #[test]
    fn five_port_rows_wrap_after_four_pairs() {
        let text = write_touchstone(
            &network(5),
            &names(5),
            TouchstoneFormat::RealImaginary,
            FrequencyUnit::GHz,
        )
        .unwrap();
        let counts: Vec<usize> = text
            .lines()
            .filter(|l| !l.starts_with(['!', '#']))
            .take(10)
            .map(|l| l.split_whitespace().count())
            .collect();
        assert_eq!(counts, [9, 2, 8, 2, 8, 2, 8, 2, 8, 2]);
    }

    #[test]
    fn reader_applies_defaults_and_skips_comments_and_noise() {
        let text = "! two-port with noise data\n#\n1 0.5 90 2 0 0.1 180 0.3 -90 ! inline\n\
                    2 0.5 90 2 0 0.1 180 0.3 -90\n1 1.2 0.4 30 0.2\n";
        let read = read_touchstone(text, 2).unwrap();
        assert_eq!(read.frequencies_hz, [1e9, 2e9]);
        assert_eq!(read.reference_ohm, 50.0);
        assert!((read.s[0][0][0] - c64::new(0.0, 0.5)).norm() < 1e-15);
        assert!((read.s[0][1][0] - c64::new(2.0, 0.0)).norm() < 1e-15);
        assert!((read.s[0][0][1] - c64::new(-0.1, 0.0)).norm() < 1e-15);
    }

    #[test]
    fn a_sweep_is_written_at_one_reference_impedance() {
        let port = |id: &str, ohm: f64| LumpedPort {
            id: id.into(),
            support: PortSupport::Surface(vec![]),
            direction: [0.0, 0.0, 1.0],
            length_m: 1e-3,
            reference_impedance_ohm: ohm,
            symmetry_impedance_factor: 1.0,
        };
        let problem = |second: f64| FullWaveProblem {
            mesh: WaveMesh {
                nodes: vec![],
                tets: vec![],
                tet_material: vec![],
            },
            materials: vec![],
            element_order: 1,
            pml: None,
            surfaces: vec![],
            pec_edges: vec![],
            pec_tets: vec![],
            ports: vec![port("a", 50.0), port("b", second)],
            wave_ports: vec![],
            flux_region: vec![],
        };
        let point = FullWaveSweepPoint {
            frequency_hz: 1e9,
            port_ids: vec!["a".into(), "b".into()],
            s: network(2).s[0].clone(),
            input_impedance_ohm: vec![c64::new(50.0, 0.0); 2],
            power: vec![],
            wave_modes: vec![],
            diagnostics: Default::default(),
        };
        let points = [point];
        let same = TouchstoneNetwork::from_sweep(&problem(50.0), &points, 50.0).unwrap();
        assert_eq!(same.extension().unwrap(), "s2p");
        assert_eq!(same.s[0], points[0].s);
        let mixed = TouchstoneNetwork::from_sweep(&problem(75.0), &points, 50.0).unwrap();
        let fifty = c64::new(50.0, 0.0);
        let back = renormalize(&mixed.s[0], &[fifty; 2], &[50.0, 75.0]).unwrap();
        for (a, b) in back.iter().flatten().zip(points[0].s.iter().flatten()) {
            assert!((a - b).norm() < 1e-14);
        }
    }

    #[test]
    fn malformed_data_is_rejected() {
        assert!(read_touchstone("# GHZ S RI R 50\n1 0 0 0\n", 2).is_err());
        assert!(read_touchstone("# GHZ Z RI R 50\n1 0 0\n", 1).is_err());
        assert!(read_touchstone("# GHZ S RI R 50\n1 0 x\n", 1).is_err());
    }
}
