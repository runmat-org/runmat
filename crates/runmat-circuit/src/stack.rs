//! Materials and the layer stack.
//!
//! A [`Stackup`] is an ordered list of physical layers, outer face to outer face. Copper is a
//! [`Foil`]: rolled or electrodeposited, with the part of its finished thickness that is
//! plating. A dielectric has a [`DielectricRole`]: a core, a bonding layer (prepreg, low-flow
//! prepreg, bondply, film adhesive) or an air gap between leaves that are not bonded. A
//! coverlay is a film; the adhesive under it is its own layer. Every bonding layer carries its
//! cured thickness, so a stack's thickness is the finished one.
//!
//! [`Material`] numbers are nominal. [`Material::source`] and [`Material::temperature`] say
//! where they come from and the range they hold over.

use crate::geom::{mm, Coord};
use crate::layer_set::CopperIndex;
use crate::layout::Side;

/// Dielectric properties at one frequency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LossPoint {
    pub hz: f64,
    pub dk: f64,
    pub df: f64,
}

/// Material properties, SI units.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    /// Relative permittivity (Dk).
    pub dk: f64,
    /// Loss tangent (Df).
    pub df: f64,
    /// Electrical conductivity, S/m (copper ≈ 5.8e7).
    pub conductivity: f64,
    /// In-plane thermal conductivity, W/(m·K).
    pub k_inplane: f64,
    /// Through-plane thermal conductivity, W/(m·K).
    pub k_through: f64,
    /// Density, kg/m³.
    pub density: f64,
    /// Specific heat capacity, J/(kg·K).
    pub cp: f64,
    /// Coefficient of thermal expansion, ppm/K (in-plane).
    pub cte_ppm: f64,
    /// Young's modulus, Pa.
    pub youngs_modulus: Option<f64>,
    pub poisson_ratio: Option<f64>,
    /// Elongation at break, as a fraction (0.1 is 10 %).
    pub elongation: Option<f64>,
    /// Dk and Df against frequency, lowest first. Empty when only the single values are known.
    pub loss: Vec<LossPoint>,
    /// Where the numbers come from.
    pub source: Option<String>,
    /// The temperatures the numbers hold between, °C.
    pub temperature: Option<(f64, f64)>,
}

/// The source of every built-in flex material: nominal values, for design before a supplier is
/// chosen.
const NOMINAL: &str = "Nominal published values; replace with the supplier's data sheet";

impl Material {
    /// A material with only the eight electrical and thermal numbers, in field order.
    fn basic(name: &str, v: [f64; 8]) -> Self {
        let [dk, df, conductivity, k_inplane, k_through, density, cp, cte_ppm] = v;
        Material {
            name: name.into(),
            dk,
            df,
            conductivity,
            k_inplane,
            k_through,
            density,
            cp,
            cte_ppm,
            youngs_modulus: None,
            poisson_ratio: None,
            elongation: None,
            loss: Vec::new(),
            source: None,
            temperature: None,
        }
    }
    /// [`Material::basic`] with mechanical data and its source.
    fn nominal(name: &str, v: [f64; 8], e: f64, nu: f64, elongation: Option<f64>) -> Self {
        Material {
            youngs_modulus: Some(e),
            poisson_ratio: Some(nu),
            elongation,
            source: Some(NOMINAL.into()),
            temperature: Some((20.0, 25.0)),
            ..Material::basic(name, v)
        }
    }
    pub fn copper() -> Self {
        let v = [1.0, 0.0, 5.8e7, 385.0, 385.0, 8960.0, 385.0, 17.0];
        Material::nominal("Copper", v, 117e9, 0.34, None)
    }
    pub fn fr4() -> Self {
        let v = [4.3, 0.02, 0.0, 0.8, 0.3, 1850.0, 1100.0, 14.0];
        Material::basic("FR-4", v)
    }
    pub fn polyimide() -> Self {
        let v = [3.4, 0.004, 0.0, 0.2, 0.12, 1420.0, 1090.0, 20.0];
        Material::nominal("Polyimide", v, 2.5e9, 0.34, Some(0.7))
    }
    pub fn solder_mask() -> Self {
        let v = [3.8, 0.025, 0.0, 0.25, 0.25, 1500.0, 1000.0, 60.0];
        Material::basic("LPI solder mask", v)
    }
    /// Acrylic film adhesive, cured: coverlay adhesive and bondply.
    pub fn acrylic_adhesive() -> Self {
        let v = [3.5, 0.025, 0.0, 0.2, 0.2, 1200.0, 1400.0, 300.0];
        Material::nominal("Acrylic adhesive", v, 0.3e9, 0.45, None)
    }
    /// Epoxy film adhesive, cured.
    pub fn epoxy_adhesive() -> Self {
        let v = [3.6, 0.02, 0.0, 0.2, 0.2, 1250.0, 1200.0, 70.0];
        Material::nominal("Epoxy adhesive", v, 2.0e9, 0.38, None)
    }
    /// Pressure-sensitive acrylic adhesive, as tape.
    pub fn psa() -> Self {
        let v = [3.2, 0.03, 0.0, 0.18, 0.18, 1000.0, 1900.0, 300.0];
        Material::basic("Pressure-sensitive adhesive", v)
    }
    pub fn stainless_steel() -> Self {
        let v = [1.0, 0.0, 1.4e6, 16.2, 16.2, 8000.0, 500.0, 17.2];
        Material::nominal("Stainless steel 304", v, 193e9, 0.29, None)
    }
    pub fn air() -> Self {
        let v = [1.0006, 0.0, 0.0, 0.026, 0.026, 1.2, 1006.0, 0.0];
        Material::basic("Air", v)
    }

    /// Dk and Df at `hz`: interpolated in log frequency between the [`Material::loss`] points.
    /// `None` outside the points' range. With no points, the single values, which hold at any
    /// frequency the design doesn't say otherwise for.
    pub fn dielectric_at(&self, hz: f64) -> Option<(f64, f64)> {
        let (Some(first), Some(last)) = (self.loss.first(), self.loss.last()) else {
            return Some((self.dk, self.df));
        };
        if !(first.hz..=last.hz).contains(&hz) {
            return None;
        }
        let k = self.loss.partition_point(|p| p.hz < hz);
        let b = self.loss[k];
        if b.hz == hz || k == 0 {
            return Some((b.dk, b.df));
        }
        let a = self.loss[k - 1];
        let t = (hz / a.hz).ln() / (b.hz / a.hz).ln();
        Some((a.dk + t * (b.dk - a.dk), a.df + t * (b.df - a.df)))
    }
}

/// What a dielectric layer does in the stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DielectricRole {
    /// Cured laminate; with foil on it directly, an adhesiveless base.
    Core,
    Prepreg,
    /// Prepreg that barely flows, for bonding rigid layers up to a flex window.
    LowFlow,
    /// Film coated with adhesive on both faces.
    Bondply,
    /// Cured film adhesive.
    Adhesive,
    /// An air gap: the layers above and below are separate leaves.
    Air,
}

impl DielectricRole {
    /// Every role with its word in a layout.
    pub const WORDS: [(DielectricRole, &'static str); 6] = [
        (DielectricRole::Core, "core"),
        (DielectricRole::Prepreg, "prepreg"),
        (DielectricRole::LowFlow, "low_flow"),
        (DielectricRole::Bondply, "bondply"),
        (DielectricRole::Adhesive, "adhesive"),
        (DielectricRole::Air, "air"),
    ];
    pub fn word(self) -> &'static str {
        Self::WORDS.iter().find(|(r, _)| *r == self).unwrap().1
    }
    /// Whether the layer bonds its neighbours when the stack is pressed.
    pub fn bonds(self) -> bool {
        !matches!(self, DielectricRole::Core | DielectricRole::Air)
    }
    /// What a fabrication drawing calls it.
    pub fn label(self) -> &'static str {
        match self {
            DielectricRole::Core => "core",
            DielectricRole::Prepreg => "prepreg",
            DielectricRole::LowFlow => "low-flow prepreg",
            DielectricRole::Bondply => "bondply",
            DielectricRole::Adhesive => "adhesive",
            DielectricRole::Air => "air gap (unbonded)",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum StackKind {
    /// Copper with its weight in oz/ft² (thickness is authoritative; weight is informative).
    Copper {
        weight_oz: f64,
    },
    Dielectric {
        role: DielectricRole,
    },
    /// The film of a coverlay. Its adhesive is the [`DielectricRole::Adhesive`] layer inside it.
    Coverlay,
    SolderMask,
    Silkscreen,
    Paste,
}

/// How a foil was made, which sets how far it can bend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoilProcess {
    /// Rolled annealed.
    Rolled,
    /// Electrodeposited.
    Electrodeposited,
}

impl FoilProcess {
    pub const WORDS: [(FoilProcess, &'static str); 2] = [
        (FoilProcess::Rolled, "rolled_annealed"),
        (FoilProcess::Electrodeposited, "electrodeposited"),
    ];
    pub fn word(self) -> &'static str {
        Self::WORDS.iter().find(|(r, _)| *r == self).unwrap().1
    }
}

/// A copper layer's foil. Empty on a layer that isn't copper.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Foil {
    pub process: Option<FoilProcess>,
    /// The part of the layer's finished thickness that is plated on.
    pub plating: Coord,
    /// Rolling direction in the board's plane, degrees counter-clockwise from x.
    pub grain: Option<f64>,
    /// Temper or foil grade, as the supplier writes it.
    pub temper: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StackLayer {
    pub name: String,
    pub kind: StackKind,
    /// Finished thickness: plating included for copper, cured for a bonding layer.
    pub thickness: Coord,
    /// How far the finished thickness may be from nominal, either way.
    pub tolerance: Coord,
    pub material: Material,
    pub foil: Foil,
}

impl StackLayer {
    pub fn new(name: &str, kind: StackKind, thickness: Coord, material: Material) -> StackLayer {
        StackLayer {
            name: name.into(),
            kind,
            thickness,
            tolerance: 0,
            material,
            foil: Foil::default(),
        }
    }
    pub fn is_copper(&self) -> bool {
        matches!(self.kind, StackKind::Copper { .. })
    }
    pub fn role(&self) -> Option<DielectricRole> {
        match self.kind {
            StackKind::Dielectric { role } => Some(role),
            _ => None,
        }
    }
    /// The foil's own thickness, without plating.
    pub fn base_thickness(&self) -> Coord {
        self.thickness - self.foil.plating
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stackup {
    pub name: String,
    /// Top to bottom.
    pub layers: Vec<StackLayer>,
    pub finish: String,
    /// The construction can bend: every layer in it is a flex material.
    pub flexible: bool,
    /// The pressing order: each press names the bonding layers it cures.
    pub lamination: Vec<Vec<String>>,
}

/// Copper thickness in nm of `oz` ounces per square foot.
fn oz(w: f64) -> Coord {
    (w * 34.79e3) as Coord
}

/// Copper layer names in KiCad convention: `F.Cu`, `In1.Cu` … `B.Cu`.
pub fn copper_name(i: CopperIndex, count: CopperIndex) -> String {
    if i == 0 {
        "F.Cu".into()
    } else if i + 1 == count {
        "B.Cu".into()
    } else {
        format!("In{i}.Cu")
    }
}

impl Stackup {
    /// A symmetric FR-4 stack of `n` copper layers (n even, ≥ 2) of `total` thickness, with
    /// `outer_oz` / `inner_oz` copper, alternating core and prepreg, 20 µm mask.
    pub fn standard(n: CopperIndex, total: Coord, outer_oz: f64, inner_oz: f64) -> Stackup {
        let mask = mm(0.02);
        let mut copper_total = 0;
        for i in 0..n {
            copper_total += oz(if i == 0 || i + 1 == n {
                outer_oz
            } else {
                inner_oz
            });
        }
        let gaps = n.saturating_sub(1).max(1) as Coord;
        // The dielectrics share what the copper and mask leave, whole nanometres each; the
        // leftover nanometres go one each to the first gaps, so the stack is exactly `total`.
        let room = total - copper_total - 2 * mask;
        let diel = (room / gaps).max(mm(0.05));
        let extra = if room / gaps >= mm(0.05) {
            room - diel * gaps
        } else {
            0
        };
        let mut layers = vec![StackLayer::new(
            "F.Mask",
            StackKind::SolderMask,
            mask,
            Material::solder_mask(),
        )];
        for i in 0..n {
            let w = if i == 0 || i + 1 == n {
                outer_oz
            } else {
                inner_oz
            };
            layers.push(StackLayer::new(
                &copper_name(i, n),
                StackKind::Copper { weight_oz: w },
                oz(w),
                Material::copper(),
            ));
            if i + 1 < n {
                let core = i % 2 == 1 || n == 2;
                let mut m = Material::fr4();
                if !core {
                    m.name = "FR-4 prepreg".into();
                    m.dk = 4.1;
                }
                layers.push(StackLayer::new(
                    &format!("dielectric {}", i + 1),
                    StackKind::Dielectric {
                        role: if core {
                            DielectricRole::Core
                        } else {
                            DielectricRole::Prepreg
                        },
                    },
                    diel + Coord::from((i as Coord) < extra),
                    m,
                ));
            }
        }
        layers.push(StackLayer::new(
            "B.Mask",
            StackKind::SolderMask,
            mask,
            Material::solder_mask(),
        ));
        Stackup {
            name: "rigid".into(),
            layers,
            finish: "ENIG".into(),
            flexible: false,
            lamination: Vec::new(),
        }
    }

    /// A flex stack of `n` rolled-copper layers, each `copper_oz`, on polyimide `core` thick:
    /// adhesiveless laminates bonded with acrylic adhesive, coverlay on both faces. With one
    /// copper layer the core is the base film under it and the only coverlay is on top.
    pub fn flex(n: CopperIndex, copper_oz: f64, core: Coord) -> Stackup {
        let n = n.max(1);
        let adhesive = |name: &str| {
            StackLayer::new(
                name,
                StackKind::Dielectric {
                    role: DielectricRole::Adhesive,
                },
                mm(0.025),
                Material::acrylic_adhesive(),
            )
        };
        let film = |name: &str| {
            StackLayer::new(name, StackKind::Coverlay, mm(0.025), Material::polyimide())
        };
        let mut layers = vec![film("F.Coverlay"), adhesive("F.Coverlay adhesive")];
        for i in 0..n {
            let mut foil = StackLayer::new(
                &copper_name(i, n),
                StackKind::Copper {
                    weight_oz: copper_oz,
                },
                oz(copper_oz),
                Material::copper(),
            );
            foil.foil.process = Some(FoilProcess::Rolled);
            layers.push(foil);
            if i + 1 < n || n == 1 {
                // Foil pairs share a core; adhesive bonds one pair to the next.
                layers.push(if i % 2 == 0 {
                    StackLayer::new(
                        &format!("flex core {}", i / 2 + 1),
                        StackKind::Dielectric {
                            role: DielectricRole::Core,
                        },
                        core,
                        Material::polyimide(),
                    )
                } else {
                    adhesive(&format!("bond {}", i / 2 + 1))
                });
            }
        }
        if n > 1 {
            layers.push(adhesive("B.Coverlay adhesive"));
            layers.push(film("B.Coverlay"));
        }
        Stackup {
            name: "flex".into(),
            layers,
            finish: "ENIG".into(),
            flexible: true,
            lamination: Vec::new(),
        }
    }

    /// The stack with its copper layers renamed, top to bottom: a flex construction that
    /// carries the board's inner foils.
    pub fn with_foils(mut self, names: &[&str]) -> Stackup {
        let copper = self.layers.iter_mut().filter(|l| l.is_copper());
        for (l, name) in copper.zip(names) {
            l.name = (*name).into();
        }
        self
    }

    pub fn copper_count(&self) -> CopperIndex {
        self.layers
            .iter()
            .filter(|l| matches!(l.kind, StackKind::Copper { .. }))
            .count() as CopperIndex
    }
    pub fn copper_names(&self) -> Vec<String> {
        self.layers
            .iter()
            .filter(|l| matches!(l.kind, StackKind::Copper { .. }))
            .map(|l| l.name.clone())
            .collect()
    }
    pub fn thickness(&self) -> Coord {
        self.layers.iter().map(|l| l.thickness).sum()
    }
    /// Index into `layers` of copper layer `i`.
    pub fn copper_index(&self, i: CopperIndex) -> Option<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter(|(_, l)| matches!(l.kind, StackKind::Copper { .. }))
            .nth(i as usize)
            .map(|(k, _)| k)
    }
    /// Depth from the top surface to the middle of copper layer `i`.
    pub fn copper_z(&self, i: CopperIndex) -> Option<Coord> {
        let k = self.copper_index(i)?;
        let above: Coord = self.layers[..k].iter().map(|l| l.thickness).sum();
        Some(above + self.layers[k].thickness / 2)
    }
    /// Vertical distance a via travels between copper layers `a` and `b` (centre to centre).
    pub fn span_length(&self, a: CopperIndex, b: CopperIndex) -> Coord {
        match (self.copper_z(a), self.copper_z(b)) {
            (Some(x), Some(y)) => (x - y).abs(),
            _ => 0,
        }
    }
    /// Dielectric directly between adjacent copper layers `i` and `i + 1`.
    pub fn dielectric_below(&self, i: CopperIndex) -> Option<&StackLayer> {
        let k = self.copper_index(i)?;
        self.layers[k + 1..]
            .iter()
            .take_while(|l| !matches!(l.kind, StackKind::Copper { .. }))
            .find(|l| matches!(l.kind, StackKind::Dielectric { .. }))
    }
    /// Finished thickness with every layer at the thick end of its tolerance.
    pub fn max_thickness(&self) -> Coord {
        self.layers.iter().map(|l| l.thickness + l.tolerance).sum()
    }
    /// The layers a coverlay puts on `side`: its film and the adhesive under it. Empty without
    /// a coverlay there.
    pub fn cover(&self, side: Side) -> std::ops::Range<usize> {
        let n = self.layers.len();
        let is =
            |k: usize, want: &dyn Fn(&StackLayer) -> bool| self.layers.get(k).is_some_and(want);
        let film = |l: &StackLayer| l.kind == StackKind::Coverlay;
        let glue = |l: &StackLayer| l.role() == Some(DielectricRole::Adhesive);
        match side {
            Side::Top => {
                let Some(k) = self.layers.iter().position(film) else {
                    return 0..0;
                };
                if self.layers[..k].iter().any(StackLayer::is_copper) {
                    return 0..0;
                }
                k..k + 1 + usize::from(is(k + 1, &glue))
            }
            Side::Bottom => {
                let Some(k) = self.layers.iter().rposition(film) else {
                    return n..n;
                };
                if self.layers[k..].iter().any(StackLayer::is_copper) {
                    return n..n;
                }
                k - usize::from(k > 0 && is(k - 1, &glue))..k + 1
            }
        }
    }
    /// The separate leaves of the stack: its layers split at each air gap.
    pub fn leaves(&self) -> Vec<std::ops::Range<usize>> {
        let mut out = Vec::new();
        let mut from = 0;
        for (k, l) in self.layers.iter().enumerate() {
            if l.role() == Some(DielectricRole::Air) {
                if k > from {
                    out.push(from..k);
                }
                from = k + 1;
            }
        }
        if self.layers.len() > from {
            out.push(from..self.layers.len());
        }
        out
    }
    /// Depth from the top face to the top and bottom of layer `k`'s base foil. Plating grows
    /// away from the core the foil is laminated to, or on both faces when neither or both
    /// neighbours are cores.
    pub fn base_span(&self, k: usize) -> (Coord, Coord) {
        let l = &self.layers[k];
        let top: Coord = self.layers[..k].iter().map(|l| l.thickness).sum();
        let core =
            |l: Option<&StackLayer>| l.is_some_and(|l| l.role() == Some(DielectricRole::Core));
        let above = core(k.checked_sub(1).and_then(|k| self.layers.get(k)));
        let below = core(self.layers.get(k + 1));
        let over = match (above, below) {
            (false, true) => l.foil.plating,
            (true, false) => 0,
            _ => l.foil.plating / 2,
        };
        (top + over, top + over + l.base_thickness())
    }
}
