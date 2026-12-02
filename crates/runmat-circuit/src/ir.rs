//! The authored circuit model: what a `.circuit` source (or a KiCad import, or a runtime
//! script) says, before hierarchy is flattened.
//!
//! # Front-end seam
//!
//! The `.circuit` text dialect is parsed later on the shared lossless syntax tree (M1). It
//! feeds this module through [`DesignBuilder`] and plain struct construction, carrying a
//! [`SourceKey`] on every declaration so diagnostics and explain point back at text. Nothing
//! here knows about syntax.
//!
//! # Shape
//!
//! A [`Design`] holds sheet definitions ([`SheetDef`], the reusable modules), the root sheet,
//! design-wide net classes, interface (harness) types and variants. A sheet declares ports,
//! components, nets, buses, harnesses, sub-sheet instances (optionally repeated as channels),
//! connections, differential pairs, blankets, no-ERC markers and parameters. [`crate::elab`] flattens it.

use crate::ids::NamePath;
use runmat_rules::{Quantity, SourceKey};
use std::collections::BTreeMap;

/// A parameter value: a quantity with a tolerance, text, or a flag.
#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    Quantity { nominal: Quantity, tol: Tolerance },
    Text(String),
    Bool(bool),
}

/// Tolerance band. `Relative(0.01)` is ±1 %; `Absolute` bounds are in SI units around the
/// nominal; `Range` is an explicit `[min, max]`.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Tolerance {
    #[default]
    Exact,
    Relative {
        minus: f64,
        plus: f64,
    },
    Absolute {
        minus: f64,
        plus: f64,
    },
    Range {
        min: f64,
        max: f64,
    },
}

impl Tolerance {
    pub fn pm_percent(p: f64) -> Self {
        Tolerance::Relative {
            minus: p / 100.0,
            plus: p / 100.0,
        }
    }
    /// `[min, max]` around `nominal`.
    pub fn bounds(&self, nominal: f64) -> (f64, f64) {
        match *self {
            Tolerance::Exact => (nominal, nominal),
            Tolerance::Relative { minus, plus } => {
                let a = nominal * (1.0 - minus);
                let b = nominal * (1.0 + plus);
                (a.min(b), a.max(b))
            }
            Tolerance::Absolute { minus, plus } => (nominal - minus, nominal + plus),
            Tolerance::Range { min, max } => (min, max),
        }
    }
    /// Whether this band lies within `other` around the same nominal.
    pub fn within(&self, nominal: f64, other: &Tolerance) -> bool {
        let (a, b) = self.bounds(nominal);
        let (c, d) = other.bounds(nominal);
        a >= c - 1e-15 * c.abs() && b <= d + 1e-15 * d.abs()
    }
}

#[derive(Clone, Debug)]
pub struct Param {
    pub value: ParamValue,
    pub source: SourceKey,
    /// Set when the value is computed by a `.m` function
    /// (`value = feedbackResistor(vout = 3.3 V, r1 = 10 kohm) as ohm`). `value` holds the result
    /// once the runtime has evaluated it, and the printer writes the call back.
    pub call: Option<ValueCall>,
    /// A quantity as the file writes it (`50 mm`, `4.7 kohm ± 1 %`), which the printer writes
    /// back, so a statement rewritten by a tool keeps the engineer's units. `None` for a value
    /// built by code, printed in SI. Code that changes `value` sets this to `None`.
    pub written: Option<String>,
}

/// Two params are equal when their values, sources and calls are: how a value is written
/// (`50 mm` or `0.05 m`) doesn't make it another value.
impl PartialEq for Param {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value && self.source == other.source && self.call == other.call
    }
}

/// A param value computed by a `.m` function (report 12 §2.3–2.6).
#[derive(Clone, Debug, PartialEq)]
pub struct ValueCall {
    /// The call as written, which the printer writes back.
    pub text: String,
    /// `feedbackResistor`, or `pkg.fn` for a `+pkg` function.
    pub function: String,
    /// Named arguments (`""` for a positional one), as SI quantities.
    pub arguments: Vec<(String, Quantity)>,
    /// The unit after `as` (`ohm`); the result is a number in it. `None` for a plain number.
    pub unit: Option<String>,
}

impl Param {
    pub fn quantity(q: Quantity, tol: Tolerance) -> Self {
        Param {
            value: ParamValue::Quantity { nominal: q, tol },
            source: SourceKey::default(),
            call: None,
            written: None,
        }
    }
    pub fn text(s: impl Into<String>) -> Self {
        Param {
            value: ParamValue::Text(s.into()),
            source: SourceKey::default(),
            call: None,
            written: None,
        }
    }
    pub fn as_quantity(&self) -> Option<Quantity> {
        match &self.value {
            ParamValue::Quantity { nominal, .. } => Some(*nominal),
            _ => None,
        }
    }
    pub fn as_text(&self) -> Option<&str> {
        match &self.value {
            ParamValue::Text(s) => Some(s),
            _ => None,
        }
    }
}

/// Which library item a component instantiates.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PartRef {
    /// An orderable part from the pool, by name (MPN) or UUID text.
    Part(String),
    /// A logical entity with a package chosen (or not yet chosen); the part is selected later
    /// from parameters.
    Entity {
        entity: String,
        package: Option<String>,
    },
}

/// Fitting of a component in a variant.
#[derive(Clone, Debug, PartialEq)]
pub enum Fitting {
    Fitted,
    NotFitted,
    /// Fitted with a different part and/or parameter overrides.
    Alternate {
        part: Option<PartRef>,
        params: BTreeMap<String, Param>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ComponentDecl {
    /// Local name. A designator (`U1`) or a prefix with `?` (`R?`) for auto-annotation.
    pub name: String,
    pub part: PartRef,
    pub params: BTreeMap<String, Param>,
    /// Free-form typed properties (`[properties]` schema fields).
    pub properties: BTreeMap<String, String>,
    pub classes: Vec<String>,
    /// Fitting overrides by variant name.
    pub variants: BTreeMap<String, Fitting>,
    /// Authored dissipation for the thermal power map (W), when known.
    pub power: Option<Quantity>,
    pub renamed_from: Option<String>,
    pub source: SourceKey,
}

impl ComponentDecl {
    pub fn new(name: &str, part: PartRef) -> Self {
        ComponentDecl {
            name: name.to_string(),
            part,
            params: BTreeMap::new(),
            properties: BTreeMap::new(),
            classes: Vec::new(),
            variants: BTreeMap::new(),
            power: None,
            renamed_from: None,
            source: SourceKey::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PortDir {
    In,
    Out,
    InOut,
    Passive,
    Power,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PortKind {
    Signal,
    /// A bus port carrying these member names (`D0`…`D7`).
    Bus(Vec<String>),
    /// A harness port of this interface type.
    Interface(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortDecl {
    pub name: String,
    pub dir: PortDir,
    pub kind: PortKind,
    pub source: SourceKey,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NetDecl {
    pub name: String,
    pub class: Option<String>,
    /// Global nets (power rails, `GND`) join by name across the whole design.
    pub global: bool,
    pub params: BTreeMap<String, Param>,
    pub renamed_from: Option<String>,
    pub source: SourceKey,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BusDecl {
    pub name: String,
    pub members: Vec<String>,
    pub source: SourceKey,
}

/// An interface (harness) type: named members, each a signal or a nested interface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterfaceDef {
    pub name: String,
    pub members: Vec<String>,
    /// Members that must be a differential pair: `(p, n)`.
    pub diff_pairs: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HarnessDecl {
    pub name: String,
    pub interface: String,
    pub source: SourceKey,
}

/// One end of a connection.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Endpoint {
    /// Component pin by pin name, gate-qualified name (`A.IN+`) or pad number.
    Pin {
        component: String,
        pin: String,
    },
    Net(String),
    /// A port of the sheet being defined.
    Port(String),
    /// A port of a sub-sheet instance (all channels unless `channel` is given).
    InstancePort {
        instance: String,
        port: String,
        channel: Option<u32>,
    },
    BusMember {
        bus: String,
        member: String,
    },
    HarnessMember {
        harness: String,
        member: String,
    },
}

impl Endpoint {
    pub fn pin(c: &str, p: &str) -> Self {
        Endpoint::Pin {
            component: c.into(),
            pin: p.into(),
        }
    }
    pub fn net(n: &str) -> Self {
        Endpoint::Net(n.into())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Connection {
    pub ends: Vec<Endpoint>,
    pub source: SourceKey,
}

/// How a port of a repeated instance binds in the parent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Binding {
    /// Every channel binds to the same endpoint (shared rails, shared buses).
    Shared(Endpoint),
    /// Channel `i` binds to member `offset + i` of a bus.
    BusIndexed { bus: String, offset: u32 },
    /// Channel `i` binds to net `prefix{i + offset}`.
    NetIndexed { prefix: String, offset: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SheetInstance {
    pub name: String,
    pub sheet: String,
    /// `Some(n)` repeats the sheet as `n` channels named `name[0]`…`name[n-1]`.
    pub repeat: Option<u32>,
    pub bindings: Vec<(String, Binding)>,
    pub renamed_from: Option<String>,
    /// How a repeated sheet's parts are named per channel (`{prefix}{n}0{i}`: R1 in channel 2
    /// is R102); `None` numbers them on in sequence. See [`crate::elab::channel_designator`].
    pub designators: Option<String>,
    pub source: SourceKey,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffPairDecl {
    pub name: String,
    pub p: String,
    pub n: String,
    pub class: Option<String>,
    pub source: SourceKey,
}

/// A blanket: one directive over several nets of a sheet (`blanket power_rails = { nets = [VIN,
/// GND], class = power, max_length = 50 mm }`). Each listed net takes the class and parameters;
/// what a net's own statement says wins.
#[derive(Clone, Debug, PartialEq)]
pub struct BlanketDecl {
    pub name: String,
    pub nets: Vec<String>,
    pub class: Option<String>,
    pub params: BTreeMap<String, Param>,
    pub source: SourceKey,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SheetDef {
    pub name: String,
    pub ports: Vec<PortDecl>,
    pub components: Vec<ComponentDecl>,
    pub nets: Vec<NetDecl>,
    pub buses: Vec<BusDecl>,
    pub harnesses: Vec<HarnessDecl>,
    pub instances: Vec<SheetInstance>,
    pub connections: Vec<Connection>,
    pub diff_pairs: Vec<DiffPairDecl>,
    pub blankets: Vec<BlanketDecl>,
    /// Pins marked "no connect" / no-ERC.
    pub no_erc: Vec<Endpoint>,
    /// Notes drawn on the sheet (`text note1 = "…"`).
    pub texts: Vec<TextDecl>,
    pub params: BTreeMap<String, Param>,
}

/// A note on a sheet: words drawn on the schematic, with no electrical meaning. Its place is
/// recorded in the lock (`place <sheet>/text:<name> …`), as a symbol's is.
#[derive(Clone, Debug, PartialEq)]
pub struct TextDecl {
    pub name: String,
    pub text: String,
    pub source: SourceKey,
}

/// Net class: electrical and board-rule defaults for a group of nets.
#[derive(Clone, Debug, PartialEq)]
pub struct NetClass {
    pub name: String,
    pub params: BTreeMap<String, Param>,
    pub source: SourceKey,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct VariantDef {
    pub name: String,
    /// Variant this one inherits from.
    pub base: Option<String>,
    /// Fitting overrides by component path (`/power/U3`) or designator.
    pub overrides: BTreeMap<String, Fitting>,
}

/// One name an `import` line of a `.circuit` file gives: what the file takes from another
/// circuit or a library.
///
/// - `import { power } from "./power/power.circuit"`: every sheet, interface and net class of
///   the circuit `power`;
/// - `import { buck as reg } from "./power"`: one sheet of the circuit in that folder that
///   declares it, under a local name (an interface or net class the same way);
/// - `import { "LDO-3V3", sot23 } from "./lib/regulators.circuit"`: entries of a library file
///   (parts by MPN, footprints, symbols);
/// - `import * as conn from "./lib/connectors"`: a whole library folder.
///
/// An import names no kind: `symbol.0` is empty until the file is read, and each name keeps
/// the kind it is declared with (`crate::runtime::modules::declared_kind`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CircuitUse {
    /// `Some((kind, name))`: one name; `None`: a whole folder under `alias`.
    pub symbol: Option<(String, String)>,
    pub from: String,
    pub alias: Option<String>,
    pub revision: Option<String>,
}

impl CircuitUse {
    /// Whether the import names one `.circuit` file (a design or a library).
    pub fn imports_file(&self) -> bool {
        let from = self.from.to_ascii_lowercase();
        self.symbol.is_some()
            && (from.ends_with(crate::runtime::CIRCUIT_SUFFIX)
                || from.ends_with(crate::runtime::MODULE_SUFFIX))
    }

    /// The name the file refers to it by.
    pub fn local_name(&self) -> Option<&str> {
        self.alias
            .as_deref()
            .or(self.symbol.as_ref().map(|(_, name)| name.as_str()))
    }
}

/// How the source wrote what the printer would otherwise choose: each record's fields in
/// written order, and the defaults it wrote (`root = main`). The printer follows it, so a parsed
/// file prints as written. It carries no meaning: two designs that differ only in it are equal.
#[derive(Clone, Debug, Default)]
pub struct Written {
    /// Field names in written order, by declaration ([`Written::key`]).
    pub fields: BTreeMap<String, Vec<String>>,
    /// The defaults the source wrote, by name (`root`).
    pub defaults: std::collections::BTreeSet<String>,
}

impl PartialEq for Written {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Written {
    /// The key of a declaration: `net_class power`, or `component main/R1` for one in a sheet.
    pub fn key(word: &str, sheet: Option<&str>, name: &str) -> String {
        match sheet {
            Some(sheet) => format!("{word} {sheet}/{name}"),
            None => format!("{word} {name}"),
        }
    }

    /// The written field order of `key`, empty when the source didn't write it.
    pub fn order(&self, key: &str) -> &[String] {
        self.fields.get(key).map(Vec::as_slice).unwrap_or_default()
    }
}

/// `entries` in the written `order`: the fields it names first, as written, then the rest as
/// the printer orders them (a field an edit added).
pub fn in_written_order<T>(entries: &mut [(String, T)], order: &[String]) {
    if order.is_empty() {
        return;
    }
    entries.sort_by_key(|(k, _)| order.iter().position(|o| o == k).unwrap_or(order.len()));
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Design {
    pub name: String,
    /// The file's imports, one per name, in order.
    pub uses: Vec<CircuitUse>,
    pub sheets: BTreeMap<String, SheetDef>,
    pub root: String,
    pub net_classes: BTreeMap<String, NetClass>,
    pub interfaces: BTreeMap<String, InterfaceDef>,
    pub variants: BTreeMap<String, VariantDef>,
    pub params: BTreeMap<String, Param>,
    /// `simulation` sections, by name.
    pub simulations: BTreeMap<String, crate::simulation::SimulationDef>,
    /// The file's `part` declarations, by MPN: catalog parts embedded where they are used.
    pub parts: BTreeMap<String, crate::library::catalog::PartRecord>,
    /// The file's `footprint` declarations, by name.
    pub footprints: BTreeMap<String, crate::library::Package>,
    /// The file's `symbol` declarations, by name.
    pub symbols: BTreeMap<String, crate::library::Symbol>,
    /// A library: a `.module` holding only `footprint`, `symbol` and `part` declarations (and
    /// the imports of the modules it builds on).
    pub library: bool,
    /// The library entries written `private`: the module's own, which no other file imports.
    pub private: std::collections::BTreeSet<String>,
    /// The field order and defaults the source wrote, for printing.
    pub written: Written,
}

impl Design {
    pub fn new(name: &str) -> Self {
        Design {
            name: name.to_string(),
            root: "main".to_string(),
            ..Default::default()
        }
    }
    pub fn sheet_mut(&mut self, name: &str) -> &mut SheetDef {
        self.sheets
            .entry(name.to_string())
            .or_insert_with(|| SheetDef {
                name: name.to_string(),
                ..Default::default()
            })
    }
}

/// Fluent construction used by front ends and tests.
pub struct DesignBuilder<'a> {
    pub design: &'a mut Design,
    pub sheet: String,
}

impl<'a> DesignBuilder<'a> {
    pub fn new(design: &'a mut Design, sheet: &str) -> Self {
        design.sheet_mut(sheet);
        DesignBuilder {
            design,
            sheet: sheet.to_string(),
        }
    }
    fn s(&mut self) -> &mut SheetDef {
        self.design.sheets.get_mut(&self.sheet).unwrap()
    }
    pub fn component(&mut self, name: &str, part: &str) -> &mut ComponentDecl {
        self.s()
            .components
            .push(ComponentDecl::new(name, PartRef::Part(part.into())));
        self.s().components.last_mut().unwrap()
    }
    pub fn net(&mut self, name: &str) -> &mut NetDecl {
        self.s().nets.push(NetDecl {
            name: name.into(),
            class: None,
            global: false,
            params: BTreeMap::new(),
            renamed_from: None,
            source: SourceKey::default(),
        });
        self.s().nets.last_mut().unwrap()
    }
    pub fn global(&mut self, name: &str, class: Option<&str>) {
        let n = self.net(name);
        n.global = true;
        n.class = class.map(|c| c.to_string());
    }
    pub fn port(&mut self, name: &str, dir: PortDir) {
        self.s().ports.push(PortDecl {
            name: name.into(),
            dir,
            kind: PortKind::Signal,
            source: SourceKey::default(),
        });
    }
    pub fn bus_port(&mut self, name: &str, dir: PortDir, members: &[&str]) {
        self.s().ports.push(PortDecl {
            name: name.into(),
            dir,
            kind: PortKind::Bus(members.iter().map(|m| m.to_string()).collect()),
            source: SourceKey::default(),
        });
    }
    pub fn bus(&mut self, name: &str, members: &[&str]) {
        self.s().buses.push(BusDecl {
            name: name.into(),
            members: members.iter().map(|m| m.to_string()).collect(),
            source: SourceKey::default(),
        });
    }
    pub fn connect(&mut self, ends: Vec<Endpoint>) {
        self.s().connections.push(Connection {
            ends,
            source: SourceKey::default(),
        });
    }
    /// `connect_pins("NET", &[("U1","VDD"), ("C1","1")])`.
    pub fn wire(&mut self, net: &str, pins: &[(&str, &str)]) {
        let mut ends = vec![Endpoint::net(net)];
        ends.extend(pins.iter().map(|(c, p)| Endpoint::pin(c, p)));
        self.connect(ends);
    }
    pub fn instance(&mut self, name: &str, sheet: &str, repeat: Option<u32>) -> &mut SheetInstance {
        self.s().instances.push(SheetInstance {
            name: name.into(),
            sheet: sheet.into(),
            repeat,
            bindings: Vec::new(),
            renamed_from: None,
            designators: None,
            source: SourceKey::default(),
        });
        self.s().instances.last_mut().unwrap()
    }
    pub fn diff_pair(&mut self, name: &str, p: &str, n: &str, class: Option<&str>) {
        self.s().diff_pairs.push(DiffPairDecl {
            name: name.into(),
            p: p.into(),
            n: n.into(),
            class: class.map(|c| c.to_string()),
            source: SourceKey::default(),
        });
    }
    pub fn no_erc(&mut self, c: &str, p: &str) {
        self.s().no_erc.push(Endpoint::pin(c, p));
    }
}

/// Expands `D[0..7]` / `D[7:0]` style bus notation into member names; other names pass through.
pub fn expand_bus(name: &str) -> Vec<String> {
    if let (Some(o), Some(c)) = (name.find('['), name.rfind(']')) {
        let base = &name[..o];
        let inner = &name[o + 1..c];
        let sep = if inner.contains("..") { ".." } else { ":" };
        if let Some((a, b)) = inner.split_once(sep) {
            if let (Ok(a), Ok(b)) = (a.trim().parse::<i64>(), b.trim().parse::<i64>()) {
                let range: Vec<i64> = if a <= b {
                    (a..=b).collect()
                } else {
                    (b..=a).rev().collect()
                };
                return range.into_iter().map(|i| format!("{base}{i}")).collect();
            }
        }
    }
    vec![name.to_string()]
}

/// Item path helper: sheet-instance path plus a local name.
pub fn item_path(inst: &NamePath, local: &str) -> NamePath {
    inst.child(local)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bus_notation() {
        assert_eq!(expand_bus("D[0..3]"), vec!["D0", "D1", "D2", "D3"]);
        assert_eq!(expand_bus("A[2:0]"), vec!["A2", "A1", "A0"]);
        assert_eq!(expand_bus("SDA"), vec!["SDA"]);
    }

    #[test]
    fn tolerance_bounds() {
        let t = Tolerance::pm_percent(1.0);
        let (a, b) = t.bounds(10e3);
        assert!((a - 9900.0).abs() < 1e-9 && (b - 10100.0).abs() < 1e-9);
        assert!(t.within(10e3, &Tolerance::pm_percent(5.0)));
        assert!(!Tolerance::pm_percent(5.0).within(10e3, &t));
    }
}
