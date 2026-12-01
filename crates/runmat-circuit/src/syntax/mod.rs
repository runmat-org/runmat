//! The `.circuit` front end on the shared design grammar.
//!
//! It reads a `.circuit` source's lossless tree into a [`Design`] through plain construction,
//! with a [`SourceKey`] on every declaration, and prints a design back. The statement words are
//! this front end's registry ([`words`]); the grammar knows none of them.
//!
//! ```text
//! runmat 0.7
//! std 1
//!
//! circuit sensor {
//!     root = main
//!     param supply = 3.3 V ± 5 %
//!     net_class power = { trace_width = 0.0005 m }
//!     interface usb2 = { members = [DP, DN], diff_pairs = [[DP, DN]] }
//!     variant lite = { overrides = { U3 = not_fitted } }
//!
//!     sheet main {
//!         port VIN : power
//!         port D : in = bus [D0, D1]
//!         component R1 : "R0402-10K" = { value = 10000 ohm ± 1 %, classes = [power] }
//!         net GND = { class = power, global = true }
//!         net SW
//!         bus DATA = [D0, D1]
//!         harness USB = usb2
//!         instance pwr = { sheet = power, repeat = 2, bind = { VIN = net.VBUS } }
//!         connect [U1.VIN, net.VIN, port.VIN]
//!         no_erc = [U1.PG]
//!         diff_pair usb = { p = DP, n = DN }
//!     }
//! }
//! ```
//!
//! Quantities print in SI units (`10000 ohm`), so a design reads back bit for bit; any unit
//! the rules' unit table knows (`10 kohm`, `0.5 mm`) reads in. Endpoints are references
//! (`R1.VIN`, `net.GND`, `port.VIN`, `bus.D.D0`, `harness.USB.DP`, `instance.pwr.VIN`), or
//! the same text quoted when a name is not a word (`"C1.1"`, `"net.+3V3"`,
//! `"instance.ch.VIN#2"` for one channel).

pub mod board;
pub mod board_edit;
pub mod circuit_edit;
pub mod layout;
pub mod footprint_decl;
pub mod part_decl;
pub mod summaries;
pub mod symbol_decl;
pub mod simulation;
pub mod simulation_print;
pub mod simulation_spans;
mod forms;
mod declared;
use declared::read_declared;
mod printer;
pub use forms::*;
pub use printer::*;
pub(crate) mod values;

pub(crate) use crate::ir::{in_written_order, Written};
use crate::ir::{
    Binding, BlanketDecl, BusDecl, ComponentDecl, Connection, Design, DiffPairDecl, Endpoint,
    Fitting, HarnessDecl, InterfaceDef, NetClass, NetDecl, Param, ParamValue, PartRef, PortDecl,
    PortDir, PortKind, SheetDef, SheetInstance, Tolerance, ValueCall, VariantDef,
};
use crate::units::RegistryUnits;
use runmat_language::ast::{self, Expr, Headed, Item, Statement};
use runmat_language::json::{format_f64, is_bare_key, is_bare_word, quote, INDENT};
use runmat_language::{parse_source, Dialect, FeaSyntaxDiagnostic};
use runmat_rules::{parse_quantity, Dim, Quantity, SourceKey};
use runmat_types::Span;
use std::collections::BTreeMap;

/// The `.circuit` statement words: the front end's registry.
pub mod words {
    pub const CIRCUIT: &str = "circuit";
    pub const SHEET: &str = "sheet";
    pub const ROOT: &str = "root";
    pub const PARAM: &str = "param";
    pub const NET_CLASS: &str = "net_class";
    pub const INTERFACE: &str = "interface";
    pub const VARIANT: &str = "variant";
    pub const PORT: &str = "port";
    pub const COMPONENT: &str = "component";
    pub const NET: &str = "net";
    pub const BUS: &str = "bus";
    pub const HARNESS: &str = "harness";
    pub const INSTANCE: &str = "instance";
    pub const CONNECT: &str = "connect";
    pub const NO_ERC: &str = "no_erc";
    pub const DIFF_PAIR: &str = "diff_pair";
    /// One directive over several nets (`blanket rails = { nets = [VIN, GND], class = power }`).
    pub const BLANKET: &str = "blanket";
    /// A note on a sheet (`text note1 = "5 V in from J1"`); its place is in the lock.
    pub const TEXT: &str = "text";
    pub const SIMULATION: &str = "simulation";
    /// Statements inside a `simulation` section.
    pub const SOURCE: &str = "source";
    /// A SPICE model (`spice_model "NMOS-40V" = { library, subckt, pins }`).
    pub const MODEL: &str = "spice_model";
    pub const TOLERANCE: &str = "tolerance";
    pub const ANALYSIS: &str = "analysis";
    pub const PROBE: &str = "probe";
    pub const MEASURE: &str = "measure";
    pub const OPTION: &str = "option";
    /// A catalog part embedded in the circuit (`part "<mpn>" = { … }`).
    pub const PART: &str = "part";
    /// A footprint declared in the file (`footprint <name> = { … }`).
    pub const FOOTPRINT: &str = "footprint";
    /// A schematic symbol declared in the file (`symbol <name> = { … }`).
    pub const SYMBOL: &str = "symbol";
    /// Every statement word, for completion and the highlighter.
    pub const ALL: &[&str] = &[
        CIRCUIT, SHEET, ROOT, PARAM, NET_CLASS, INTERFACE, VARIANT, PORT, COMPONENT, NET, BUS,
        HARNESS, INSTANCE, CONNECT, NO_ERC, DIFF_PAIR, BLANKET, TEXT, SIMULATION, SOURCE, MODEL,
        TOLERANCE, ANALYSIS, PROBE, MEASURE, OPTION, PART, FOOTPRINT, SYMBOL,
    ];
}

/// Port directions by their written word.
const DIRECTIONS: &[(&str, PortDir)] = &[
    ("in", PortDir::In),
    ("out", PortDir::Out),
    ("inout", PortDir::InOut),
    ("passive", PortDir::Passive),
    ("power", PortDir::Power),
];

/// The SI symbol each printed dimension takes (scale 1, so values print exactly).
const SI_SYMBOLS: &[(&str, Dim)] = &[
    ("m", Dim::LENGTH),
    ("kg", Dim::MASS),
    ("s", Dim::TIME),
    ("A", Dim::CURRENT),
    ("K", Dim::TEMPERATURE),
    ("V", Dim::VOLTAGE),
    ("ohm", Dim::RESISTANCE),
    ("S", Dim::CONDUCTANCE),
    ("F", Dim::CAPACITANCE),
    ("H", Dim::INDUCTANCE),
    ("Hz", Dim::FREQUENCY),
    ("W", Dim::POWER),
    ("J", Dim::ENERGY),
    ("C", Dim::CHARGE),
    ("N", Dim::FORCE),
    ("Pa", Dim::PRESSURE),
    ("K/W", Dim::THERMAL_RESISTANCE),
    ("W/mK", Dim::THERMAL_CONDUCTIVITY),
];

/// A parsed `.circuit` file.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedCircuit {
    /// The design, when the source is free of errors.
    pub design: Option<Design>,
    pub diagnostics: Vec<FeaSyntaxDiagnostic>,
}

fn diagnostic(code: &str, span: Span, message: impl Into<String>) -> FeaSyntaxDiagnostic {
    FeaSyntaxDiagnostic::coded(code, span, message)
}

type Read<T> = Result<T, FeaSyntaxDiagnostic>;

struct Reader<'a> {
    path: &'a str,
    diagnostics: Vec<FeaSyntaxDiagnostic>,
    /// The field order and defaults the source writes ([`crate::ir::Written`]).
    written: crate::ir::Written,
}

impl Reader<'_> {
    fn key(&self, span: Span) -> SourceKey {
        SourceKey::new(self.path, span.start as u32, span.end as u32)
    }

    fn note<T>(&mut self, result: Read<T>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                self.diagnostics.push(error);
                None
            }
        }
    }
}

/// Parses a `.circuit` source, or a `.module` of library entries (by `path`'s extension).
pub fn parse_circuit(path: &str, source: &str) -> ParsedCircuit {
    let module = Dialect::for_path(path) == Some(Dialect::Module);
    let dialect = if module {
        Dialect::Module
    } else {
        Dialect::Circuit
    };
    let syntax = parse_source(dialect, source);
    let mut reader = Reader {
        path,
        diagnostics: syntax.diagnostics.clone(),
        written: Default::default(),
    };
    let mut design: Option<Design> = None;
    let mut loose_sheets = Vec::new();
    let mut uses: Vec<crate::ir::CircuitUse> = Vec::new();
    let mut declared = Design::default();
    let mut private = std::collections::BTreeSet::new();
    for item in syntax.file().items() {
        match item {
            Item::Declaration(declaration)
                if [words::FOOTPRINT, words::SYMBOL, words::PART]
                    .contains(&declaration.keyword().as_str()) =>
            {
                let name = declaration.name().map(|n| n.text()).unwrap_or_default();
                if declaration.is_private() {
                    if module {
                        private.insert(name.clone());
                    } else {
                        reader.diagnostics.push(diagnostic("circuit.declaration.invalid", 
                            declaration.keyword_span(),
                            "`private` keeps a module's entry out of its interface; a circuit's own declarations are already its own",
                        ));
                    }
                }
                read_declared(
                    &mut reader,
                    &mut declared,
                    &declaration.keyword(),
                    name,
                    declaration.value(),
                    declaration.span(),
                );
            }
            Item::Declaration(declaration) if declaration.keyword() == words::CIRCUIT => {
                if design.is_some() {
                    reader.diagnostics.push(diagnostic(
                        "circuit.declaration.duplicate",
                        declaration.span(),
                        "a file holds one `circuit`",
                    ));
                    continue;
                }
                design = Some(read_circuit(&mut reader, &declaration));
            }
            Item::Declaration(declaration) if declaration.keyword() == words::SHEET => {
                loose_sheets.push(declaration);
            }
            Item::Declaration(_) | Item::Error(_) => {}
            Item::Use(declaration) => reader.diagnostics.push(board::use_refused(&declaration)),
            Item::Import(import) => {
                if let Some(read) = reader.note(read_import(&import, &uses)) {
                    uses.extend(read);
                }
            }
        }
    }
    let library = module || (design.is_none() && loose_sheets.is_empty());
    let entries = !(declared.footprints.is_empty()
        && declared.symbols.is_empty()
        && declared.parts.is_empty());
    if !module && library && entries {
        // 0.7.4: a library is a module; the import lines that name it change only the extension.
        reader.diagnostics.push(diagnostic("circuit.declaration.invalid", 
            Span::default(),
            format!(
                "library entries live in a `.module` file since 0.7.4: rename this file to `{}.module` and import from that path",
                Dialect::Circuit.stem(path)
            ),
        ));
    }
    let mut design = design.unwrap_or_else(|| {
        if !library {
            reader.diagnostics.push(diagnostic(
                "circuit.declaration.invalid",
                Span::default(),
                "expected a `circuit <name> { … }` declaration",
            ));
        }
        Design::new(&dialect.stem(path))
    });
    design.library = library;
    design.private = private;
    for sheet in loose_sheets {
        read_sheet(&mut reader, &mut design, &sheet);
    }
    for (name, f) in declared.footprints {
        if design.footprints.insert(name.clone(), f).is_some() {
            reader.diagnostics.push(diagnostic(
                "circuit.declaration.duplicate",
                Span::default(),
                format!("footprint `{name}` is declared twice"),
            ));
        }
    }
    for (name, s) in declared.symbols {
        if design.symbols.insert(name.clone(), s).is_some() {
            reader.diagnostics.push(diagnostic(
                "circuit.declaration.duplicate",
                Span::default(),
                format!("symbol `{name}` is declared twice"),
            ));
        }
    }
    for (name, p) in declared.parts {
        if design.parts.insert(name.clone(), p).is_some() {
            reader.diagnostics.push(diagnostic(
                "circuit.declaration.duplicate",
                Span::default(),
                format!("part `{name}` is declared twice"),
            ));
        }
    }
    design.uses = uses;
    design.written = std::mem::take(&mut reader.written);
    ParsedCircuit {
        design: reader.diagnostics.is_empty().then_some(design),
        diagnostics: reader.diagnostics,
    }
}

/// An `import` line's names, checked against the names already imported.
fn read_import(
    import: &ast::Import,
    earlier: &[crate::ir::CircuitUse],
) -> Read<Vec<crate::ir::CircuitUse>> {
    let mut out: Vec<crate::ir::CircuitUse> = Vec::new();
    for item in board::import_uses(import)? {
        let u = crate::ir::CircuitUse {
            symbol: item.symbol,
            from: item.from,
            alias: item.alias,
            revision: item.revision,
        };
        let lower = u.from.to_ascii_lowercase();
        if u.symbol.is_none()
            && (lower.ends_with(crate::runtime::CIRCUIT_SUFFIX)
                || lower.ends_with(crate::runtime::MODULE_SUFFIX))
        {
            return Err(diagnostic(
                "circuit.declaration.invalid",
                import.span(),
                format!(
                    "a file's entries are imported by name: `import {{ <name>, … }} from \"{}\"`",
                    u.from
                ),
            ));
        }
        if let Some(name) = u.local_name() {
            if earlier
                .iter()
                .chain(&out)
                .any(|e| e.local_name() == Some(name))
            {
                return Err(diagnostic(
                    "circuit.declaration.invalid",
                    import.span(),
                    format!("`{name}` is already imported; give one of them `as <name>`"),
                ));
            }
        }
        out.push(u);
    }
    Ok(out)
}

/// The import lines for a design's imports, in order.
fn import_lines(uses: &[crate::ir::CircuitUse]) -> Vec<String> {
    let items: Vec<runmat_language::document::UseItem> = uses
        .iter()
        .map(|u| runmat_language::document::UseItem {
            symbol: u.symbol.clone(),
            from: u.from.clone(),
            alias: u.alias.clone(),
            revision: u.revision.clone(),
            span: Span::default(),
        })
        .collect();
    runmat_language::document::print_imports(&items)
}

/// Brings in what a design's imports name: the sheets, interfaces and net classes of imported
/// circuits (`load` resolves an import to the design that declares it). A `sheet` or `interface`
/// use takes that one item under its local name, with the sheets it instances. The design's
/// own declarations win over used ones of the same name; a name two uses bring in is an
/// error. `library` uses name part libraries, which the pool resolves.
pub fn resolve_uses(
    design: &mut Design,
    load: &dyn Fn(&crate::ir::CircuitUse) -> Result<Design, String>,
) -> Result<(), String> {
    let mut brought: BTreeMap<String, String> = BTreeMap::new();
    let mut claim = |kind: &str, name: &str, from: &str| -> Result<(), String> {
        match brought.insert(format!("{kind} {name}"), from.to_owned()) {
            Some(other) if other != from => Err(format!(
                "{kind} `{name}` comes from both \"{other}\" and \"{from}\""
            )),
            _ => Ok(()),
        }
    };
    for u in design.uses.clone() {
        let Some((written, name)) = &u.symbol else {
            continue;
        };
        if written == "library" {
            continue;
        }
        let used = load(&u)?;
        // An import names no kind: the name's declaration gives it. A library's entries are
        // the pool's (`crate::runtime::libraries`).
        if used.library {
            continue;
        }
        let kind = match written.as_str() {
            "" => crate::runtime::modules::declared_kind(&used, name)
                .ok_or_else(|| format!("\"{}\" declares no `{name}`", u.from))?
                .to_owned(),
            kind => kind.to_owned(),
        };
        let kind = &kind;
        let local = u.local_name().unwrap_or(name).to_owned();
        let mut add_sheet =
            |design: &mut Design, sheet: &str, as_name: &str| -> Result<(), String> {
                // The sheet and every sheet it instances, transitively.
                let mut todo = vec![(sheet.to_owned(), as_name.to_owned())];
                while let Some((s, local)) = todo.pop() {
                    let mut def = used
                        .sheets
                        .get(&s)
                        .cloned()
                        .ok_or_else(|| format!("\"{}\" has no sheet `{s}`", u.from))?;
                    for i in &def.instances {
                        todo.push((i.sheet.clone(), i.sheet.clone()));
                    }
                    if design.sheets.contains_key(&local) {
                        continue;
                    }
                    claim("sheet", &local, &u.from)?;
                    def.name = local.clone();
                    design.sheets.insert(local, def);
                }
                Ok(())
            };
        match kind.as_str() {
            "circuit" => {
                let sheets: Vec<String> = used.sheets.keys().cloned().collect();
                for s in sheets {
                    add_sheet(design, &s, &s)?;
                }
                for (k, i) in &used.interfaces {
                    claim("interface", k, &u.from)?;
                    design
                        .interfaces
                        .entry(k.clone())
                        .or_insert_with(|| i.clone());
                }
                for (k, c) in &used.net_classes {
                    claim("net_class", k, &u.from)?;
                    design
                        .net_classes
                        .entry(k.clone())
                        .or_insert_with(|| c.clone());
                }
            }
            "sheet" => add_sheet(design, name, &local)?,
            "interface" => {
                let i = used
                    .interfaces
                    .get(name)
                    .ok_or_else(|| format!("\"{}\" has no interface `{name}`", u.from))?;
                claim("interface", &local, &u.from)?;
                design.interfaces.entry(local).or_insert_with(|| i.clone());
            }
            "net_class" => {
                let c = used
                    .net_classes
                    .get(name)
                    .ok_or_else(|| format!("\"{}\" has no net class `{name}`", u.from))?;
                claim("net_class", &local, &u.from)?;
                let mut c = c.clone();
                c.name = local.clone();
                design.net_classes.entry(local).or_insert(c);
            }
            _ => {}
        }
    }
    Ok(())
}

fn read_circuit(reader: &mut Reader<'_>, declaration: &ast::Declaration) -> Design {
    let name = declaration.name().map(|n| n.text()).unwrap_or_default();
    let mut design = Design::new(&name);
    let Some(block) = declaration.block() else {
        return design;
    };
    for statement in block.statements() {
        let span = statement.span();
        match &statement {
            Statement::Block(sheet) if sheet.keyword() == words::SHEET => {
                read_sheet(reader, &mut design, sheet)
            }
            Statement::Block(sim) if sim.keyword() == words::SIMULATION => {
                if let Some(s) = simulation::read(reader, sim) {
                    if design.simulations.contains_key(&s.name) {
                        reader.diagnostics.push(diagnostic("circuit.declaration.duplicate", span, format!("simulation `{}` is declared twice", s.name)));
                    } else {
                        design.simulations.insert(s.name.clone(), s);
                    }
                }
            }
            Statement::Assignment(assignment) if assignment.target() == [words::ROOT] => {
                if let Some(root) = reader.note(word_of(assignment.value(), span)) {
                    design.root = root;
                    reader.written.defaults.insert(words::ROOT.to_owned());
                }
            }
            Statement::Value(value) => {
                let word = value.keyword();
                let name = value.name().map(|n| n.text()).unwrap_or_default();
                let key = reader.key(span);
                match word.as_str() {
                    words::PARAM => {
                        if let Some(param) = reader.note(read_param(value.value(), span, key)) {
                            design.params.insert(name, param);
                        }
                    }
                    words::NET_CLASS => {
                        reader.written.fields.insert(
                            crate::ir::Written::key(words::NET_CLASS, None, &name),
                            field_names(value.value()),
                        );
                        if let Some(params) = reader.note(read_params(value.value(), span, &key)) {
                            design.net_classes.insert(
                                name.clone(),
                                NetClass {
                                    name,
                                    params,
                                    source: key,
                                },
                            );
                        }
                    }
                    words::INTERFACE => {
                        if let Some(interface) =
                            reader.note(read_interface(name.clone(), value.value(), span))
                        {
                            design.interfaces.insert(name, interface);
                        }
                    }
                    words::VARIANT => {
                        if let Some(variant) =
                            reader.note(read_variant(name.clone(), value.value(), span))
                        {
                            design.variants.insert(name, variant);
                        }
                    }
                    words::PART | words::FOOTPRINT | words::SYMBOL => {
                        read_declared(reader, &mut design, &word, name, value.value(), span)
                    }
                    other => reader.diagnostics.push(diagnostic("circuit.declaration.invalid", 
                        span,
                        format!("`{other}` does not start a circuit statement"),
                    )),
                }
            }
            _ => reader.diagnostics.push(diagnostic("circuit.declaration.invalid", 
                span,
                "expected a sheet, a simulation, `root`, `param`, `net_class`, `interface`, `variant`, `part`, `footprint` or `symbol`",
            )),
        }
    }
    design
}

fn read_sheet<H: Headed>(reader: &mut Reader<'_>, design: &mut Design, header: &H) {
    let name = header.name().map(|n| n.text()).unwrap_or_default();
    if design.sheets.contains_key(&name) {
        reader.diagnostics.push(diagnostic(
            "circuit.declaration.duplicate",
            header.keyword_span(),
            format!("sheet `{name}` is declared twice"),
        ));
        return;
    }
    let mut sheet = SheetDef {
        name: name.clone(),
        ..Default::default()
    };
    if let Some(block) = header.block() {
        for statement in block.statements() {
            read_sheet_statement(reader, &mut sheet, &statement);
        }
    }
    design.sheets.insert(name, sheet);
}

/// The field names of a record value, in written order.
fn field_names(value: Option<Expr>) -> Vec<String> {
    match value {
        Some(value @ Expr::Record(_)) => record_of(Some(value), Span::default())
            .map(|fields| fields.into_iter().map(|(k, _)| k).collect())
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn read_sheet_statement(reader: &mut Reader<'_>, sheet: &mut SheetDef, statement: &Statement) {
    let span = statement.span();
    let key = reader.key(span);
    match statement {
        Statement::Value(value) => {
            let word = value.keyword();
            let name = value.name().map(|n| n.text()).unwrap_or_default();
            if word == words::COMPONENT || word == words::NET {
                reader.written.fields.insert(
                    crate::ir::Written::key(&word, Some(&sheet.name), &name),
                    field_names(value.value()),
                );
            }
            let result: Read<()> = (|| {
                match word.as_str() {
                    words::PARAM => {
                        sheet
                            .params
                            .insert(name, read_param(value.value(), span, key)?);
                    }
                    words::PORT => sheet.ports.push(read_port(name, value, span, key)?),
                    words::COMPONENT => sheet.components.push(read_component(
                        name,
                        value.type_text(),
                        value.value(),
                        span,
                        key,
                    )?),
                    words::NET => sheet.nets.push(read_net(name, value.value(), span, key)?),
                    words::BUS => sheet.buses.push(BusDecl {
                        name,
                        members: words_of(value.value(), span)?,
                        source: key,
                    }),
                    words::TEXT => match value.value() {
                        Some(Expr::String(s)) => sheet.texts.push(crate::ir::TextDecl {
                            name,
                            text: s.value(),
                            source: key,
                        }),
                        _ => {
                            return Err(diagnostic(
                                "circuit.declaration.invalid",
                                span,
                                "a text is `text <name> = \"…\"`",
                            ))
                        }
                    },
                    words::HARNESS => sheet.harnesses.push(HarnessDecl {
                        name,
                        interface: word_of(value.value(), span)?,
                        source: key,
                    }),
                    words::INSTANCE => {
                        sheet
                            .instances
                            .push(read_instance(name, value.value(), span, key)?)
                    }
                    words::DIFF_PAIR => {
                        let record = record_of(value.value(), span)?;
                        let mut pair = DiffPairDecl {
                            name,
                            p: String::new(),
                            n: String::new(),
                            class: None,
                            source: key,
                        };
                        for (field, expr) in record {
                            match field.as_str() {
                                "p" => pair.p = word_of(Some(expr), span)?,
                                "n" => pair.n = word_of(Some(expr), span)?,
                                "class" => pair.class = Some(word_of(Some(expr), span)?),
                                other => {
                                    return Err(diagnostic(
                                        "circuit.declaration.invalid",
                                        span,
                                        format!("a diff pair has no `{other}`"),
                                    ))
                                }
                            }
                        }
                        sheet.diff_pairs.push(pair);
                    }
                    words::BLANKET => {
                        sheet
                            .blankets
                            .push(read_blanket(name, value.value(), span, key)?)
                    }
                    other => {
                        return Err(diagnostic(
                            "circuit.declaration.invalid",
                            span,
                            format!("`{other}` does not start a sheet statement"),
                        ))
                    }
                }
                Ok(())
            })();
            reader.note(result);
        }
        Statement::Command(command) if command.word() == words::CONNECT => {
            let result: Read<()> = (|| {
                sheet.connections.push(Connection {
                    ends: endpoints(command.argument(), span)?,
                    source: key,
                });
                Ok(())
            })();
            reader.note(result);
        }
        Statement::Command(command) if command.word() == words::NET => {
            let name = match command.argument() {
                Some(Expr::Reference(r)) if r.segments().len() == 1 => Some(r.segments().remove(0)),
                Some(Expr::String(s)) => Some(s.value()),
                _ => None,
            };
            match name {
                Some(name) => sheet.nets.push(NetDecl {
                    name,
                    class: None,
                    global: false,
                    params: BTreeMap::new(),
                    renamed_from: None,
                    source: key,
                }),
                None => reader.diagnostics.push(diagnostic(
                    "circuit.declaration.invalid",
                    span,
                    "a net is `net <name>`",
                )),
            }
        }
        Statement::Assignment(assignment) => {
            let target = assignment.target();
            let result: Read<()> = (|| {
                match target.as_slice() {
                    [word] if word == words::CONNECT => {
                        return Err(diagnostic(
                            "circuit.declaration.invalid",
                            span,
                            "a connection is the relation `connect [ … ]`, with no `=`",
                        ))
                    }
                    [word] if word == words::NO_ERC => {
                        sheet.no_erc.extend(endpoints(assignment.value(), span)?)
                    }
                    _ => {
                        return Err(diagnostic(
                            "circuit.declaration.invalid",
                            span,
                            "expected `connect [ … ]` or `no_erc = [ … ]`",
                        ))
                    }
                }
                Ok(())
            })();
            reader.note(result);
        }
        _ => reader.diagnostics.push(diagnostic(
            "circuit.declaration.invalid",
            span,
            "this is not a sheet statement",
        )),
    }
}
