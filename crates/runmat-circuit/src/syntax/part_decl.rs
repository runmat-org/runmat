//! A circuit's `part` declarations: catalog parts embedded in the file that uses them.
//!
//! ```text
//! part "BUCK-60V-3A" = {
//!     manufacturer = "Sample Catalog",
//!     description = "60 V 3 A synchronous buck",
//!     category = regulator,
//!     package = "SOT23-6",
//!     symbol = buck_regulator,
//!     body = "models/buck.step",
//!     datasheet = "https://example.com/buck.pdf",
//!     params = { vin_max = "60 V" },
//!     pins = [
//!         { name = BST, pad = "1", type = passive },
//!         { name = GND, pad = "2", type = power_in }
//!     ],
//!     spice = { model = BUCK60, library = "models/buck.lib", nodes = [VIN, SW, FB, GND] }
//! }
//! ```
//!
//! `package` is a footprint-generator string (`"QFN24_4mm_P0.5_EP2.6"`), the identifier of a
//! `footprint` declaration in the file or a library it uses (`package = gps_lcc18`), or a
//! `.kicad_mod` file read in place for interop. `symbol` names a `symbol` declaration the part
//! draws with; `body` is an MCAD `.part` or a STEP file over the footprint's 3D body; `nc`
//! lists pads the part leaves without a pin. `wiring = field` in place of `package` declares a
//! part with no footprint, such as a receptacle or a breaker wired in the field: its pins take
//! no pads, and it appears on schematics, in netlists and in the BOM, but no board places it.
//! A part with neither `package` nor `wiring = field` is an error.

use super::printer::{list, name, names, record, PrintError};
use super::*;
use crate::library::catalog::{PartPin, PartRecord, PartSpice};

fn text_of(expr: Expr, span: Span) -> Read<String> {
    word_of(Some(expr), span)
}

fn pin_of(expr: Expr, span: Span) -> Read<PartPin> {
    let mut pin = PartPin {
        name: String::new(),
        pads: vec![],
        kind: "passive".into(),
    };
    for (field, value) in record_of(Some(expr), span)? {
        match field.as_str() {
            "name" => pin.name = text_of(value, span)?,
            "pad" => pin.pads = vec![text_of(value, span)?],
            "pads" => pin.pads = words_of(Some(value), span)?,
            "type" => pin.kind = text_of(value, span)?,
            other => {
                return Err(diagnostic(
                    "circuit.part.invalid",
                    value.span(),
                    format!(
                    "a part's pin has no `{other}`; it takes `name`, `pad` or `pads`, and `type`"
                ),
                ))
            }
        }
    }
    if pin.name.is_empty() {
        return Err(diagnostic(
            "circuit.part.invalid",
            span,
            "a part's pin needs its `name`",
        ));
    }
    Ok(pin)
}

/// Keep the first occurrence's symbol position and collect its pads in source order.
/// Catalog validation and elaboration expect one record per logical pin.
fn pins_of(items: Vec<Expr>, mpn: &str, span: Span) -> Read<Vec<PartPin>> {
    let mut pins: Vec<PartPin> = Vec::new();
    let mut indices = BTreeMap::<String, usize>::new();
    for item in items {
        let at = item.span();
        let pin = pin_of(item, span)?;
        let Some(&index) = indices.get(&pin.name) else {
            indices.insert(pin.name.clone(), pins.len());
            pins.push(pin);
            continue;
        };
        let first = &mut pins[index];
        let invalid = |reason: &str| {
            diagnostic(
                "circuit.part.invalid",
                at,
                format!("part `{mpn}`: pin `{}` {reason}", first.name),
            )
        };
        if first.kind != pin.kind {
            return Err(invalid(&format!(
                "has conflicting types `{}` and `{}`",
                first.kind, pin.kind
            )));
        }
        if first.pads.is_empty() || pin.pads.is_empty() {
            return Err(invalid("needs distinct pads when listed more than once"));
        }
        for pad in pin.pads {
            if first.pads.contains(&pad) {
                return Err(invalid(&format!("lists pad `{pad}` twice")));
            }
            first.pads.push(pad);
        }
    }
    Ok(pins)
}

fn spice_of(expr: Expr, span: Span) -> Read<PartSpice> {
    let mut spice = PartSpice::default();
    for (field, value) in record_of(Some(expr), span)? {
        match field.as_str() {
            "model" => spice.model = text_of(value, span)?,
            "library" => spice.library = Some(text_of(value, span)?),
            "nodes" => spice.nodes = words_of(Some(value), span)?,
            "device" => spice.device = Some(text_of(value, span)?),
            other => return Err(diagnostic("circuit.part.invalid", value.span(), format!("a part's `spice` has no `{other}`; it takes `model`, `library`, `nodes` and `device`"))),
        }
    }
    if spice.model.is_empty() {
        return Err(diagnostic(
            "circuit.part.invalid",
            span,
            "a part's `spice` needs its `model`",
        ));
    }
    Ok(spice)
}

/// Reads `part "<mpn>" = { … }`.
pub(super) fn read(mpn: String, expr: Option<Expr>, span: Span) -> Read<PartRecord> {
    let mut part = PartRecord {
        mpn,
        ..Default::default()
    };
    for (field, value) in record_of(expr, span)? {
        match field.as_str() {
            "manufacturer" => part.manufacturer = text_of(value, span)?,
            "description" => part.description = text_of(value, span)?,
            "category" => part.category = text_of(value, span)?,
            "prefix" => part.prefix = text_of(value, span)?,
            "package" => {
                if crate::library::catalog::has_no_package(&part) {
                    return Err(diagnostic("circuit.part.invalid", value.span(), format!("part `{}` is wired in the field (`wiring = field`) and takes no `package`", part.mpn)));
                }
                match value {
                    Expr::Reference(r) if r.segments() == ["none"] => {
                        return Err(diagnostic("circuit.form.replaced", r.span(), format!("part `{}`: a part wired in the field writes `wiring = field` in place of `package = none`", part.mpn)))
                    }
                    Expr::Reference(r) if r.segments().len() == 1 => part.footprint = Some(r.segments().remove(0)),
                    other => part.package = crate::library::footprint::canonical(&text_of(other, span)?),
                }
            }
            "wiring" => {
                let word = text_of(value.clone(), span)?;
                if word != crate::library::catalog::FIELD_WIRING {
                    return Err(diagnostic("circuit.part.invalid", value.span(), format!("`wiring = {word}`: a part's `wiring` is `field`, for a part wired in the field with no footprint")));
                }
                if !part.package.is_empty() || part.footprint.is_some() {
                    return Err(diagnostic("circuit.part.invalid", value.span(), format!("part `{}` has a `package` and takes no `wiring = field`", part.mpn)));
                }
                part.package = crate::library::catalog::NO_PACKAGE.into();
            }
            "symbol" => part.symbol = Some(text_of(value, span)?),
            "body" => part.body = Some(text_of(value, span)?),
            "nc" => part.nc = words_of(Some(value), span)?,
            "datasheet" => part.datasheet = Some(text_of(value, span)?),
            "params" => {
                for (k, v) in record_of(Some(value), span)? {
                    part.params.insert(k, text_of(v, span)?);
                }
            }
            "pins" => match value {
                Expr::List(items) => {
                    part.pins = pins_of(items.items(), &part.mpn, span)?
                }
                other => return Err(diagnostic("circuit.part.invalid", other.span(), "a part's `pins` is a list of `{ name, pad, type }` records")),
            },
            "spice" => part.spice = Some(spice_of(value, span)?),
            other => {
                return Err(diagnostic("circuit.part.invalid", 
                    value.span(),
                    format!("a part has no `{other}`; it takes manufacturer, description, category, prefix, package or wiring, symbol, body, datasheet, params, pins, nc and spice"),
                ))
            }
        }
    }
    if part.package.is_empty() && part.footprint.is_none() {
        return Err(diagnostic("circuit.part.invalid", 
            span,
            format!("part `{}` needs its `package`: a footprint, or `wiring = field` for a part wired in the field", part.mpn),
        ));
    }
    crate::library::catalog::check(&part)
        .map_err(|m| diagnostic("circuit.part.invalid", span, m))?;
    Ok(part)
}

/// The value written after `part "<mpn>" = `, which [`read`] reads back to `part`.
pub fn print(part: &PartRecord) -> Result<String, PrintError> {
    let mut entries: Vec<(String, String)> =
        vec![("manufacturer".into(), quote(&part.manufacturer))];
    if !part.description.is_empty() {
        entries.push(("description".into(), quote(&part.description)));
    }
    if !part.category.is_empty() {
        entries.push(("category".into(), name(&part.category)));
    }
    if !part.prefix.is_empty() {
        entries.push(("prefix".into(), name(&part.prefix)));
    }
    match &part.footprint {
        Some(f) => entries.push(("package".into(), name(f))),
        None if crate::library::catalog::has_no_package(part) => entries.push((
            "wiring".into(),
            crate::library::catalog::FIELD_WIRING.into(),
        )),
        None => entries.push((
            "package".into(),
            quote(&crate::library::footprint::canonical(&part.package)),
        )),
    }
    if let Some(s) = &part.symbol {
        entries.push(("symbol".into(), name(s)));
    }
    if let Some(b) = &part.body {
        entries.push(("body".into(), quote(b)));
    }
    if let Some(d) = &part.datasheet {
        entries.push(("datasheet".into(), quote(d)));
    }
    if !part.params.is_empty() {
        let params: Vec<(String, String)> = part
            .params
            .iter()
            .map(|(k, v)| (k.clone(), quote(v)))
            .collect();
        entries.push(("params".into(), record(&params)));
    }
    let pins: Vec<String> = part
        .pins
        .iter()
        .map(|p| {
            let pads = match p.pads.as_slice() {
                [one] => ("pad".to_string(), quote(one)),
                many => (
                    "pads".to_string(),
                    list(&many.iter().map(|x| quote(x)).collect::<Vec<_>>()),
                ),
            };
            format!(
                "{{ name = {}, {} = {}, type = {} }}",
                name(&p.name),
                pads.0,
                pads.1,
                name(&p.kind)
            )
        })
        .collect();
    if pins.is_empty() {
        return Err(PrintError(format!("part `{}` has no pins", part.mpn)));
    }
    entries.push((
        "pins".into(),
        format!("[\n{INDENT}{},\n]", pins.join(&format!(",\n{INDENT}"))),
    ));
    if !part.nc.is_empty() {
        entries.push((
            "nc".into(),
            list(&part.nc.iter().map(|x| quote(x)).collect::<Vec<_>>()),
        ));
    }
    if let Some(s) = &part.spice {
        let mut e = vec![("model".to_string(), name(&s.model))];
        if let Some(l) = &s.library {
            e.push(("library".into(), quote(l)));
        }
        if !s.nodes.is_empty() {
            e.push(("nodes".into(), names(&s.nodes)));
        }
        if let Some(d) = &s.device {
            e.push(("device".into(), name(d)));
        }
        entries.push(("spice".into(), record(&e)));
    }
    Ok(record(&entries))
}

/// The whole statement, `part "<mpn>" = { … }`.
pub fn statement(part: &PartRecord) -> Result<String, PrintError> {
    Ok(format!(
        "{} {} = {}",
        words::PART,
        quote(&part.mpn),
        print(part)?
    ))
}
