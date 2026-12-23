//! A KiCad import's `part` declarations: each component's library symbol, read into the
//! schematic's pool, becomes a part of the circuit, so the imported `.circuit` compiles on its
//! own, as the other PCB imports' circuits do.

use crate::import::{file_safe, Report};
use crate::ir::{Design, PartRef};
use crate::library::catalog::{PartPin, PartRecord};
use crate::library::{Package, Pool};
use std::collections::BTreeMap;

/// Part-number properties, in the order they're preferred.
const MPN_KEYS: &[&str] = &[
    "MPN",
    "Manufacturer Part Number",
    "Manufacturer_Part_Number",
    "Part Number",
];
const MAKER_KEYS: &[&str] = &["Manufacturer", "MFR", "Manufacturer_Name"];

fn property<'a>(props: &'a BTreeMap<String, String>, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| {
        props
            .iter()
            .find(|(p, v)| p.eq_ignore_ascii_case(k) && !v.trim().is_empty())
            .map(|(_, v)| v.trim())
    })
}

/// The board's packages by designator (`R1` → the package the board places), from a board
/// read beside the schematic.
pub(crate) fn board_packages(board: &crate::layout::Board) -> BTreeMap<String, Package> {
    board
        .footprints
        .values()
        .map(|f| (f.reference.clone(), f.package.clone()))
        .collect()
}

/// Turns every `PartRef::Entity` of `design` into a `part` declaration (`PartRef::Part`).
///
/// - A part's pins are its symbol's pins, every unit's, each on the pad of its number. A pin
///   keeps its symbol name (`K`, `A`, `VIN`) when that name is unique in the part and can't be
///   read as another pin's number, so the schematic draws it by name (a diode's cathode on the
///   right); otherwise it is named by its number. The schematic's connections name pins by
///   number, which a pin's pad resolves either way.
/// - Its package is the board's footprint for the component (or, for a component the board
///   leaves off, a footprint of the same name the board places), written to
///   `<footprint_dir>/<name>.kicad_mod` (returned as file name → text); otherwise the
///   symbol's footprint name stays as written and the report lists it.
/// - Parts are named by their part-number property, else `<symbol>-<value>` (with the
///   footprint when one symbol and value sit on two footprints).
pub(crate) fn declare_parts(
    design: &mut Design,
    pool: &Pool,
    packages: &BTreeMap<String, Package>,
    footprint_dir: &str,
    report: &mut Report,
) -> BTreeMap<String, String> {
    let mut files = BTreeMap::new();
    let mut parts: BTreeMap<String, PartRecord> = BTreeMap::new();
    for sheet in design.sheets.values_mut() {
        for c in &mut sheet.components {
            let PartRef::Entity { entity, package } = &c.part else {
                continue;
            };
            let Some(e) = pool.entity(entity) else {
                report.not_carried(format!(
                    "part {}: symbol {entity} has no library symbol in the schematic",
                    c.name
                ));
                continue;
            };
            let mut symbol_pins: Vec<(&str, &str, &str)> = Vec::new();
            for g in &e.gates {
                let Some(unit) = pool.units.get(&g.unit) else {
                    continue;
                };
                for p in &unit.pins {
                    if !symbol_pins.iter().any(|(number, _, _)| *number == p.name) {
                        let name = p.alternates.first().map(String::as_str).unwrap_or("");
                        symbol_pins.push((p.name.as_str(), name, p.kind.name()));
                    }
                }
            }
            let pins: Vec<PartPin> = symbol_pins
                .iter()
                .map(|(number, name, kind)| PartPin {
                    name: part_pin_name(number, name, &symbol_pins),
                    pads: vec![number.to_string()],
                    kind: kind.to_string(),
                })
                .collect();
            if e.gates.len() > 1 {
                report.approximated(
                    "symbols of several units are carried as one part with every unit's pins",
                );
            }
            let footprint = package.clone().unwrap_or_default();
            // The board's footprint for the component, else one the board places for another
            // component of the same footprint (a part the board leaves off): the same library
            // id, else the same footprint name in another library (a library id is
            // `library:footprint`, and the library's name is local to a project).
            let item = |id: &str| id.rsplit(':').next().unwrap_or(id).to_string();
            let placed = packages.get(&c.name).or_else(|| {
                (!footprint.is_empty())
                    .then(|| {
                        packages.values().find(|p| p.name == footprint).or_else(|| {
                            packages
                                .values()
                                .find(|p| item(&p.name) == item(&footprint))
                        })
                    })
                    .flatten()
            });
            let package_ref = match placed {
                Some(pkg) => {
                    let key = file_safe(&pkg.name);
                    files
                        .entry(format!("{footprint_dir}/{key}.kicad_mod"))
                        .or_insert_with(|| crate::kicad::footprint::write_mod(pkg));
                    format!("{footprint_dir}/{key}.kicad_mod")
                }
                None => {
                    report.not_carried(format!(
                        "footprint {} (footprints come from the board)",
                        if footprint.is_empty() {
                            "(none)"
                        } else {
                            &footprint
                        }
                    ));
                    footprint.clone()
                }
            };
            let value = c.properties.get("Value").cloned().unwrap_or_default();
            let fallback = if value.is_empty() {
                entity.clone()
            } else {
                format!("{entity}-{value}")
            };
            let mut name = property(&c.properties, MPN_KEYS)
                .map(str::to_owned)
                .unwrap_or_else(|| fallback.clone());
            if parts.get(&name).is_some_and(|p| p.package != package_ref) {
                name = format!(
                    "{name}-{}",
                    package_ref
                        .rsplit('/')
                        .next()
                        .unwrap_or(&package_ref)
                        .trim_end_matches(".kicad_mod")
                );
            }
            if name == fallback {
                report.approximated(
                    "parts without a part number are named from their symbol and value",
                );
            }
            let datasheet = property(&c.properties, &["Datasheet"])
                .filter(|d| *d != "~")
                .map(str::to_owned);
            parts.entry(name.clone()).or_insert_with(|| PartRecord {
                mpn: name.clone(),
                manufacturer: property(&c.properties, MAKER_KEYS)
                    .unwrap_or_default()
                    .to_owned(),
                description: String::new(),
                category: String::new(),
                prefix: e.prefix.clone(),
                package: package_ref.clone(),
                pins,
                // The component keeps its own properties.
                params: BTreeMap::new(),
                datasheet,
                spice: None,
                ..Default::default()
            });
            c.part = PartRef::Part(name);
        }
    }
    if !parts.is_empty() {
        report.approximated(
            "part symbols are drawn from their pins, not from the file's symbol graphics",
        );
    }
    report.count("parts", parts.len());
    design.parts.extend(parts);
    files
}

/// The part pin name for the symbol pin `number` named `name` (see [`declare_parts`]):
/// its name when it is a plain word (letters, digits, `_`, `+`, `-`), no other pin of the
/// part has it, and it is no other pin's number; otherwise its number.
fn part_pin_name(number: &str, name: &str, pins: &[(&str, &str, &str)]) -> String {
    let plain = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '+' | '-'));
    let unique = pins.iter().filter(|(_, other, _)| *other == name).count() == 1;
    let not_a_number = pins
        .iter()
        .all(|(other, _, _)| *other == number || *other != name);
    if plain && unique && not_a_number {
        name.to_string()
    } else {
        number.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An LED in series with a resistor, as KiCad's Device library draws them: the LED's
    /// cathode (pin 1, `K`) at the bottom of the symbol (library y is up), its anode (pin 2, `A`)
    /// at the top, toward the resistor and VCC.
    const BLINKY: &str = r#"(kicad_sch (version 20231120) (generator "eeschema") (uuid "b1a00000-0000-4000-8000-000000000000") (paper "A4")
 (lib_symbols
  (symbol "Device:R" (pin_numbers hide) (in_bom yes) (on_board yes)
   (property "Reference" "R" (at 0 0 0))
   (symbol "R_1_1"
    (pin passive line (at 0 3.81 270) (length 1.27) (name "~") (number "1"))
    (pin passive line (at 0 -3.81 90) (length 1.27) (name "~") (number "2"))))
  (symbol "Device:LED" (pin_numbers hide) (in_bom yes) (on_board yes)
   (property "Reference" "D" (at 0 0 0))
   (symbol "LED_1_1"
    (pin passive line (at 0 -3.81 90) (length 2.54) (name "K") (number "1"))
    (pin passive line (at 0 3.81 270) (length 2.54) (name "A") (number "2")))))
 (symbol (lib_id "Device:R") (at 70 55 0) (unit 1) (in_bom yes) (on_board yes) (uuid "b1a00000-0000-4000-8000-000000000002")
  (property "Reference" "R1" (at 0 0 0)) (property "Value" "1k" (at 0 0 0)))
 (symbol (lib_id "Device:LED") (at 70 70 0) (unit 1) (in_bom yes) (on_board yes) (uuid "b1a00000-0000-4000-8000-000000000003")
  (property "Reference" "D1" (at 0 0 0)) (property "Value" "red" (at 0 0 0)))
 (wire (pts (xy 70 58.81) (xy 70 66.19)) (uuid "b1a00000-0000-4000-8000-000000002006"))
)"#;

    #[test]
    fn an_imported_led_keeps_its_pin_names_and_draws_its_cathode_after_its_anode() {
        let files: BTreeMap<String, String> =
            [("blinky.kicad_sch".to_string(), BLINKY.to_string())].into();
        let imp = crate::kicad::sch::read_hierarchy(&files, "blinky.kicad_sch").unwrap();
        let mut design = imp.design.clone();
        let mut report = Report::new(".kicad_sch");
        declare_parts(&mut design, &imp.pool, &BTreeMap::new(), "fp", &mut report);

        let led = design
            .parts
            .values()
            .find(|p| p.pins.iter().any(|pin| pin.name == "K"))
            .expect("the LED part names its pins K and A");
        let pads = |name: &str| {
            led.pins
                .iter()
                .find(|p| p.name == name)
                .map(|p| p.pads.clone())
        };
        assert_eq!(pads("K"), Some(vec!["1".to_string()]));
        assert_eq!(pads("A"), Some(vec!["2".to_string()]));
        // Unnamed pins (`~`) keep their numbers.
        let resistor = design
            .parts
            .values()
            .find(|p| p.pins.iter().any(|pin| pin.name == "1"));
        assert!(resistor.is_some(), "{:?}", design.parts.keys());

        // The schematic names no footprints; a generated two-pad package stands in, so the
        // parts compile as the runtime compiles them (the built-in library plus the design's).
        for part in design.parts.values_mut() {
            part.package = "R0402".into();
        }
        let declared = crate::library::catalog::Declared {
            footprints: Some(&design.footprints),
            symbols: Some(&design.symbols),
        };
        let pool = crate::library::catalog::pool_in(
            crate::fixture::standard_pool(),
            &design.parts,
            declared,
            &|_| None,
        )
        .unwrap();
        let nl = crate::elab::elaborate(&design, &pool, &Default::default(), Some(&imp.lock));
        assert!(nl.diagnostics.is_empty(), "{:#?}", nl.diagnostics);
        // The schematic's connections name pins by number; pad 2 still reaches the anode.
        let net = |designator: &str, pin: &str| nl.net_of(designator, pin).map(|n| n.name.clone());
        assert!(net("D1", "A").is_some());
        assert_eq!(net("D1", "A"), net("R1", "2"));

        let drawn = crate::schematic::layout(&nl);
        let d1 = drawn
            .sheets
            .iter()
            .flat_map(|s| s.symbols.iter())
            .find(|s| s.designator == "D1")
            .expect("D1 is drawn");
        assert_eq!(d1.art, "diode");
        let pin = |name: &str| d1.pins.iter().find(|p| p.name == name).expect(name);
        let (k, a) = (pin("K"), pin("A"));
        assert_eq!((k.number.as_str(), a.number.as_str()), ("1", "2"));
        // The anode on the left, the cathode on the right, as the diode art draws its bar.
        assert_eq!((a.side.as_str(), k.side.as_str()), ("left", "right"));
        assert!(
            a.x_mm < k.x_mm,
            "anode at {} mm, cathode at {} mm",
            a.x_mm,
            k.x_mm
        );
    }
}
