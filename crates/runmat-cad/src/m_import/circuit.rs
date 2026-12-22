//! Schematic connectivity comes from the elaborator, including repeated pad
//! mappings and hierarchical instances. Layout files are outside this import.
use super::*;
use runmat_circuit::{
    elab, erc,
    ir::{Param, ParamValue, Tolerance},
    runtime,
};

fn param(p: &Param) -> Result<MValue, String> {
    match &p.value {
        ParamValue::Text(s) => Ok(MValue::Text(s.clone())),
        ParamValue::Bool(v) => Ok(MValue::Bool(*v)),
        ParamValue::Quantity { nominal, tol } => {
            let mut powers = [0; 8];
            powers[..7].copy_from_slice(&nominal.dim.0);
            let d = crate::units::Dimension::from(runmat_types::PhysicalDimension::new(powers));
            let unit = p
                .written
                .as_deref()
                .and_then(|s| s.split_once(char::is_whitespace))
                .and_then(|(_, s)| s.split('±').next())
                .map(str::trim)
                .unwrap_or_else(|| crate::value::si_symbol(d));
            let mut q = quantity(
                crate::value::kind_name(d),
                unit,
                MValue::Number(nominal.value),
            );
            if !matches!(tol, Tolerance::Exact) {
                let (lo, hi) = tol.bounds(nominal.value);
                q.push("minimum", MValue::Number(lo));
                q.push("maximum", MValue::Number(hi));
            }
            Ok(q)
        }
    }
}

fn model(
    files: &dyn ModuleFiles,
    path: &str,
    source: &str,
) -> Result<(runmat_circuit::ir::Design, runmat_circuit::library::Pool), String> {
    let mut deps = runtime::Files::new();
    let mut stack = vec![(path.to_owned(), source.to_owned())];
    while let Some((file, text)) = stack.pop() {
        for dep in runtime::dependencies(&file, &text) {
            if dep.ends_with('/')
                || dep.ends_with(".layout")
                || dep == path
                || deps.contains_key(&dep)
            {
                continue;
            }
            if let Some(t) = files.text(&dep) {
                if dep.ends_with(".module") || dep.ends_with(".circuit") {
                    stack.push((dep.clone(), t.clone()))
                }
                deps.insert(dep, t);
            }
        }
    }
    runtime::design_and_pool(path, source, &deps, &Default::default()).map_err(|ds| {
        ds.into_iter()
            .map(|d| format!("{}: {}", d.path, d.message))
            .collect::<Vec<_>>()
            .join("\n")
    })
}

pub(super) fn exports(
    files: &dyn ModuleFiles,
    path: &str,
    source: &str,
    set: &[(String, String)],
) -> Result<Vec<Export>, String> {
    let (mut d, pool) = model(files, path, source)?;
    for (name, value) in set {
        let p = d
            .params
            .get_mut(name)
            .ok_or_else(|| format!("{path}: no parameter {name}"))?;
        if value.contains(['\n', '\r', '{', '}', ';']) {
            return Err(format!("expected one literal for {name}"));
        }
        let probe = format!("circuit point {{\n param v = {value}\n sheet main {{}}\n}}");
        let mut next = runmat_circuit::syntax::parse_circuit("point.circuit", &probe)
            .design
            .and_then(|mut p| p.params.remove("v"))
            .ok_or_else(|| format!("{name}: invalid parameter {value}"))?;
        if next.call.is_some() {
            return Err(format!("{name}: expected a literal"));
        }
        match (&p.value, &mut next.value) {
            (
                ParamValue::Quantity { nominal, tol },
                ParamValue::Quantity {
                    nominal: n,
                    tol: nt,
                },
            ) if nominal.dim == n.dim && n.value.is_finite() => {
                let (lo, hi) = tol.bounds(nominal.value);
                if !matches!(tol, Tolerance::Exact) && !(lo..=hi).contains(&n.value) {
                    return Err(format!("{name} outside [{lo}, {hi}] SI"));
                }
                *nt = *tol;
            }
            (ParamValue::Text(_), ParamValue::Text(_))
            | (ParamValue::Bool(_), ParamValue::Bool(_)) => {}
            _ => {
                return Err(format!(
                    "{name}: incompatible quantity or parameter type: {value}"
                ))
            }
        }
        *p = next;
    }
    let mut out = Vec::new();
    for (name, p) in &d.params {
        let mut e = design::export(path, source, "param", name.clone(), param(p)?);
        e.kind = "input".into();
        out.push(e);
    }
    let netlist = elab::elaborate(&d, &pool, &Default::default(), None);
    let mut root = design::base(path, "design.Circuit", &out);
    let mut parts = Vec::new();
    let mut pins = Vec::new();
    let mut pads = Vec::new();
    for c in &netlist.components {
        let mut local = Vec::new();
        let mut physical = Vec::new();
        for pin in &c.pins {
            let key = if c.pins.iter().filter(|p| p.pin == pin.pin).count() > 1 {
                format!("{}.{}", pin.gate, pin.pin)
            } else {
                pin.pin.clone()
            };
            let net = pin
                .net
                .map(|i| netlist.nets[i].name.clone())
                .unwrap_or_default();
            let mut list = Vec::new();
            for (i, pad) in pin.pads.iter().enumerate() {
                list.push((format!("pad{}", i + 1), MValue::Text(pad.clone())));
                physical.push((
                    pad.clone(),
                    MValue::Object(
                        "design.Pad",
                        vec![
                            ("pin".into(), MValue::Text(key.clone())),
                            ("net".into(), MValue::Text(net.clone())),
                        ],
                    ),
                ));
            }
            local.push((
                key,
                MValue::Object(
                    "design.Pin",
                    vec![
                        ("gate".into(), MValue::Text(pin.gate.clone())),
                        ("kind".into(), MValue::Text(pin.kind.name().into())),
                        ("connected".into(), MValue::Bool(pin.net.is_some())),
                        ("net".into(), MValue::Text(net)),
                        ("pads".into(), MValue::Record(list)),
                    ],
                ),
            ));
        }
        let id = c.designator.clone();
        parts.push((
            id.clone(),
            MValue::Object(
                "design.Component",
                vec![
                    ("path".into(), MValue::Text(c.path.to_string())),
                    ("sheet".into(), MValue::Text(c.sheet.clone())),
                    ("fitted".into(), MValue::Bool(c.fitted())),
                    (
                        "parameters".into(),
                        MValue::Record(
                            c.params
                                .iter()
                                .map(|(k, p)| Ok((k.clone(), param(p)?)))
                                .collect::<Result<_, String>>()?,
                        ),
                    ),
                ],
            ),
        ));
        pins.push((id.clone(), MValue::Record(local)));
        pads.push((id, MValue::Record(physical)));
    }
    root.push("parts", MValue::Record(parts));
    root.push("pins", MValue::Record(pins));
    root.push("pads", MValue::Record(pads));
    root.push(
        "nets",
        MValue::Record(
            netlist
                .nets
                .iter()
                .map(|n| {
                    let members = n
                        .pins
                        .iter()
                        .enumerate()
                        .map(|(i, &(ci, pi))| {
                            let c = &netlist.components[ci];
                            (
                                format!("pin{}", i + 1),
                                MValue::Text(format!("{}.{}", c.designator, c.pins[pi].pin)),
                            )
                        })
                        .collect();
                    (
                        n.name.clone(),
                        MValue::Object(
                            "design.Net",
                            vec![
                                ("path".into(), MValue::Text(n.path.to_string())),
                                ("pins".into(), MValue::Record(members)),
                            ],
                        ),
                    )
                })
                .collect(),
        ),
    );
    let erc = erc::run(&netlist, &erc::ErcOptions::for_design(&d, &netlist));
    let findings = netlist.diagnostics.iter().chain(&erc);
    root.push(
        "ok",
        MValue::Bool(
            !findings
                .clone()
                .any(|f| f.severity == elab::Severity::Error),
        ),
    );
    root.push(
        "checks",
        MValue::Record(
            findings
                .enumerate()
                .map(|(i, f)| {
                    (
                        format!("check{}", i + 1),
                        MValue::Object(
                            "design.Finding",
                            vec![
                                ("code".into(), MValue::Text(f.code.clone())),
                                ("item".into(), MValue::Text(f.item.clone())),
                                ("message".into(), MValue::Text(f.message.clone())),
                                ("severity".into(), MValue::Text(format!("{:?}", f.severity))),
                            ],
                        ),
                    )
                })
                .collect(),
        ),
    );
    design::finish(path, source, "circuit", d.name, root, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn schematic_connections_and_parameter_dimensions() {
        let source="circuit sensor {\n param supply = 3.3 V\n sheet main {\n component U1 : \"LDO-3V3-SOT23\"\n component R1 : \"R0402-1K\"\n connect [net.OUT, U1.VOUT, R1.\"1\"]\n }\n}\n";
        let files = BTreeMap::from([("sensor.circuit".into(), source.to_string())]);
        let p = named(&files, "run.m", "sensor.circuit", "sensor").unwrap();
        let pins = p.field("pins").unwrap().field("U1").unwrap();
        assert_eq!(
            pins.field("VOUT").unwrap().field("net"),
            Some(&MValue::Text("OUT".into()))
        );
        assert_eq!(
            pins.field("NC").unwrap().field("connected"),
            Some(&MValue::Bool(false))
        );
        let point = |v: &str| run(&files, "sensor.circuit", &[("supply".into(), v.into())]);
        assert!(point("2 s").is_err());
        assert_eq!(
            point("5 V")
                .unwrap()
                .0
                .field("inputs")
                .unwrap()
                .field("supply")
                .unwrap()
                .field("si"),
            Some(&MValue::Number(5.))
        );
    }
    #[test]
    fn nested_multi_pad_pin_preserves_pad_order_and_net() {
        let source = r#"circuit test_board {
    part "SENSOR" = {
        package = "SOIC10"
        pins = [
            { name = VSS, pad = "3", type = power_in },
            { name = VSS, pad = "8", type = power_in },
            { name = VSS, pad = "9", type = power_in },
        ]
        nc = ["1", "2", "4", "5", "6", "7", "10"]
    }
    sheet sensor {
        component U1 : "SENSOR"
        net GND = { global = true, power_flag = true }
        connect [net.GND, U1.VSS]
    }
    sheet main {
        instance child = { sheet = sensor }
    }
}
"#;
        let files = BTreeMap::from([("test_board.circuit".into(), source.to_owned())]);
        let board = namespace(&files, "run.m", "test_board.circuit").unwrap();
        let MValue::Record(parts) = board.field("parts").unwrap() else {
            panic!()
        };
        let (name, part) = &parts[0];
        assert!(matches!(part.field("path"),Some(MValue::Text(path)) if path.contains("child")));
        let pin = board
            .field("pins")
            .unwrap()
            .field(name)
            .unwrap()
            .field("VSS")
            .unwrap();
        for (i, pad) in ["3", "8", "9"].iter().enumerate() {
            assert_eq!(
                pin.field("pads").unwrap().field(&format!("pad{}", i + 1)),
                Some(&MValue::Text((*pad).to_owned()))
            );
            assert_eq!(
                board
                    .field("pads")
                    .unwrap()
                    .field(name)
                    .unwrap()
                    .field(pad)
                    .unwrap()
                    .field("net"),
                pin.field("net")
            );
        }
    }
}
