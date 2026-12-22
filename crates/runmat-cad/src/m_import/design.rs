//! The object tree is also the editor schema. Optional nodes describe results
//! supplied by a kernel, without inventing numeric defaults for them.
use super::*;
use crate::value::{kind_name, si_symbol, InputDecl, Quantity};

pub fn quantity(kind: &str, unit: &str, si: MValue) -> MValue {
    let canonical = Units
        .kind(&QuantityKindId::new(kind))
        .or_else(|| Units.unit(unit).map(|u| crate::units::dimension_of(&u)))
        .map(si_symbol)
        .filter(|symbol| !symbol.is_empty())
        .unwrap_or(unit);
    MValue::Object(
        "design.Quantity",
        vec![
            ("kind".into(), MValue::Text(kind.into())),
            ("unit".into(), MValue::Text(unit.into())),
            ("si".into(), si),
            ("si_unit".into(), MValue::Text(canonical.into())),
        ],
    )
}

fn scalar(q: &Quantity, kind: Option<&str>, expr: Option<&ValueExpr>) -> MValue {
    let unit = match expr {
        Some(ValueExpr::Quantity { unit, .. }) => unit,
        _ => si_symbol(q.dimension),
    };
    quantity(
        kind.unwrap_or_else(|| kind_name(q.dimension)),
        unit,
        MValue::Number(q.si),
    )
}

pub(super) fn input_value(input: &InputDecl, env: &ValueEnv) -> Result<MValue, String> {
    let name = input.name.as_str();
    let q = env.inputs.get(&input.name).ok_or_else(|| {
        env.failed
            .get(name)
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("no value for {name}"))
    })?;
    if !q.si.is_finite()
        || (matches!(input.kind.0.as_str(), "count" | "integer") && q.si.fract() != 0.)
    {
        return Err(format!("invalid {} for {name}", input.kind));
    }
    let mut result = scalar(q, Some(&input.kind.0), Some(&input.default));
    for (key, expr) in [("minimum", &input.minimum), ("maximum", &input.maximum)] {
        if let Some(expr) = expr {
            let bound = evaluator()
                .eval_expecting(expr, env, q.dimension)
                .map_err(|e| e.to_string())?;
            if !bound.dimension.is_compatible_with(q.dimension) || !bound.si.is_finite() {
                return Err(format!("invalid {key} for {name}"));
            }
            result.push(key, MValue::Number(bound.si));
        }
    }
    Ok(result)
}

fn material(m: &Material) -> Result<MValue, String> {
    fn property(
        m: &Material,
        group: Option<&str>,
        key: &str,
        v: &SharedValue,
    ) -> Result<MValue, String> {
        match v {
            SharedValue::Reference(words) => Ok(MValue::Text(words.join("."))),
            SharedValue::Text(t) => Ok(MValue::Text(t.clone())),
            SharedValue::Record(entries) => Ok(MValue::Record(
                entries
                    .iter()
                    .map(|(k, v)| Ok((k.clone(), property(m, Some(key), k, v)?)))
                    .collect::<Result<_, String>>()?,
            )),
            _ => {
                let unit = match v {
                    SharedValue::Quantity { unit, .. } => unit.as_str(),
                    _ => "",
                };
                Ok(quantity(key, unit, MValue::Number(m.quantity(group, key)?)))
            }
        }
    }
    Ok(MValue::Object(
        "design.Material",
        m.fields
            .iter()
            .map(|(k, v)| Ok((k.clone(), property(m, None, k, v)?)))
            .collect::<Result<_, String>>()?,
    ))
}

fn scope(files: &dyn ModuleFiles, path: &str, text: &str) -> crate::modules::ModuleScope {
    let mut sources = BTreeMap::from([(path.to_string(), text.to_string())]);
    let mut pending = vec![path.to_string()];
    while let Some(file) = pending.pop() {
        for dep in crate::modules::dependencies(&file, &sources[&file]) {
            if dep.ends_with('/') || sources.contains_key(&dep) {
                continue;
            }
            if let Some(source) = files.text(&dep) {
                if dep.ends_with(".module") {
                    pending.push(dep.clone())
                }
                sources.insert(dep, source);
            }
        }
    }
    crate::modules::ModuleScope::from_files(sources.iter().map(|(k, v)| (k.as_str(), v.as_str())))
}

pub(super) fn mechanical(
    files: &dyn ModuleFiles,
    path: &str,
    text: &str,
) -> Result<Vec<Export>, String> {
    let mut out = Vec::new();
    let scope = scope(files, path, text);
    let mut publishes = Vec::new();
    let mut outputs = Vec::new();
    let mut regions = Vec::new();
    let assembly = path.ends_with(".assembly");
    let (inputs, lets) = if assembly {
        let parsed = crate::syntax::parse_assembly_in(path, text, &scope);
        let d = parsed.document.ok_or_else(|| {
            parsed
                .diagnostics
                .first()
                .map(|d| d.message.clone())
                .unwrap_or_else(|| format!("invalid assembly {path}"))
        })?;
        for p in d.publishes {
            out.push(export(
                path,
                text,
                "publish",
                p.name.to_string(),
                reference(path, &p.name.to_string(), &p.target)?,
            ));
        }
        (d.inputs, d.lets)
    } else {
        let parsed = crate::syntax::grammar_parse_in::<crate::model::PartDocument>(
            &crate::syntax::PART,
            path,
            text,
            &scope,
        );
        let d = parsed.document.ok_or_else(|| {
            parsed
                .diagnostics
                .first()
                .map(|d| d.message.clone())
                .unwrap_or_else(|| format!("invalid part {path}"))
        })?;
        publishes = d.publishes;
        outputs = d.parts;
        regions = d.regions;
        (d.inputs, d.lets)
    };
    let env = evaluator().evaluate_env(&inputs, &lets, &BTreeMap::new());
    for i in inputs.iter().filter(|i| !i.private) {
        let name = i.name.to_string();
        let value = input_value(i, &env).map_err(|e| format!("{path}: input {name}: {e}"))?;
        out.push(export(path, text, "input", name, value));
    }
    for p in publishes {
        use crate::model::PublishTarget;
        let value = match p.target {
            PublishTarget::Value { input } => {
                let decl = inputs
                    .iter()
                    .find(|i| i.name == input)
                    .ok_or_else(|| format!("{}: missing input {input}", p.name))?;
                input_value(decl, &env)?
            }
            PublishTarget::Let { name } => {
                let q = env.lets.get(&name).ok_or_else(|| {
                    format!(
                        "{path}: cannot publish {name}: {:?}",
                        env.failed.get(name.as_str())
                    )
                })?;
                let decl = lets.iter().find(|l| l.name == name);
                scalar(
                    q,
                    decl.and_then(|l| l.kind.as_ref().map(|k| k.0.as_str())),
                    decl.map(|l| &l.value),
                )
            }
            target => reference(path, &p.name.to_string(), &target)?,
        };
        out.push(export(path, text, "publish", p.name.to_string(), value));
    }
    let dialect = Dialect::for_path(path).unwrap_or(Dialect::Part);
    let syntax = runmat_language::parse_source(dialect, text);
    let imports: Vec<UseItem> = syntax
        .file()
        .items()
        .into_iter()
        .filter_map(|i| match i {
            runmat_language::ast::Item::Import(i) => {
                Some(runmat_language::document::import_items(&i))
            }
            _ => None,
        })
        .flatten()
        .collect();
    let (materials, errors) = resolve::imported_materials(files, path, &imports);
    if let Some((_, e)) = errors.first() {
        return Err(format!("{path}: {e}"));
    }
    for (name, m) in materials {
        let at = files
            .text(&m.file)
            .and_then(|t| read_module(&t).declaration(&m.name).map(|d| d.name_span))
            .map(|s| (s.start, s.end));
        out.push(Export {
            name,
            at,
            file: m.file.clone(),
            kind: "material".into(),
            doc: m.doc.clone(),
            value: Ok(material(&m)?),
        });
    }
    let mut root = base(
        path,
        if assembly {
            "design.Assembly"
        } else {
            "design.Part"
        },
        &out,
    );
    root.push(
        "outputs",
        MValue::Record(
            outputs
                .into_iter()
                .map(|p| {
                    let name = p.name.to_string();
                    let mut body = reference(path, &name, &p.body)?;
                    body.push(
                        "volume",
                        quantity("volume", "m^3", MValue::Pending("solid volume")),
                    );
                    body.push(
                        "area",
                        quantity("area", "m^2", MValue::Pending("surface area")),
                    );
                    body.push(
                        "mass",
                        quantity("mass", "kg", MValue::Pending("mass if density is known")),
                    );
                    body.push("mass_issue", MValue::Pending("missing density reason"));
                    Ok((name, body))
                })
                .collect::<Result<_, String>>()?,
        ),
    );
    for (key, ty) in [
        ("ok", "logical"),
        ("available", "logical"),
        ("diagnostic_count", "integer"),
        ("diagnostics", "text"),
        ("units", "text"),
        ("mass_issue", "text"),
    ] {
        root.push(key, MValue::Pending(ty));
    }
    for (key, kind, unit) in [
        ("area", "area", "m^2"),
        ("volume", "volume", "m^3"),
        ("mass", "mass", "kg"),
        ("bbox", "length", "m"),
        ("cg", "length", "m"),
        ("inertia", "moment_of_inertia", "kg*m^2"),
    ] {
        root.push(
            key,
            quantity(kind, unit, MValue::Pending("optional SI result")),
        );
    }
    if assembly {
        root.push(
            "occurrences",
            MValue::Record(vec![
                ("name".into(), MValue::Pending("occurrence name")),
                (
                    "path".into(),
                    MValue::Pending("hierarchical occurrence path"),
                ),
                ("file".into(), MValue::Pending("definition file")),
                (
                    "local".into(),
                    MValue::Pending("4×4 transform to parent, translation in m"),
                ),
                (
                    "world".into(),
                    MValue::Pending("4×4 transform to root, translation in m"),
                ),
                ("bbox".into(), MValue::Pending("2×3 bounds in m")),
            ]),
        );
    } else {
        root.push(
            "region_areas",
            MValue::Record(
                regions
                    .into_iter()
                    .map(|r| {
                        (
                            r.name.to_string(),
                            quantity("area", "m^2", MValue::Pending("optional SI result")),
                        )
                    })
                    .collect(),
            ),
        );
    }
    let (kind, name) = crate::modules::scan(path, text)
        .declarations
        .into_iter()
        .next()
        .ok_or_else(|| format!("{path}: missing design declaration"))?;
    finish(path, text, &kind, name, root, out)
}

fn reference(path: &str, name: &str, target: &impl serde::Serialize) -> Result<MValue, String> {
    Ok(MValue::Object(
        "design.Reference",
        vec![
            ("path".into(), MValue::Text(path.into())),
            ("name".into(), MValue::Text(name.into())),
            (
                "target".into(),
                MValue::Text(serde_json::to_string(target).map_err(|e| e.to_string())?),
            ),
        ],
    ))
}

pub(super) fn export(path: &str, text: &str, word: &str, name: String, value: MValue) -> Export {
    Export {
        at: declared_at(text, if word == "publish" { "export" } else { word }, &name),
        name,
        kind: word.into(),
        file: path.into(),
        doc: None,
        value: Ok(value),
    }
}

pub(super) fn base(path: &str, class: &'static str, exports: &[Export]) -> MValue {
    let mut root = MValue::Object(class, vec![("path".into(), MValue::Text(path.into()))]);
    for (key, kind) in [
        ("inputs", "input"),
        ("materials", "material"),
        ("published", "publish"),
    ] {
        root.push(
            key,
            MValue::Record(
                exports
                    .iter()
                    .filter(|e| e.kind == kind)
                    .map(|e| {
                        (
                            e.name.clone(),
                            e.value
                                .as_ref()
                                .expect("design members are checked before grouping")
                                .clone(),
                        )
                    })
                    .collect(),
            ),
        );
    }
    root
}

pub(super) fn finish(
    path: &str,
    text: &str,
    kind: &str,
    name: String,
    root: MValue,
    mut out: Vec<Export>,
) -> Result<Vec<Export>, String> {
    // Direct imports prefer the declared design. Its groups retain every
    // member even when a publication and an input share a name.
    out.retain(|e| e.name != name);
    out.push(export(path, text, kind, name, root));
    Ok(out)
}

/// A run starts from the file, applies all arguments together, and evaluates
/// dependent bounds against the resulting inputs.
pub fn run(
    files: &dyn ModuleFiles,
    path: &str,
    set: &[(String, String)],
) -> Result<(MValue, String), String> {
    let text = files.text(path).ok_or_else(|| format!("missing {path}"))?;
    let mut seen = std::collections::BTreeSet::new();
    for (name, _) in set {
        if !seen.insert(name) {
            return Err(format!("duplicate input {name}"));
        }
    }
    if path.ends_with(".fea") {
        let (mut values, changed) = study::study(path, &text, set)?;
        return Ok((
            values
                .pop()
                .ok_or_else(|| format!("missing study {path}"))?
                .value?,
            changed,
        ));
    }
    if path.ends_with(".circuit") {
        let design = circuit::exports(files, path, &text, set)?
            .pop()
            .ok_or_else(|| format!("missing circuit {path}"))?
            .value?;
        return Ok((design, text));
    }
    let changed = match Dialect::for_path(path) {
        Some(Dialect::Part) => {
            let scope = scope(files, path, &text);
            let parsed = crate::syntax::grammar_parse_in::<crate::model::PartDocument>(
                &crate::syntax::PART,
                path,
                &text,
                &scope,
            );
            let mut doc = parsed
                .document
                .ok_or_else(|| format!("{path}: {:?}", parsed.diagnostics))?;
            for (name, v) in set {
                let decl = doc
                    .inputs
                    .iter_mut()
                    .find(|i| !i.private && i.name.as_str() == name)
                    .ok_or_else(|| format!("no public input {name}"))?;
                decl.default = crate::run_inputs::literal(name, v).map_err(|e| e.to_string())?;
                for c in &mut doc.configurations {
                    c.overrides.remove(&decl.name);
                }
            }
            crate::syntax::edit::diff_source_in(
                &crate::syntax::PART,
                path,
                &text,
                &doc,
                &parsed.uses,
                &[],
                &scope,
            )
            .map_err(|e| e.to_string())?
            .source
        }
        Some(Dialect::Assembly) => assembly_point(files, path, &text, set)?,
        _ => return Err(format!("cannot run {path}")),
    };
    let mut values = mechanical(&ProjectFiles(files), path, &changed)?;
    let root = values
        .pop()
        .ok_or_else(|| format!("missing design {path}"))?
        .value?;
    for (name, _) in set {
        if !name.contains('.') && root.field("inputs").and_then(|i| i.field(name)).is_none() {
            return Err(format!("{path}: no public input {name}"));
        }
    }
    Ok((root, changed))
}

fn assembly_point(
    files: &dyn ModuleFiles,
    path: &str,
    text: &str,
    set: &[(String, String)],
) -> Result<String, String> {
    use crate::assembly::model::ConfigurationSelection;
    use crate::syntax::{edit::diff_source_in, parse_assembly_in, ASSEMBLY};
    let scope = scope(files, path, text);
    let parsed = parse_assembly_in(path, text, &scope);
    let mut doc = parsed
        .document
        .ok_or_else(|| format!("{path}: {:?}", parsed.diagnostics))?;
    for (key, v) in set {
        let literal = crate::run_inputs::literal(key, v).map_err(|e| e.to_string())?;
        if let Some((instance, name)) = key.split_once('.') {
            let mut matches = doc.occurrences.iter_mut().filter(|o| o.name == instance);
            let occ = matches
                .next()
                .ok_or_else(|| format!("{path}: unknown instance {instance}"))?;
            if matches.next().is_some() {
                return Err(format!("{path}: ambiguous instance {instance}"));
            }
            let child = occ.source.definition.file.as_str();
            if name.contains('.') {
                return Err(format!("expected a direct input of {instance}"));
            }
            // Validate the child contract before selecting that occurrence.
            // Evaluate sibling overrides together for dependent bounds.
            let child_set = set
                .iter()
                .filter_map(|(k, v)| {
                    let (owner, input) = k.split_once('.')?;
                    (owner == instance && !input.contains('.'))
                        .then(|| (input.to_owned(), v.clone()))
                })
                .collect::<Vec<_>>();
            run(files, child, &child_set)?;
            let (base, mut values) = match std::mem::take(&mut occ.configuration) {
                ConfigurationSelection::Default => (None, BTreeMap::new()),
                ConfigurationSelection::Named { name } => (Some(name), BTreeMap::new()),
                ConfigurationSelection::Inputs { base, values } => (base, values),
                ConfigurationSelection::Switch { .. } => {
                    return Err(format!(
                        "{instance}: cannot override a switched configuration"
                    ))
                }
            };
            values.insert(crate::ids::InputName::new(name), literal);
            occ.configuration = ConfigurationSelection::Inputs { base, values };
        } else {
            let i = doc
                .inputs
                .iter_mut()
                .find(|i| !i.private && i.name.as_str() == key)
                .ok_or_else(|| format!("{path}: no public input {key}"))?;
            i.default = literal;
            for c in &mut doc.configurations {
                c.overrides.remove(&i.name);
            }
        }
    }
    diff_source_in(&ASSEMBLY, path, text, &doc, &parsed.uses, &[], &scope)
        .map(|e| e.source)
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fresh_bounded_part_points() {
        let source="part plate {\n input width : length = { default = 4 mm, minimum = 2 mm, maximum = 10 mm }\n private input secret : length = 1 mm\n let twice = input.width * 2\n export span = let(name = twice)\n}\n";
        let files = BTreeMap::from([("plate.part".into(), source.to_owned())]);
        let point = |name: &str, v: &str| {
            run(&files, "plate.part", &[(name.into(), v.into())]).map(|r| r.0)
        };
        for (literal, si) in [("3 mm", 0.006), ("0.8 cm", 0.016), ("3 mm", 0.006)] {
            let p = point("width", literal).unwrap();
            assert_eq!(
                p.field("published")
                    .unwrap()
                    .field("span")
                    .unwrap()
                    .field("si"),
                Some(&MValue::Number(si))
            );
            assert_eq!(
                p.field("inputs")
                    .unwrap()
                    .field("width")
                    .unwrap()
                    .field("minimum"),
                Some(&MValue::Number(0.002))
            );
        }
        for (name, v) in [
            ("width", "1 mm"),
            ("width", "11 mm"),
            ("width", "3 s"),
            ("secret", "3 mm"),
            ("bad", "4 mm"),
        ] {
            assert!(point(name, v).is_err(), "{name} = {v}");
        }
        assert_eq!(files["plate.part"], source);
    }
    #[test]
    fn assembly_points_isolate_occurrence_inputs() {
        let assembly="import { disc } from \"./disc.part\"\nassembly rack {\n input shift : length = 100 mm\n instance wheel : disc = { placement = offset(translation = [input.shift, 0 mm, 0 mm]) }\n}\n";
        let files = BTreeMap::from([
            ("rack.assembly".into(), assembly.to_owned()),
            (
                "disc.part".into(),
                "part disc {\n input h : length = 3 mm\n private input secret : length = 1 mm\n}\n"
                    .to_owned(),
            ),
        ]);
        let point = |key: &str, v: &str| run(&files, "rack.assembly", &[(key.into(), v.into())]);
        let (r, _) = point("shift", "25 mm").unwrap();
        assert_eq!(
            r.field("inputs")
                .unwrap()
                .field("shift")
                .unwrap()
                .field("si"),
            Some(&MValue::Number(0.025))
        );
        assert!(point("wheel.h", "5 mm").unwrap().1.contains("5 mm"));
        assert!(point("wheel.secret", "5 mm").is_err());
        assert!(point("wheel.h", "5 s").is_err());
        assert!(point("shift", "5 s").is_err());
        assert_eq!(files["rack.assembly"], assembly);
    }
}
