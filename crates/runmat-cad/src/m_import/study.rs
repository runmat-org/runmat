//! Compile the public interface without launching a solve from the editor.
use super::*;
use crate::value::InputDecl;
use runmat_language::{FeaDeclarationKind as Kind, FeaModuleItem, FeaStatementKind as St};

pub(super) fn study(
    path: &str,
    text: &str,
    set: &[(String, String)],
) -> Result<(Vec<Export>, String), String> {
    let module = runmat_language::parse_fea(text);
    if let Some(d) = module.diagnostics.first() {
        return Err(format!("{path}: {}", d.message));
    }
    let runnable: Vec<_> = module
        .items
        .iter()
        .filter_map(|item| match item {
            FeaModuleItem::Declaration(d) if matches!(d.kind, Kind::Study | Kind::Sweep) => Some(d),
            _ => None,
        })
        .collect();
    let [d] = runnable.as_slice() else {
        return Err(format!(
            "{path}: expected one runnable study, found {}",
            runnable.len()
        ));
    };
    if d.kind == Kind::Sweep {
        return Err(format!("{path}: import a study, not a sweep"));
    }
    let mut checks = Vec::new();
    let mut outputs = Vec::new();
    let mut inputs = Vec::new();
    let mut edits = Vec::new();
    for statement in &d.body.statements {
        let (name, kind, default, bounds) = match &statement.kind {
            St::Input {
                name,
                type_syntax,
                default,
            } => (
                &*name.text,
                text[type_syntax.span.start..type_syntax.span.end].trim(),
                default.as_ref(),
                Vec::new(),
            ),
            St::Block { header, body } => {
                let head = text[header.span.start..header.span.end].trim();
                if let Some(name) = head.strip_prefix("assessment ") {
                    checks.push((
                        name.trim().to_string(),
                        MValue::Object(
                            "design.Check",
                            vec![
                                ("status".into(), MValue::Pending("published verdict")),
                                (
                                    "summary_line".into(),
                                    MValue::Pending("optional display text"),
                                ),
                                ("output".into(), MValue::Pending("assessed output")),
                            ],
                        ),
                    ));
                    continue;
                }
                let Some((name, kind)) =
                    head.strip_prefix("input ").and_then(|s| s.split_once(':'))
                else {
                    continue;
                };
                let props: Vec<_> = body
                    .statements
                    .iter()
                    .filter_map(|s| match &s.kind {
                        St::Assignment { target, value, .. } => {
                            Some((target.segments.first()?.text.as_str(), value))
                        }
                        _ => None,
                    })
                    .collect();
                (
                    name.trim(),
                    kind.trim(),
                    props.iter().find(|(k, _)| *k == "default").map(|(_, v)| *v),
                    props,
                )
            }
            St::Output { name, .. } | St::OutputDefinition { name, .. } => {
                outputs.push((
                    name.text.clone(),
                    MValue::Object(
                        "design.Output",
                        vec![
                            ("name".into(), MValue::Text(name.text.clone())),
                            (
                                "expression".into(),
                                MValue::Text(text[statement.span.start..statement.span.end].into()),
                            ),
                            (
                                "value".into(),
                                MValue::Object(
                                    "design.Quantity",
                                    vec![
                                        (
                                            "si".into(),
                                            MValue::Pending("published scalar when assessed"),
                                        ),
                                        ("kind".into(), MValue::Pending("measurement kind")),
                                        ("unit".into(), MValue::Pending("measurement unit")),
                                        ("si_unit".into(), MValue::Pending("SI unit")),
                                    ],
                                ),
                            ),
                        ],
                    ),
                ));
                continue;
            }
            _ => continue,
        };
        let span = default
            .ok_or_else(|| format!("{path}: input {name} needs a default"))?
            .span;
        let mut literal = &text[span.start..span.end];
        if let Some((_, v)) = set.iter().find(|(key, _)| key == name) {
            literal = v;
            edits.push((span, v));
        }
        let parse = |s: &str| crate::run_inputs::literal(name, s).map_err(|e| e.to_string());
        let mut input = InputDecl::new(name, kind, parse(literal)?);
        for (key, b) in bounds {
            let slot = match key {
                "minimum" => &mut input.minimum,
                "maximum" => &mut input.maximum,
                _ => continue,
            };
            *slot = Some(parse(&text[b.span.start..b.span.end])?);
        }
        inputs.push(input);
    }
    for (key, _) in set {
        if !inputs.iter().any(|i| i.name.as_str() == key) {
            return Err(format!("{path}: no study input {key}"));
        }
    }
    let env = evaluator().evaluate_env(&inputs, &[], &BTreeMap::new());
    let mut out = Vec::new();
    for input in &inputs {
        out.push(design::export(
            path,
            text,
            "input",
            input.name.to_string(),
            design::input_value(input, &env)?,
        ));
    }
    let mut root = design::base(path, "design.Study", &out);
    root.push("checks", MValue::Record(checks));
    root.push("outputs", MValue::Record(outputs));
    root.push(
        "results",
        MValue::Pending("fea.run result after design_run"),
    );
    root.push(
        "ok",
        MValue::Pending("numerically acceptable after design_run"),
    );
    let mut changed = text.to_owned();
    for (span, v) in edits.into_iter().rev() {
        changed.replace_range(span.start..span.end, v)
    }
    Ok((
        design::finish(path, text, "study", d.name.text.clone(), root, out)?,
        changed,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn study_overrides_replace_only_the_selected_default() {
        let text="study beam {\n input width : length { default = 3 mm }\n output tip = analysis.bend.field.node.displacement\n assessment limit { value = output.tip }\n}\n";
        let (values, changed) =
            study("beam.fea", text, &[("width".into(), "4 mm".into())]).unwrap();
        assert_eq!(changed, text.replace("3 mm", "4 mm"));
        let root = values.last().unwrap().value.as_ref().unwrap();
        assert!(root.field("outputs").unwrap().field("tip").is_some());
        assert!(root.field("checks").unwrap().field("limit").is_some());
        assert!(study("beam.fea", text, &[("width".into(), "1 s".into())]).is_err());
        assert!(study("beam.fea", &format!("{text}study other {{}}"), &[]).is_err());
    }
}
