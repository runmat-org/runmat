//! Stack-ups: built-in materials and the layer stack, read and printed.

use super::*;
use runmat_language::ast::{self, Headed};

/* --- stackups ------------------------------------------------------------------------------ */

/// A built-in material by its written name.
pub(super) type Builtin = (&'static str, fn() -> Material);

pub(super) const MATERIALS: [Builtin; 9] = [
    ("copper", Material::copper),
    ("fr4", Material::fr4),
    ("polyimide", Material::polyimide),
    ("solder_mask", Material::solder_mask),
    ("acrylic_adhesive", Material::acrylic_adhesive),
    ("epoxy_adhesive", Material::epoxy_adhesive),
    ("psa", Material::psa),
    ("stainless_steel", Material::stainless_steel),
    ("air", Material::air),
];

pub(super) const MATERIAL_KEYS: [&str; 8] = [
    "dk",
    "df",
    "conductivity",
    "k_inplane",
    "k_through",
    "density",
    "cp",
    "cte_ppm",
];

pub(super) fn material_fields(m: &mut Material) -> [&mut f64; 8] {
    [
        &mut m.dk,
        &mut m.df,
        &mut m.conductivity,
        &mut m.k_inplane,
        &mut m.k_through,
        &mut m.density,
        &mut m.cp,
        &mut m.cte_ppm,
    ]
}

pub(super) fn read_material(v: &Val) -> Read<Material> {
    if let V::Word(w) = &v.v {
        return MATERIALS
            .iter()
            .find(|(n, _)| n == w)
            .map(|(_, f)| f())
            .ok_or_else(|| {
                diagnostic(
                    "circuit.board.stackup",
                    v.span,
                    format!(
                        "`{w}` is not a built-in material; write `{{ name = \"…\", dk = …, … }}`"
                    ),
                )
            });
    }
    let mut f = Fields::of(v, "material")?;
    let mut m = Material {
        name: text(f.need("name")?)?,
        source: None,
        ..Material::solder_mask()
    };
    for (key, field) in MATERIAL_KEYS.iter().zip(material_fields(&mut m)) {
        *field = num(f.need(key)?)?;
    }
    m.youngs_modulus = f.opt("youngs_modulus", num)?;
    m.poisson_ratio = f.opt("poisson_ratio", num)?;
    m.elongation = f.opt("elongation", num)?;
    m.loss = f.or("loss", Vec::new(), read_loss)?;
    m.source = f.opt("source", text)?;
    m.temperature = f.opt("temperature", temperatures)?;
    f.finish()?;
    Ok(m)
}

/// `loss = [{ hz = 1e9, dk = 3.4, df = 0.002 }, …]`, lowest frequency first.
fn read_loss(v: &Val) -> Read<Vec<LossPoint>> {
    let points = list(v)?
        .iter()
        .map(|p| {
            let mut f = Fields::of(p, "loss point")?;
            let point = LossPoint {
                hz: num(f.need("hz")?)?,
                dk: num(f.need("dk")?)?,
                df: num(f.need("df")?)?,
            };
            f.finish()?;
            Ok(point)
        })
        .collect::<Read<Vec<_>>>()?;
    let rising = points.windows(2).all(|w| w[0].hz < w[1].hz);
    if !rising || points.first().is_some_and(|p| p.hz <= 0.0) {
        return Err(diagnostic(
            "circuit.board.stackup",
            v.span,
            "loss points are in order of rising frequency, above 0 Hz",
        ));
    }
    Ok(points)
}

pub(super) fn material_text(m: &Material) -> String {
    if let Some((n, _)) = MATERIALS.iter().find(|(_, f)| f() == *m) {
        return (*n).to_owned();
    }
    let mut r = Rec::new();
    r.put("name", name_text(&m.name));
    let mut m = m.clone();
    for (key, field) in MATERIAL_KEYS.iter().zip(material_fields(&mut m)) {
        r.put(key, f64_text(*field));
    }
    for (key, v) in [
        ("youngs_modulus", m.youngs_modulus),
        ("poisson_ratio", m.poisson_ratio),
        ("elongation", m.elongation),
    ] {
        if let Some(v) = v {
            r.put(key, f64_text(v));
        }
    }
    if !m.loss.is_empty() {
        let points: Vec<String> = m
            .loss
            .iter()
            .map(|p| {
                let mut x = Rec::new();
                x.put("hz", f64_text(p.hz))
                    .put("dk", f64_text(p.dk))
                    .put("df", f64_text(p.df));
                x.text()
            })
            .collect();
        r.put("loss", format!("[{}]", points.join(", ")));
    }
    if let Some(source) = &m.source {
        r.put("source", runmat_language::json::quote(source));
    }
    if let Some(range) = m.temperature {
        r.put("temperature", temperatures_text(range));
    }
    r.text()
}

pub(super) fn read_stackup(b: &ast::BlockStatement, name: String) -> Read<Stackup> {
    let mut s = Stackup {
        name,
        layers: Vec::new(),
        finish: String::new(),
        flexible: false,
        lamination: Vec::new(),
    };
    for statement in b.block().map(|b| b.statements()).unwrap_or_default() {
        let Some(h) = head(&statement)? else {
            return Err(diagnostic(
                "circuit.board.stackup",
                statement.span(),
                "expected `layer`, `finish`, `flexible` or `lamination`",
            ));
        };
        match h.word.as_str() {
            words::FINISH if h.name.is_none() => s.finish = text(need_value(&h)?)?,
            words::FLEXIBLE if h.name.is_none() => s.flexible = boolean(need_value(&h)?)?,
            words::LAMINATION if h.name.is_none() => {
                s.lamination = list(need_value(&h)?)?
                    .iter()
                    .map(texts)
                    .collect::<Read<_>>()?;
            }
            words::LAYER => {
                let name = need_name(&h)?;
                let mut f = Fields::of(need_value(&h)?, "stackup layer")?;
                let kv = f.need("kind")?;
                let word = text(kv)?;
                let role = DielectricRole::WORDS.iter().find(|(_, w)| *w == word);
                let kind = match (word.as_str(), role) {
                    ("copper", _) => StackKind::Copper {
                        weight_oz: f.or("weight", 1.0, num)?,
                    },
                    (_, Some((role, _))) => StackKind::Dielectric { role: *role },
                    ("coverlay", _) => StackKind::Coverlay,
                    ("mask", _) => StackKind::SolderMask,
                    ("silk", _) => StackKind::Silkscreen,
                    ("paste", _) => StackKind::Paste,
                    (other, _) => {
                        let roles = DielectricRole::WORDS.map(|(_, w)| w).join(", ");
                        return Err(diagnostic(
                            "circuit.board.stackup",
                            kv.span,
                            format!("`{other}` is not a layer kind; expected copper, {roles}, coverlay, mask, silk or paste"),
                        ));
                    }
                };
                let tv = f.need("thickness")?;
                let thickness = len(tv)?;
                let mut layer =
                    StackLayer::new(&name, kind, thickness, read_material(f.need("material")?)?);
                layer.tolerance = f.or("tolerance", 0, len)?;
                if layer.is_copper() {
                    layer.foil = Foil {
                        process: f.opt("foil", read_foil)?,
                        plating: f.or("plating", 0, len)?,
                        grain: f.opt("grain", angle)?,
                        temper: f.opt("temper", text)?,
                    };
                }
                f.finish()?;
                let plating = layer.foil.plating;
                if thickness <= 0 || !(0..thickness).contains(&layer.tolerance) {
                    return Err(diagnostic(
                        "circuit.board.stackup",
                        tv.span,
                        format!("layer `{name}` needs a thickness above zero and above its tolerance"),
                    ));
                }
                if plating < 0 || (plating > 0 && plating >= thickness) {
                    return Err(diagnostic(
                        "circuit.board.stackup",
                        tv.span,
                        format!("layer `{name}`: `thickness` is the finished foil, plating included, so it is more than `plating`"),
                    ));
                }
                s.layers.push(layer);
            }
            other => {
                return Err(diagnostic(
                    "circuit.board.stackup",
                    h.span,
                    format!("`{other}` does not belong in a stackup; expected `layer`, `finish`, `flexible` or `lamination`"),
                ))
            }
        }
    }
    Ok(s)
}

fn read_foil(v: &Val) -> Read<FoilProcess> {
    let w = text(v)?;
    FoilProcess::WORDS
        .iter()
        .find(|(_, x)| *x == w)
        .map(|(p, _)| *p)
        .ok_or_else(|| {
            diagnostic(
                "circuit.board.stackup",
                v.span,
                format!("`{w}` is not a foil; expected rolled_annealed or electrodeposited"),
            )
        })
}

/// The fields of a stackup layer that print after its thickness and weight.
pub(super) fn layer_fields(r: &mut Rec, l: &StackLayer) {
    if l.tolerance != 0 {
        r.len("tolerance", l.tolerance);
    }
    if let Some(p) = l.foil.process {
        r.put("foil", p.word());
    }
    if l.foil.plating != 0 {
        r.len("plating", l.foil.plating);
    }
    if let Some(g) = l.foil.grain {
        r.put("grain", deg_text(g));
    }
    if let Some(t) = &l.foil.temper {
        r.put("temper", name_text(t));
    }
}
