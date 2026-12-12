//! The fluid volume: the solids' bodies, then each cap's body in port order, lowered to
//! [`KernelOp::FluidVolume`]. The kernel finds the cavity and names its faces; the checks here
//! are the ones the definition alone decides (the port names, a body named twice).

use super::*;
use crate::model::fluid::FluidVolume;

/// Whether `name` can be a port name: a region name and a reference tag
/// (`feature.<name>.face.port(<port>)`).
pub(crate) fn is_port_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

impl<'a, 'b> Run<'a, 'b> {
    pub(super) fn fluid_volume(
        &mut self,
        i: usize,
        id: &FeatureId,
        f: &FluidVolume,
    ) -> Result<Compiled, Halt> {
        let invalid = |run: &mut Self, param: &str, message: String| {
            run.error(id, Some(param), DiagCode::RegenInvalid, message, Vec::new())
        };
        if f.bodies.is_empty() {
            return Err(invalid(
                self,
                "bodies",
                "a fluid volume needs the solids around the cavity in `bodies`".into(),
            ));
        }
        if f.ports.len() > f.caps.len() {
            return Err(invalid(
                self,
                "ports",
                format!(
                    "{} port names for {} caps: give one name per cap",
                    f.ports.len(),
                    f.caps.len()
                ),
            ));
        }
        let ports = f.port_names();
        for (k, port) in ports.iter().enumerate() {
            if !is_port_name(port) {
                return Err(invalid(
                    self,
                    "ports",
                    format!("`{port}` isn't a port name: use letters, digits and `_`, starting with a letter"),
                ));
            }
            if ports[..k].contains(port) {
                return Err(invalid(
                    self,
                    "ports",
                    format!("two caps share the port name `{port}`"),
                ));
            }
        }
        let set = self.list(i, id, "bodies", &f.bodies, Some(TopoKind::Body))?;
        let mut operands = Self::bodies_of(&set);
        let solids = operands.len();
        for (k, cap) in f.caps.iter().enumerate() {
            let param = format!("caps[{k}]");
            let res = self.single(i, id, &param, cap, Some(TopoKind::Body))?;
            let body = res.entities().iter().next().expect("one").body as usize;
            if operands[..solids].contains(&body) {
                return Err(invalid(
                    self,
                    &param,
                    format!("cap `{}` is also in `bodies`; a body is a solid around the cavity or a cap, not both", ports[k]),
                ));
            }
            if operands[solids..].contains(&body) {
                return Err(invalid(
                    self,
                    &param,
                    format!("cap `{}` names a cap body already listed", ports[k]),
                ));
            }
            operands.push(body);
        }
        let seed = match &f.seed {
            Some(p) => Some(self.point(i, id, "seed", p)?),
            None => None,
        };
        Ok(op(
            KernelOp::FluidVolume {
                caps: f.caps.len() as u32,
                ports,
                seed,
                keep_solids: f.keep_bodies,
            },
            operands,
            NamingContext::simple(id, Vec::new()),
        ))
    }
}
