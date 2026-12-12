//! The fluid volume: the cavity that solids enclose once caps close its openings, as a new solid
//! body. Its faces carry names a study selects: each cap's face is a port
//! (`feature.<name>.face.port(<port>)`) and the faces on the solids are the wetted walls
//! (`feature.<name>.face.wetted`).

use crate::model::datum::PointRef;
use crate::model::visit::{Params, Visit};
use crate::refs::Reference;
use serde::{Deserialize, Serialize};

/// `fluid_volume(bodies = […], caps = […], ports = […], seed = point(…))`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FluidVolume {
    /// The solids around the cavity.
    pub bodies: Vec<Reference>,
    /// The surfaces that close the cavity's openings (surface bodies), in port order.
    #[serde(default)]
    pub caps: Vec<Reference>,
    /// Each cap's port name, in step with `caps`. Left out, the ports are `port_A`, `port_B`,
    /// and so on in cap order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ports: Vec<String>,
    /// A point inside the cavity to keep, when the bodies enclose several.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<PointRef>,
    /// Keep the solids as bodies of the part (on by default); off, the part keeps only the
    /// fluid volume.
    #[serde(default = "yes", skip_serializing_if = "is_yes")]
    pub keep_bodies: bool,
}

fn yes() -> bool {
    true
}

fn is_yes(v: &bool) -> bool {
    *v
}

impl FluidVolume {
    /// The port name of cap `k`: its name in `ports`, else `port_A`, `port_B`, …, `port_Z`,
    /// `port_27`, ….
    pub fn port_name(&self, k: usize) -> String {
        if let Some(name) = self.ports.get(k) {
            return name.clone();
        }
        match u8::try_from(k).ok().filter(|k| *k < 26) {
            Some(k) => format!("port_{}", (b'A' + k) as char),
            None => format!("port_{}", k + 1),
        }
    }

    /// Every cap's port name, in cap order.
    pub fn port_names(&self) -> Vec<String> {
        (0..self.caps.len()).map(|k| self.port_name(k)).collect()
    }
}

impl Params for FluidVolume {
    fn visit<'a>(&'a self, v: &mut Visit<'a>) {
        v.references("bodies", &self.bodies);
        v.references("caps", &self.caps);
        if let Some(seed) = &self.seed {
            v.point("seed", seed);
        }
    }
    fn kind_name(&self) -> &'static str {
        "fluid_volume"
    }
    fn new_body(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ports_default_to_lettered_names_after_the_named_ones() {
        let f = FluidVolume {
            bodies: Vec::new(),
            caps: vec![
                Reference::feature_body("a"),
                Reference::feature_body("b"),
                Reference::feature_body("c"),
            ],
            ports: vec!["inlet".into()],
            seed: None,
            keep_bodies: true,
        };
        assert_eq!(f.port_names(), ["inlet", "port_B", "port_C"]);
        assert_eq!(f.port_name(26), "port_27");
    }
}
