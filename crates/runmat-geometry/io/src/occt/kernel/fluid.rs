//! The fluid volume on OCCT: [`KernelOp::FluidVolume`](runmat_geometry_kernel::op::KernelOp)
//! lowered to one kernel instruction (op 49, `exact_fluid_volume.cc`).
//!
//! The solids are kept (when asked) as they are, then the cavity is output as a new body that
//! holds no operand material. Its cap faces take a [`Role::FluidPort`] label per port name and
//! its faces on the solids the one [`Role::FluidWall`] label, so a part's regions select them
//! by name.

use super::{failed, gen, Lower, OcctKernel, OutputSpec};
use runmat_geometry_kernel::history::KernelTag;
use runmat_geometry_kernel::names::Role;
use runmat_geometry_kernel::op::KernelError;

impl OcctKernel {
    pub(super) fn lower_fluid_volume(
        &self,
        caps: u32,
        ports: &[String],
        seed: Option<[f64; 3]>,
        keep_solids: bool,
        l: &mut Lower<'_>,
    ) -> Result<(), KernelError> {
        let n = l.operands.len();
        let caps = caps as usize;
        if caps > n || n == caps {
            return Err(failed(
                "fluid volume: give the solids around the cavity as well as the caps",
            ));
        }
        if ports.len() != caps {
            return Err(failed("fluid volume: give one port name per cap"));
        }
        let solids = n - caps;
        for i in 0..solids {
            if l.operands[i].sheet {
                return Err(failed(
                    "fluid volume: a body in `bodies` is a surface; list surfaces under `caps`",
                ));
            }
        }
        for (k, port) in ports.iter().enumerate() {
            if !l.operands[solids + k].sheet {
                return Err(failed(format!(
                    "fluid volume: cap `{port}` is a solid; a cap is a surface (surface.planar or surface.fill)"
                )));
            }
        }
        if keep_solids {
            l.keep_operands(0..solids)?;
        }
        let mut ints = vec![solids as i64];
        for i in 0..solids as u32 {
            ints.push(l.operand(i)?);
        }
        ints.push(caps as i64);
        for k in 0..caps as u32 {
            ints.push(l.operand(solids as u32 + k)?);
        }
        ints.push(l.label(gen(Role::FluidWall, KernelTag::None, None)));
        for port in ports {
            ints.push(l.label(gen(
                Role::FluidPort,
                KernelTag::Key { key: port.clone() },
                None,
            )));
        }
        let reals = match seed {
            Some([x, y, z]) => vec![1.0, x, y, z],
            None => vec![0.0, 0.0, 0.0, 0.0],
        };
        let r = l.push(49, ints, reals);
        if let Some(instr) = l.instrs.last_mut() {
            instr.strs = ports.to_vec();
        }
        l.output(
            r,
            false,
            OutputSpec {
                body: Some(gen(Role::Body, KernelTag::None, None)),
                material: Some(Vec::new()),
                ..Default::default()
            },
        );
        Ok(())
    }
}
