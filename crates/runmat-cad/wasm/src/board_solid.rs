//! A circuit board as an exact solid, so interference and clearance checks in an assembly
//! treat it as they treat a part: the outline (with its cut-outs and drilled holes) extruded to
//! the board's thickness, joined with each fitted component's body as a prism of its outline and height
//! (`runmat_circuit::board3d::board_solid`). Copper, mask and silkscreen are surface art and
//! add no volume.
//!
//! A board with regions or flex statements is several solids, each named: the board at its
//! local thickness in the pose asked for, every stiffener and tape, and every component
//! (`runmat_circuit::board3d::folded_solid`). They are left unjoined, so a check can say which
//! of them it found. The solids are in the board's 3D frame, in metres, z = 0 at the bottom face.

use crate::kernel::DesignKernel;
use crate::runtime::Files;
use runmat_cad::assembly::source::Aabb;
use runmat_cad::ids::SketchEntityId;
use runmat_cad::model::datum::Frame;
use runmat_cad::regen::kernel::{
    BodyHandle, CanonicalProfile, Combine, KernelOp, ProfileSegment, SegmentKind, ToolOp, ToolShape,
};
use runmat_circuit::board3d::{BoardPiece, PieceFrame, PieceShape};

/// A board's exact bodies and the kernel that made them.
pub(crate) struct BoardBody {
    pub kernel: Box<dyn DesignKernel>,
    /// Each solid with its box (m) and its reference.
    pub solids: Vec<(BodyHandle, Aabb, String)>,
    /// Bodies the kernel could not make or join, with its message.
    pub problems: Vec<String>,
}

/// The shortest side a profile keeps, m. The kernel takes points nearer than 0.1 µm as one, and
/// a pour's filled outline has a few sides that short.
const SHORTEST: f64 = 2e-7;

/// A closed ring (mm) as one profile loop (m) of line segments. Points nearer to the one before
/// than [`SHORTEST`] are left out.
pub(crate) fn ring_loop(ring: &[(f64, f64)], name: &str) -> Vec<ProfileSegment> {
    let id = SketchEntityId::new(name);
    let near = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) < SHORTEST;
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(ring.len());
    for &(x, y) in ring {
        let p = [x * 1e-3, y * 1e-3];
        if pts.last().is_none_or(|q| !near(*q, p)) {
            pts.push(p);
        }
    }
    while pts.len() > 1 && near(pts[0], pts[pts.len() - 1]) {
        pts.pop();
    }
    (0..pts.len())
        .filter_map(|i| {
            let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
            (a != b).then(|| ProfileSegment {
                curve: id.clone(),
                kind: SegmentKind::Line,
                start: a,
                end: b,
            })
        })
        .collect()
}

/// A prism of `loops` from height `z0` to `z1` (m), combined with `operands` as `combine` says.
pub(crate) fn prism(
    kernel: &dyn DesignKernel,
    loops: Vec<Vec<ProfileSegment>>,
    z0: f64,
    z1: f64,
    combine: Combine,
    operands: &[&BodyHandle],
) -> Result<BodyHandle, String> {
    let frame = Frame {
        origin: [0.0, 0.0, z0],
        ..Frame::WORLD
    };
    let profile = CanonicalProfile {
        frame,
        loops,
        merge_collinear: false,
    };
    let op = KernelOp::Tool(ToolOp::new(
        ToolShape::prism(profile, 0.0, z1 - z0),
        combine,
    ));
    let out = kernel.execute(&op, operands).map_err(|e| e.to_string())?;
    out.bodies
        .into_iter()
        .next()
        .map(|b| b.handle)
        .ok_or_else(|| "the kernel made no body".into())
}

fn frame(f: &PieceFrame) -> Frame {
    Frame {
        origin: f.origin.map(|v| v * 1e-3),
        x: f.x,
        y: f.y,
        z: f.normal(),
    }
}

/// The box a piece of a board fills, m.
pub(crate) fn piece_box(piece: &BoardPiece) -> Aabb {
    let (min, max) = piece.bounds();
    Aabb {
        min: min.map(|v| v * 1e-3),
        max: max.map(|v| v * 1e-3),
    }
}

/// One piece of a board as a solid.
pub(crate) fn piece_body(
    kernel: &dyn DesignKernel,
    piece: &BoardPiece,
) -> Result<BodyHandle, String> {
    let profile = |f: &PieceFrame, rings: &[Vec<(f64, f64)>]| CanonicalProfile {
        frame: frame(f),
        loops: rings
            .iter()
            .enumerate()
            .map(|(i, r)| ring_loop(r, &format!("{}{i}", piece.reference)))
            .collect(),
        merge_collinear: false,
    };
    let shape = match &piece.shape {
        PieceShape::Prism {
            frame,
            loops,
            height,
        } => ToolShape::prism(profile(frame, loops), 0.0, height * 1e-3),
        PieceShape::Sector {
            frame,
            ring,
            point,
            axis,
            angle,
        } => ToolShape::Revolve {
            profile: profile(frame, std::slice::from_ref(ring)),
            axis_point: point.map(|v| v * 1e-3),
            // The kernel turns by a positive angle.
            axis_direction: axis.map(|v| v * angle.signum()),
            angle: angle.abs(),
        },
    };
    let op = KernelOp::Tool(ToolOp::new(shape, Combine::New));
    let out = kernel.execute(&op, &[]).map_err(|e| e.to_string())?;
    out.bodies
        .into_iter()
        .next()
        .map(|b| b.handle)
        .ok_or_else(|| "the kernel made no body".into())
}

/// The exact bodies of the board that `file` (a `.circuit` or its `.circuit.layout`) lays out,
/// in `pose` (empty for flat).
pub(crate) fn board_body(file: &str, files: &Files, pose: &str) -> Result<BoardBody, String> {
    let session = crate::board::compiled_board(file, files)?;
    if let Some(pieces) = session.folded_solid(pose) {
        let kernel = crate::kernel::make();
        let mut problems = Vec::new();
        let mut solids = Vec::new();
        for piece in pieces? {
            match piece_body(kernel.as_ref(), &piece) {
                Ok(body) => solids.push((body, piece_box(&piece), piece.reference)),
                Err(e) => problems.push(format!("{}: {e}", piece.reference)),
            }
        }
        return Ok(BoardBody {
            kernel,
            solids,
            problems,
        });
    }
    if !pose.is_empty() {
        return Err(format!("its board has no pose `{pose}`"));
    }
    let solid = session.board_solid().ok_or("no board")?;
    let kernel = crate::kernel::make();
    let outline: Vec<Vec<ProfileSegment>> = solid
        .outline
        .iter()
        .enumerate()
        .map(|(i, r)| ring_loop(r, &format!("outline{i}")))
        .collect();
    let mut loops = outline.clone();
    loops.extend(
        solid
            .holes
            .iter()
            .enumerate()
            .map(|(i, r)| ring_loop(r, &format!("hole{i}"))),
    );
    let thickness = solid.thickness * 1e-3;
    let mut problems = Vec::new();
    // Holes are inner loops of the one outline profile: a single extrusion, no boolean per hole.
    let mut body = match prism(kernel.as_ref(), loops, 0.0, thickness, Combine::New, &[]) {
        Ok(b) => b,
        Err(e) if !solid.holes.is_empty() => {
            problems.push(format!(
                "the board's {} drilled holes don't cut: {e}",
                solid.holes.len()
            ));
            prism(kernel.as_ref(), outline, 0.0, thickness, Combine::New, &[])
                .map_err(|e| format!("the board outline doesn't extrude: {e}"))?
        }
        Err(e) => return Err(format!("the board outline doesn't extrude: {e}")),
    };
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    let mut grow = |x: f64, y: f64, z: f64| {
        for (k, v) in [x, y, z].into_iter().enumerate() {
            min[k] = min[k].min(v);
            max[k] = max[k].max(v);
        }
    };
    for &(x, y) in &solid.outline[0] {
        grow(x * 1e-3, y * 1e-3, 0.0);
        grow(x * 1e-3, y * 1e-3, thickness);
    }
    for b in &solid.bodies {
        // From the board face it sits on, so the body joins the board as one solid.
        let (z0, z1) = if b.z0 >= solid.thickness {
            (thickness, b.z1 * 1e-3)
        } else {
            (b.z0 * 1e-3, 0.0)
        };
        match prism(
            kernel.as_ref(),
            vec![ring_loop(&b.ring, &b.reference)],
            z0,
            z1,
            Combine::Add,
            &[&body],
        ) {
            Ok(joined) => {
                body = joined;
                for &(x, y) in &b.ring {
                    grow(x * 1e-3, y * 1e-3, z0);
                    grow(x * 1e-3, y * 1e-3, z1);
                }
            }
            Err(e) => problems.push(format!("{}: {e}", b.reference)),
        }
    }
    Ok(BoardBody {
        kernel,
        solids: vec![(body, Aabb { min, max }, "board".into())],
        problems,
    })
}
