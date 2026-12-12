// The fluid volume (cavity extraction) for K1.
//
// The solids' faces, the cap sheets and a box around the model are split against each other and
// built into closed cells (BOPAlgo_MakerVolume). A cell inside a solid is material; a cell with a
// face on the box is the space outside the model. Every other cell is a cavity: space the solids
// and caps enclose. The fluid volume is the one cavity, or the cavity holding the seed point.
// Its faces on cap k are labelled with port k's label; its faces on the solids take the wall
// label. Coincident cap and wall faces count as the cap.
//
// Before the cells are built each cap is checked: its free edges must lie on the solids' walls
// (else it closes no opening) and no part of it may lie inside a solid's material. When the
// space behind the caps reaches the box (a leak), the flat faces' holes that open to the outside
// are patched for a second build, and the patches that bound the recovered cavity are reported
// as the uncapped openings.
//
// Every failure says what was found and where, in millimetres; the regeneration reports it as
// the feature's error.

#include "runmat-geometry-io/src/occt/kernel_ffi.rs.h"
#include "exact_kernel.hxx"

#include <BOPAlgo_MakerVolume.hxx>
#include <BOPTools_AlgoTools3D.hxx>
#include <BRepAdaptor_Curve.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepAlgoAPI_Common.hxx>
#include <BRepAlgoAPI_Splitter.hxx>
#include <BRepBndLib.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepBuilderAPI_MakeVertex.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepClass3d_SolidClassifier.hxx>
#include <BRepExtrema_DistShapeShape.hxx>
#include <BRepGProp.hxx>
#include <BRepLProp_SLProps.hxx>
#include <BRepPrimAPI_MakeBox.hxx>
#include <BRepTools.hxx>
#include <BRep_Builder.hxx>
#include <BRep_Tool.hxx>
#include <Bnd_Box.hxx>
#include <GProp_GProps.hxx>
#include <GeomAbs_SurfaceType.hxx>
#include <IntCurvesFace_ShapeIntersector.hxx>
#include <IntTools_Context.hxx>
#include <gp_Lin.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopTools_IndexedDataMapOfShapeListOfShape.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopTools_ListOfShape.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Compound.hxx>
#include <TopoDS_Solid.hxx>
#include <TopoDS_Wire.hxx>
#include <gp_Pnt2d.hxx>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace runmat_geometry_io {
namespace occt_kernel {

namespace {

// A point in millimetres, `(x, y, z) mm`.
std::string at_mm(const gp_Pnt& p) {
  std::ostringstream m;
  m << std::fixed << std::setprecision(2) << "(" << p.X() * 1000.0 << ", " << p.Y() * 1000.0
    << ", " << p.Z() * 1000.0 << ") mm";
  return m.str();
}

std::string mm(double v) {
  std::ostringstream m;
  m << std::fixed << std::setprecision(2) << v * 1000.0 << " mm";
  return m.str();
}

std::string cap_name(const std::vector<std::string>& ports, std::size_t k) {
  return k < ports.size() ? "cap `" + ports[k] + "`" : "a cap";
}

double diagonal(const Bnd_Box& box) {
  return box.IsVoid() ? 0.0 : std::sqrt(box.SquareExtent());
}

TopAbs_State state_in(const TopoDS_Shape& solid, const gp_Pnt& p, double tol) {
  BRepClass3d_SolidClassifier c(solid, p, tol);
  return c.State();
}

bool inside_any(const std::vector<TopoDS_Shape>& solids, const gp_Pnt& p, double tol) {
  for (const TopoDS_Shape& s : solids)
    if (state_in(s, p, tol) == TopAbs_IN) return true;
  return false;
}

// A point strictly inside `cell`, stepped in from one of its faces; false when none is found.
bool point_inside(const TopoDS_Shape& cell, double size, double tol,
                  const Handle(IntTools_Context) & ctx, gp_Pnt& out) {
  for (TopExp_Explorer ex(cell, TopAbs_FACE); ex.More(); ex.Next()) {
    const TopoDS_Face f = TopoDS::Face(ex.Current());
    if (f.Orientation() == TopAbs_INTERNAL || f.Orientation() == TopAbs_EXTERNAL) continue;
    gp_Pnt p;
    gp_Pnt2d uv;
    if (BOPTools_AlgoTools3D::PointInFace(f, p, uv, ctx) != 0) continue;
    BRepAdaptor_Surface s(f, Standard_False);
    BRepLProp_SLProps props(s, uv.X(), uv.Y(), 1, 1e-9);
    if (!props.IsNormalDefined()) continue;
    gp_Dir n = props.Normal();
    if (f.Orientation() == TopAbs_REVERSED) n.Reverse();
    // `n` points out of the cell; step against it.
    double d = std::max(size * 1e-3, tol * 10.0);
    for (int k = 0; k < 10; ++k, d *= 0.3) {
      const gp_Pnt q(p.XYZ() - n.XYZ() * d);
      if (state_in(cell, q, tol) == TopAbs_IN) {
        out = q;
        return true;
      }
    }
  }
  return false;
}

double volume_of(const TopoDS_Shape& s) {
  GProp_GProps p;
  BRepGProp::VolumeProperties(s, p);
  return std::abs(p.Mass());
}

gp_Pnt centre_of(const TopoDS_Shape& s) {
  GProp_GProps p;
  BRepGProp::VolumeProperties(s, p);
  return p.CentreOfMass();
}

// Faces of `arg` and their images in the build, recorded under `owner` in `into`.
void record_images(BOPAlgo_MakerVolume& mv, const TopoDS_Shape& arg, int owner,
                   NCollection_IndexedDataMap<TopoDS_Shape, int, TopTools_ShapeMapHasher>& into) {
  for (TopExp_Explorer ex(arg, TopAbs_FACE); ex.More(); ex.Next()) {
    const TopoDS_Shape& f = ex.Current();
    const TopTools_ListOfShape& mods = mv.Modified(f);
    if (mods.IsEmpty()) {
      if (!mv.IsDeleted(f) && !into.Contains(f)) into.Add(f, owner);
      continue;
    }
    for (const TopoDS_Shape& m : mods)
      if (!into.Contains(m)) into.Add(m, owner);
  }
}

// One build of the cells and what each cell is.
struct Cells {
  std::vector<TopoDS_Shape> cells;
  std::vector<bool> material;
  std::vector<bool> outside;  // a face on the box
  // Owner of each face image: -1 wall, -2 box, k >= 0 cap k, k <= -10 extra patch (-10 - k).
  NCollection_IndexedDataMap<TopoDS_Shape, int, TopTools_ShapeMapHasher> owner;
};

constexpr int kWall = -1;
constexpr int kBox = -2;
constexpr int kPatch0 = -10;

Cells build_cells(const std::vector<TopoDS_Shape>& solids, const std::vector<TopoDS_Shape>& caps,
                  const std::vector<TopoDS_Shape>& patches, const TopoDS_Shape& box, double size,
                  double tol, const Handle(IntTools_Context) & ctx) {
  BOPAlgo_MakerVolume mv;
  TopTools_ListOfShape args;
  for (const TopoDS_Shape& s : solids) args.Append(s);
  for (const TopoDS_Shape& c : caps) args.Append(c);
  for (const TopoDS_Shape& p : patches) args.Append(p);
  args.Append(box);
  mv.SetArguments(args);
  mv.SetIntersect(Standard_True);
  mv.SetRunParallel(Standard_False);
  mv.SetNonDestructive(Standard_True);
  mv.SetAvoidInternalShapes(Standard_False);
  mv.SetFuzzyValue(tol);
  mv.Perform();
  if (mv.HasErrors())
    fail("fluid volume: the solids and caps could not be split into closed cells");
  Cells out;
  // Caps first: a cap face coincident with a wall counts as the cap.
  for (std::size_t k = 0; k < caps.size(); ++k) record_images(mv, caps[k], static_cast<int>(k), out.owner);
  for (std::size_t k = 0; k < patches.size(); ++k)
    record_images(mv, patches[k], kPatch0 - static_cast<int>(k), out.owner);
  for (const TopoDS_Shape& s : solids) record_images(mv, s, kWall, out.owner);
  record_images(mv, box, kBox, out.owner);
  for (TopExp_Explorer ex(mv.Shape(), TopAbs_SOLID); ex.More(); ex.Next()) {
    const TopoDS_Shape& cell = ex.Current();
    bool outside = false;
    for (TopExp_Explorer fx(cell, TopAbs_FACE); fx.More() && !outside; fx.Next()) {
      const int* o = out.owner.Seek(fx.Current());
      outside = o != nullptr && *o == kBox;
    }
    bool material = false;
    if (!outside) {
      gp_Pnt q;
      if (!point_inside(cell, size, tol, ctx, q))
        fail("fluid volume: a cell of the split has no interior point (it is too thin to classify)");
      material = inside_any(solids, q, tol);
    }
    out.cells.push_back(cell);
    out.material.push_back(material);
    out.outside.push_back(outside);
  }
  return out;
}

// The caps (by index) with a face on `cell`.
std::vector<int> caps_on(const Cells& c, const TopoDS_Shape& cell) {
  std::vector<int> caps;
  for (TopExp_Explorer fx(cell, TopAbs_FACE); fx.More(); fx.Next()) {
    const int* o = c.owner.Seek(fx.Current());
    if (o != nullptr && *o >= 0 && std::find(caps.begin(), caps.end(), *o) == caps.end())
      caps.push_back(*o);
  }
  std::sort(caps.begin(), caps.end());
  return caps;
}

// ---- the caps' checks

TopoDS_Compound faces_of(const std::vector<TopoDS_Shape>& solids) {
  BRep_Builder b;
  TopoDS_Compound c;
  b.MakeCompound(c);
  for (const TopoDS_Shape& s : solids)
    for (TopExp_Explorer ex(s, TopAbs_FACE); ex.More(); ex.Next()) b.Add(c, ex.Current());
  return c;
}

// Each free edge of the cap lies on the walls; no part of the cap lies in a solid's material.
void check_cap(const TopoDS_Shape& cap, const std::string& name,
               const std::vector<TopoDS_Shape>& solids, const TopoDS_Compound& walls, double size,
               double tol, const Handle(IntTools_Context) & ctx) {
  bool any_face = false;
  for (TopExp_Explorer ex(cap, TopAbs_FACE); ex.More(); ex.Next()) any_face = true;
  if (!any_face) fail("fluid volume: " + name + " has no faces; a cap is a surface body");
  for (TopExp_Explorer ex(cap, TopAbs_SOLID); ex.More(); ex.Next())
    fail("fluid volume: " + name + " is a solid; a cap is a surface (surface.planar or surface.fill)");
  const double gap = std::max(tol * 10.0, size * 1e-5);
  TopTools_IndexedDataMapOfShapeListOfShape edge_faces;
  TopExp::MapShapesAndUniqueAncestors(cap, TopAbs_EDGE, TopAbs_FACE, edge_faces);
  int free_edges = 0;
  for (int i = 1; i <= edge_faces.Extent(); ++i) {
    const TopoDS_Edge& e = TopoDS::Edge(edge_faces.FindKey(i));
    if (BRep_Tool::Degenerated(e) || edge_faces(i).Extent() != 1) continue;
    if (BRep_Tool::IsClosed(e, TopoDS::Face(edge_faces(i).First()))) continue;  // a seam
    ++free_edges;
    BRepAdaptor_Curve c(e);
    const double t0 = c.FirstParameter(), t1 = c.LastParameter();
    for (int k = 0; k <= 4; ++k) {
      const gp_Pnt p = c.Value(t0 + (t1 - t0) * k / 4.0);
      BRepExtrema_DistShapeShape d(BRepBuilderAPI_MakeVertex(p).Vertex(), walls);
      if (!d.IsDone()) fail("fluid volume: the distance from " + name + " to the walls failed");
      if (d.Value() > gap)
        fail("fluid volume: " + name + " does not close an opening: its edge near " + at_mm(p) +
             " is " + mm(d.Value()) +
             " from the nearest wall. A cap's boundary must lie on the walls around the opening.");
    }
  }
  if (free_edges == 0)
    fail("fluid volume: " + name + " is closed; a cap is an open surface across one opening");
  // Pieces of the cap split by the solids: none may lie inside material.
  BRepAlgoAPI_Splitter sp;
  TopTools_ListOfShape args, tools;
  args.Append(cap);
  for (const TopoDS_Shape& s : solids) tools.Append(s);
  sp.SetArguments(args);
  sp.SetTools(tools);
  sp.SetRunParallel(Standard_False);
  sp.SetNonDestructive(Standard_True);
  sp.SetFuzzyValue(tol);
  sp.Build();
  if (!sp.IsDone() || sp.HasErrors()) fail("fluid volume: " + name + " could not be split by the solids");
  for (TopExp_Explorer ex(sp.Shape(), TopAbs_FACE); ex.More(); ex.Next()) {
    gp_Pnt p;
    gp_Pnt2d uv;
    if (BOPTools_AlgoTools3D::PointInFace(TopoDS::Face(ex.Current()), p, uv, ctx) != 0) continue;
    if (inside_any(solids, p, tol))
      fail("fluid volume: " + name + " passes through a solid's material near " + at_mm(p) +
           ". Trim the cap to the opening it closes.");
  }
}

// ---- leaks

struct Mouth {
  TopoDS_Face patch;
  gp_Pnt centre;
  double across = 0.0;
};

// Holes in the solids' flat faces that open to the outside, each patched with a planar face. A
// hole opens to the outside when a ray from its centre along the face's outward normal meets no
// solid and no cap; a hole a cap covers at its mouth needs no patch.
std::vector<Mouth> open_mouths(const std::vector<TopoDS_Shape>& solids,
                               const std::vector<TopoDS_Shape>& caps, double tol) {
  BRep_Builder b;
  TopoDS_Compound blockers;
  b.MakeCompound(blockers);
  for (const TopoDS_Shape& s : solids) b.Add(blockers, s);
  for (const TopoDS_Shape& c : caps) b.Add(blockers, c);
  IntCurvesFace_ShapeIntersector rays;
  rays.Load(blockers, tol);
  std::vector<Mouth> out;
  for (const TopoDS_Shape& s : solids) {
    for (TopExp_Explorer fx(s, TopAbs_FACE); fx.More(); fx.Next()) {
      const TopoDS_Face f = TopoDS::Face(fx.Current());
      BRepAdaptor_Surface surf(f, Standard_False);
      if (surf.GetType() != GeomAbs_Plane) continue;
      gp_Dir n = surf.Plane().Axis().Direction();
      if (!surf.Plane().Direct()) n.Reverse();
      if (f.Orientation() == TopAbs_REVERSED) n.Reverse();
      const TopoDS_Wire outer = BRepTools::OuterWire(f);
      for (TopExp_Explorer wx(f, TopAbs_WIRE); wx.More(); wx.Next()) {
        const TopoDS_Wire w = TopoDS::Wire(wx.Current());
        if (w.IsSame(outer)) continue;
        GProp_GProps lp;
        BRepGProp::LinearProperties(w, lp);
        Mouth m;
        m.centre = lp.CentreOfMass();
        Bnd_Box wb;
        BRepBndLib::Add(w, wb);
        m.across = diagonal(wb) / std::sqrt(2.0);
        if (m.across <= tol * 10.0) continue;
        rays.Perform(gp_Lin(m.centre, n), tol * 10.0, 1e100);
        if (!rays.IsDone() || rays.NbPnt() > 0) continue;
        bool capped = false;
        for (const TopoDS_Shape& cap : caps) {
          BRepExtrema_DistShapeShape d(BRepBuilderAPI_MakeVertex(m.centre).Vertex(), cap);
          capped |= d.IsDone() && d.Value() <= std::max(tol * 10.0, 1e-3 * m.across);
        }
        if (capped) continue;
        for (int flip = 0; flip < 2 && m.patch.IsNull(); ++flip) {
          const TopoDS_Wire ww = flip ? TopoDS::Wire(w.Reversed()) : w;
          BRepBuilderAPI_MakeFace mk(ww, Standard_True);
          if (!mk.IsDone()) continue;
          GProp_GProps sp;
          BRepGProp::SurfaceProperties(mk.Face(), sp);
          if (sp.Mass() > 0.0) m.patch = mk.Face();
        }
        if (!m.patch.IsNull()) out.push_back(m);
      }
    }
  }
  return out;
}

// Fails with `lead` and the uncapped openings: the solids' outward holes are patched and the
// cells rebuilt; from the inner cell on the most caps, the walk through patched cells that hold
// no cap ends at the patches whose far side is the outside.
[[noreturn]] void report_leak(const std::vector<TopoDS_Shape>& solids,
                              const std::vector<TopoDS_Shape>& caps, const TopoDS_Shape& box,
                              double size, double tol, const Handle(IntTools_Context) & ctx,
                              const std::string& lead) {
  const std::vector<Mouth> mouths = open_mouths(solids, caps, tol);
  std::vector<std::size_t> open;
  if (!mouths.empty() && !caps.empty()) {
    std::vector<TopoDS_Shape> patches;
    for (const Mouth& m : mouths) patches.push_back(m.patch);
    const Cells c = build_cells(solids, caps, patches, box, size, tol, ctx);
    // The cells on each patch, and the patches on each cell.
    std::vector<std::vector<int>> patch_cells(patches.size());
    std::vector<std::vector<std::size_t>> cell_patches(c.cells.size());
    for (std::size_t i = 0; i < c.cells.size(); ++i) {
      for (TopExp_Explorer fx(c.cells[i], TopAbs_FACE); fx.More(); fx.Next()) {
        const int* o = c.owner.Seek(fx.Current());
        if (o == nullptr || *o > kPatch0) continue;
        const std::size_t k = static_cast<std::size_t>(kPatch0 - *o);
        auto& pc = patch_cells[k];
        if (std::find(pc.begin(), pc.end(), static_cast<int>(i)) == pc.end()) pc.push_back(static_cast<int>(i));
        auto& cp = cell_patches[i];
        if (std::find(cp.begin(), cp.end(), k) == cp.end()) cp.push_back(k);
      }
    }
    int best = -1;
    std::size_t best_caps = 0;
    double best_volume = 0.0;
    for (std::size_t i = 0; i < c.cells.size(); ++i) {
      if (c.material[i] || c.outside[i]) continue;
      const std::size_t n = caps_on(c, c.cells[i]).size();
      if (n == 0) continue;
      const double v = volume_of(c.cells[i]);
      if (n > best_caps || (n == best_caps && v > best_volume)) {
        best = static_cast<int>(i);
        best_caps = n;
        best_volume = v;
      }
    }
    std::vector<int> queue;
    std::vector<bool> seen(c.cells.size(), false);
    if (best >= 0) {
      queue.push_back(best);
      seen[best] = true;
    }
    while (!queue.empty()) {
      const int cur = queue.back();
      queue.pop_back();
      for (std::size_t k : cell_patches[cur]) {
        for (int j : patch_cells[k]) {
          if (j == cur) continue;
          if (c.outside[j]) {
            if (std::find(open.begin(), open.end(), k) == open.end()) open.push_back(k);
          } else if (!c.material[j] && !seen[j] && caps_on(c, c.cells[j]).empty()) {
            seen[j] = true;
            queue.push_back(j);
          }
        }
      }
    }
  }
  std::sort(open.begin(), open.end());
  std::ostringstream m;
  m << "fluid volume leaks: " << lead;
  if (open.empty()) {
    m << " No uncapped hole was found on the bodies' flat faces: look for a gap between bodies "
         "or an opening on a curved face, and close it with a cap.";
  } else {
    m << (open.size() == 1 ? " Uncapped opening: " : " Uncapped openings: ");
    for (std::size_t i = 0; i < open.size(); ++i) {
      const Mouth& mo = mouths[open[i]];
      m << (i ? "; " : "") << "at " << at_mm(mo.centre) << ", about " << mm(mo.across)
        << " across";
    }
    m << ". Close each with a cap (surface.planar or surface.fill) and add it to `caps`.";
  }
  fail(m.str());
}

}  // namespace

// op 49 (lowered in kernel/fluid.rs): the cavity the solids and caps enclose; see the file comment.
Tracked fluid_volume(const std::vector<TopoDS_Shape>& solids, const std::vector<TopoDS_Shape>& caps,
                     const std::vector<std::string>& ports, std::uint32_t wall_label,
                     const std::vector<std::uint32_t>& port_labels, bool has_seed,
                     const gp_Pnt& seed) {
  if (solids.empty()) fail("fluid volume: give the solids around the cavity");
  Bnd_Box all;
  for (const TopoDS_Shape& s : solids) {
    bool solid = false;
    for (TopExp_Explorer ex(s, TopAbs_SOLID); ex.More(); ex.Next()) solid = true;
    if (!solid) fail("fluid volume: a body in `bodies` is not a solid; list surfaces under `caps`");
    BRepBndLib::Add(s, all);
  }
  for (const TopoDS_Shape& c : caps) BRepBndLib::Add(c, all);
  const double size = diagonal(all);
  if (size <= 0.0) fail("fluid volume: the bodies are empty");
  const double tol = std::max(1e-7, size * 1e-7);
  Handle(IntTools_Context) ctx = new IntTools_Context();

  const TopoDS_Compound walls = faces_of(solids);
  for (std::size_t k = 0; k < caps.size(); ++k)
    check_cap(caps[k], cap_name(ports, k), solids, walls, size, tol, ctx);

  double x0, y0, z0, x1, y1, z1;
  all.Get(x0, y0, z0, x1, y1, z1);
  const double grow = 0.1 * size + 1e-4;
  const TopoDS_Shape box =
      BRepPrimAPI_MakeBox(gp_Pnt(x0 - grow, y0 - grow, z0 - grow), gp_Pnt(x1 + grow, y1 + grow, z1 + grow))
          .Shape();
  const Cells c = build_cells(solids, caps, {}, box, size, tol, ctx);

  int chosen = -1;
  if (has_seed) {
    int holder = -1;
    for (std::size_t i = 0; i < c.cells.size() && holder < 0; ++i)
      if (state_in(c.cells[i], seed, tol) == TopAbs_IN) holder = static_cast<int>(i);
    if (holder < 0) {
      if (inside_any(solids, seed, tol))
        fail("fluid volume: the seed point " + at_mm(seed) +
             " lies inside a solid's material; place it inside the cavity");
      fail("fluid volume: the seed point " + at_mm(seed) +
           " lies outside the model or on a face; place it inside the cavity");
    }
    if (c.material[holder])
      fail("fluid volume: the seed point " + at_mm(seed) +
           " lies inside a solid's material; place it inside the cavity");
    if (c.outside[holder])
      report_leak(solids, caps, box, size, tol, ctx,
                  "the space around the seed point " + at_mm(seed) + " reaches outside the model.");
    chosen = holder;
  } else {
    std::vector<int> cavities;
    for (std::size_t i = 0; i < c.cells.size(); ++i)
      if (!c.material[i] && !c.outside[i]) cavities.push_back(static_cast<int>(i));
    if (cavities.empty()) {
      if (caps.empty())
        fail("fluid volume finds no cavity: the bodies enclose no space outside their material. "
             "Close the openings with caps (surface.planar or surface.fill) and list them in `caps`.");
      report_leak(solids, caps, box, size, tol, ctx,
                  "the space behind the caps reaches outside the model, so there is no closed cavity.");
    }
    if (cavities.size() > 1) {
      std::ostringstream m;
      m << "fluid volume finds " << cavities.size() << " separate cavities, centred near ";
      for (std::size_t i = 0; i < cavities.size(); ++i)
        m << (i ? (i + 1 == cavities.size() ? " and " : ", ") : "") << at_mm(centre_of(c.cells[cavities[i]]));
      m << ". Give `seed`, a point inside the one to keep.";
      fail(m.str());
    }
    chosen = cavities[0];
  }

  const TopoDS_Shape& cell = c.cells[chosen];
  // Every cap bounds the cavity, and none lies inside it.
  for (std::size_t k = 0; k < caps.size(); ++k) {
    bool on = false;
    for (TopExp_Explorer fx(cell, TopAbs_FACE); fx.More(); fx.Next()) {
      const int* o = c.owner.Seek(fx.Current());
      if (o == nullptr || *o != static_cast<int>(k)) continue;
      on = true;
      if (fx.Current().Orientation() == TopAbs_INTERNAL || fx.Current().Orientation() == TopAbs_EXTERNAL)
        fail("fluid volume: " + cap_name(ports, k) +
             " lies inside the cavity and separates nothing; remove it or move it to an opening");
    }
    if (!on)
      fail("fluid volume: " + cap_name(ports, k) +
           " does not bound the cavity; it closes another space. Remove it, or give `seed` in the "
           "cavity it closes");
  }

  Tracked out;
  TopoDS_Solid solid;
  int solids_in_cell = 0;
  for (TopExp_Explorer ex(cell, TopAbs_SOLID); ex.More(); ex.Next()) {
    solid = TopoDS::Solid(ex.Current());
    ++solids_in_cell;
  }
  if (solids_in_cell != 1) fail("fluid volume: the cavity is not one connected solid");
  out.shape = solid;
  for (TopExp_Explorer fx(solid, TopAbs_FACE); fx.More(); fx.Next()) {
    const TopoDS_Shape& f = fx.Current();
    const int* o = c.owner.Seek(f);
    if (o == nullptr || *o == kBox) incomplete("fluid volume: a cavity face has no source face");
    const std::uint32_t l = *o >= 0 ? port_labels.at(static_cast<std::size_t>(*o)) : wall_label;
    add_origins(out.faces, f, label(l));
  }

  // The result is valid, closed and clear of the solids.
  BRepCheck_Analyzer check(solid, Standard_True);
  if (!check.IsValid()) fail("fluid volume: the cavity solid is not valid");
  TopTools_IndexedDataMapOfShapeListOfShape edge_faces;
  TopExp::MapShapesAndUniqueAncestors(solid, TopAbs_EDGE, TopAbs_FACE, edge_faces);
  for (int i = 1; i <= edge_faces.Extent(); ++i) {
    const TopoDS_Edge& e = TopoDS::Edge(edge_faces.FindKey(i));
    if (BRep_Tool::Degenerated(e) || edge_faces(i).Extent() != 1) continue;
    if (BRep_Tool::IsClosed(e, TopoDS::Face(edge_faces(i).First()))) continue;
    BRepAdaptor_Curve cv(e);
    fail("fluid volume: the cavity has a free edge near " +
         at_mm(cv.Value(0.5 * (cv.FirstParameter() + cv.LastParameter()))) + "; it is not closed");
  }
  const double volume = volume_of(solid);
  if (volume <= 0.0) fail("fluid volume: the cavity has no volume");
  for (const TopoDS_Shape& s : solids) {
    BRepAlgoAPI_Common common(solid, s);
    if (!common.IsDone()) continue;
    const double overlap = volume_of(common.Shape());
    if (overlap > 1e-6 * volume)
      fail("fluid volume: the cavity overlaps a solid's material by " + std::to_string(overlap * 1e9) +
           " mm^3");
  }
  return out;
}

}  // namespace occt_kernel
}  // namespace runmat_geometry_io
