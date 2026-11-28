// Delete faces, healed, for K1 (direct.delete_faces with heal).
//
// The picked faces are removed and their neighbours extended to close the body
// (BRepAlgoAPI_Defeaturing). A curved surface split into several faces counts as one: a hole
// whose wall is two half cylinders (as STEP files often write it, and as a cut through two arcs
// builds it) is removed whole when one of its faces is picked. Defeaturing can't lift a part of
// a curved surface alone, and when it can't remove a feature it returns the body with that face
// still in it. Then the opening the faces leave is capped instead: each closed loop of its rim
// takes a patch (a plane when the loop is flat, holes and all; else a surface meeting the
// neighbouring faces tangentially), and the patched shell is sewn back into a solid. A patch
// takes the name of the deleted face it borders.

#include "runmat-geometry-io/src/occt/kernel_ffi.rs.h"
#include "exact_kernel.hxx"

#include <BRepAdaptor_Surface.hxx>
#include <BRepAlgoAPI_Defeaturing.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepBuilderAPI_MakeSolid.hxx>
#include <BRepBuilderAPI_Sewing.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepClass_FaceClassifier.hxx>
#include <BRepGProp.hxx>
#include <BRepLib_FindSurface.hxx>
#include <BRepOffsetAPI_MakeFilling.hxx>
#include <BRepTools_ReShape.hxx>
#include <BRep_Tool.hxx>
#include <GProp_GProps.hxx>
#include <Geom_Curve.hxx>
#include <Geom_Plane.hxx>
#include <Geom_Surface.hxx>
#include <ShapeAnalysis_FreeBounds.hxx>
#include <ShapeFix_Solid.hxx>
#include <TopoDS_Compound.hxx>
#include <TopoDS_Iterator.hxx>
#include <TopoDS_Shell.hxx>
#include <TopoDS_Wire.hxx>
#include <gp_Pln.hxx>
#include <GeomAbs_SurfaceType.hxx>
#include <NCollection_List.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopTools_IndexedDataMapOfShapeListOfShape.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopoDS.hxx>
#include <gp_Ax1.hxx>
#include <gp_Cone.hxx>
#include <gp_Cylinder.hxx>
#include <gp_Lin.hxx>
#include <gp_Sphere.hxx>
#include <gp_Torus.hxx>

#include <algorithm>
#include <cmath>
#include <vector>

namespace runmat_geometry_io {
namespace occt_kernel {

namespace {

constexpr double kLength = 1e-6;  // model units (m): a micrometre
constexpr double kAngle = 1e-6;   // radians

bool same_axis(const gp_Ax1& a, const gp_Ax1& b) {
  if (!a.Direction().IsParallel(b.Direction(), kAngle)) return false;
  // b's location on a's line.
  return gp_Lin(a).Distance(b.Location()) < kLength;
}

// Whether two faces lie on one curved surface: the same cylinder, cone, sphere or torus.
// Planes and free-form surfaces are never merged: a split plane is two faces to the user too.
bool same_curved_surface(const TopoDS_Face& f, const TopoDS_Face& g) {
  BRepAdaptor_Surface a(f, Standard_False);
  BRepAdaptor_Surface b(g, Standard_False);
  if (a.GetType() != b.GetType()) return false;
  switch (a.GetType()) {
    case GeomAbs_Cylinder: {
      const gp_Cylinder p = a.Cylinder(), q = b.Cylinder();
      return std::abs(p.Radius() - q.Radius()) < kLength && same_axis(p.Axis(), q.Axis());
    }
    case GeomAbs_Cone: {
      const gp_Cone p = a.Cone(), q = b.Cone();
      return std::abs(p.SemiAngle() - q.SemiAngle()) < kAngle &&
             p.Apex().Distance(q.Apex()) < kLength && same_axis(p.Axis(), q.Axis());
    }
    case GeomAbs_Sphere: {
      const gp_Sphere p = a.Sphere(), q = b.Sphere();
      return std::abs(p.Radius() - q.Radius()) < kLength &&
             p.Location().Distance(q.Location()) < kLength;
    }
    case GeomAbs_Torus: {
      const gp_Torus p = a.Torus(), q = b.Torus();
      return std::abs(p.MajorRadius() - q.MajorRadius()) < kLength &&
             std::abs(p.MinorRadius() - q.MinorRadius()) < kLength &&
             p.Location().Distance(q.Location()) < kLength && same_axis(p.Axis(), q.Axis());
    }
    default:
      return false;
  }
}

// The picked faces, each joined by the faces next to it on the same curved surface.
std::vector<TopoDS_Face> whole_surfaces(const TopoDS_Shape& body, const std::vector<TopoDS_Face>& picked) {
  TopTools_IndexedDataMapOfShapeListOfShape faces_of_edge;
  TopExp::MapShapesAndAncestors(body, TopAbs_EDGE, TopAbs_FACE, faces_of_edge);
  TopTools_IndexedMapOfShape taken;
  std::vector<TopoDS_Face> out;
  std::vector<TopoDS_Face> queue;
  for (const TopoDS_Face& f : picked) {
    if (taken.Contains(f)) continue;
    taken.Add(f);
    out.push_back(f);
    queue.push_back(f);
  }
  while (!queue.empty()) {
    const TopoDS_Face f = queue.back();
    queue.pop_back();
    for (TopExp_Explorer e(f, TopAbs_EDGE); e.More(); e.Next()) {
      const int i = faces_of_edge.FindIndex(e.Current());
      if (i == 0) continue;
      for (NCollection_List<TopoDS_Shape>::Iterator it(faces_of_edge.FindFromIndex(i)); it.More(); it.Next()) {
        const TopoDS_Face g = TopoDS::Face(it.Value());
        if (taken.Contains(g) || !same_curved_surface(f, g)) continue;
        taken.Add(g);
        out.push_back(g);
        queue.push_back(g);
      }
    }
  }
  return out;
}


// The signed area of `wire` as a face on `pln` (negative: it runs clockwise about the normal).
double loop_area(const gp_Pln& pln, const TopoDS_Wire& wire) {
  BRepBuilderAPI_MakeFace mf(pln, wire, Standard_True);
  if (!mf.IsDone()) return 0.0;
  GProp_GProps g;
  BRepGProp::SurfaceProperties(mf.Face(), g);
  return g.Mass();
}

TopoDS_Wire wound(const gp_Pln& pln, const TopoDS_Wire& wire, bool outer) {
  return (loop_area(pln, wire) > 0) == outer ? wire : TopoDS::Wire(wire.Reversed());
}

// The opening `faces` leave in `src`, capped: the rest of the body and a patch per rim loop, sewn
// into a solid. Each patch carries the name of the deleted face it borders.
Tracked capped(const Tracked& src, const std::vector<TopoDS_Face>& faces) {
  Handle(BRepTools_ReShape) rs = new BRepTools_ReShape();
  for (const TopoDS_Face& f : faces) rs->Remove(f);
  const TopoDS_Shape open = rs->Apply(src.shape);
  TopTools_IndexedDataMapOfShapeListOfShape faces_of_edge;
  TopExp::MapShapesAndAncestors(src.shape, TopAbs_EDGE, TopAbs_FACE, faces_of_edge);
  TopTools_IndexedMapOfShape removed;
  for (const TopoDS_Face& f : faces) removed.Add(f);
  // The face across an edge of the rim that stays, and the deleted face on the other side.
  auto across = [&](const TopoDS_Shape& e, bool kept) -> TopoDS_Face {
    const int i = faces_of_edge.FindIndex(e);
    if (i == 0) return TopoDS_Face();
    for (NCollection_List<TopoDS_Shape>::Iterator it(faces_of_edge.FindFromIndex(i)); it.More(); it.Next())
      if (removed.Contains(it.Value()) != kept) return TopoDS::Face(it.Value());
    return TopoDS_Face();
  };
  ShapeAnalysis_FreeBounds bounds(open, Standard_False, Standard_False);
  struct Loop {
    TopoDS_Wire wire;
    bool flat = false;
    gp_Pln pln;
    double area = 0.0;
    bool used = false;
  };
  std::vector<Loop> loops;
  for (TopoDS_Iterator it(bounds.GetClosedWires()); it.More(); it.Next()) {
    Loop l;
    l.wire = TopoDS::Wire(it.Value());
    BRepLib_FindSurface fs(l.wire, 1e-7, Standard_True);
    if (fs.Found()) {
      l.flat = true;
      l.pln = Handle(Geom_Plane)::DownCast(fs.Surface())->Pln();
      l.area = std::abs(loop_area(l.pln, l.wire));
    }
    loops.push_back(l);
  }
  if (loops.empty()) fail("the faces leave no opening to cap");
  if (!bounds.GetOpenWires().IsNull() && TopoDS_Iterator(bounds.GetOpenWires()).More())
    fail("the faces leave an opening whose rim does not close; pick every face of the feature");
  std::vector<std::pair<TopoDS_Face, TopoDS_Face>> patches;  // (patch, deleted face it borders)
  auto bordered = [&](const TopoDS_Wire& w) {
    for (TopExp_Explorer e(w, TopAbs_EDGE); e.More(); e.Next()) {
      const TopoDS_Face f = across(e.Current(), false);
      if (!f.IsNull()) return f;
    }
    return faces.front();
  };
  // Flat loops, largest first: each takes the smaller loops on its plane inside it as holes.
  std::vector<std::size_t> order;
  for (std::size_t k = 0; k < loops.size(); ++k) order.push_back(k);
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return loops[a].area > loops[b].area; });
  for (std::size_t k : order) {
    Loop& outer = loops[k];
    if (!outer.flat || outer.used) continue;
    outer.used = true;
    BRepBuilderAPI_MakeFace mf(outer.pln, wound(outer.pln, outer.wire, true), Standard_True);
    if (!mf.IsDone()) fail("the opening could not be capped with a plane");
    const TopoDS_Face bare = mf.Face();
    for (std::size_t j : order) {
      Loop& hole = loops[j];
      if (hole.used || !hole.flat || !hole.pln.Axis().IsParallel(outer.pln.Axis(), 1e-9) ||
          outer.pln.Distance(hole.pln.Location()) > 1e-7)
        continue;
      TopExp_Explorer v(hole.wire, TopAbs_VERTEX);
      if (!v.More()) continue;
      BRepClass_FaceClassifier in(bare, BRep_Tool::Pnt(TopoDS::Vertex(v.Current())), 1e-7);
      if (in.State() != TopAbs_IN && in.State() != TopAbs_ON) continue;
      hole.used = true;
      mf.Add(wound(outer.pln, hole.wire, false));
    }
    patches.emplace_back(mf.Face(), bordered(outer.wire));
  }
  // A loop off any plane: a patch meeting the neighbouring faces tangentially.
  for (Loop& l : loops) {
    if (l.used) continue;
    BRepOffsetAPI_MakeFilling fill;
    for (TopExp_Explorer e(l.wire, TopAbs_EDGE); e.More(); e.Next()) {
      const TopoDS_Face next = across(e.Current(), true);
      if (next.IsNull()) fill.Add(TopoDS::Edge(e.Current()), GeomAbs_C0);
      else fill.Add(TopoDS::Edge(e.Current()), next, GeomAbs_G1);
    }
    fill.Build();
    if (!fill.IsDone()) fail("no patch fits the opening the faces leave");
    patches.emplace_back(TopoDS::Face(fill.Shape()), bordered(l.wire));
  }
  BRepBuilderAPI_Sewing sew(1e-6);
  for (TopExp_Explorer f(open, TopAbs_FACE); f.More(); f.Next()) sew.Add(f.Current());
  for (const auto& p : patches) sew.Add(p.first);
  sew.Perform();
  TopoDS_Shell shell;
  int shells = 0;
  for (TopExp_Explorer s(sew.SewedShape(), TopAbs_SHELL); s.More(); s.Next()) {
    shell = TopoDS::Shell(s.Current());
    ++shells;
  }
  if (shells != 1) fail("the capped faces do not close into one shell");
  BRepBuilderAPI_MakeSolid ms(shell);
  if (!ms.IsDone()) fail("the capped shell does not close into a solid");
  ShapeFix_Solid fix(ms.Solid());
  fix.Perform();
  Tracked out;
  out.shape = fix.Solid();
  if (!BRepCheck_Analyzer(out.shape).IsValid()) fail("the capped body is not valid");
  // Sewing rebuilds faces and edges round the merged ones without reporting all of them: each
  // entity of the result answers to the source entity on the same surface, curve or point.
  Handle(BRepTools_History) h = new BRepTools_History();
  TopTools_IndexedMapOfShape patched;
  std::vector<std::pair<TopoDS_Face, TopoDS_Face>> patch_images;
  for (const auto& p : patches) {
    patch_images.emplace_back(TopoDS::Face(sew.Modified(p.first)), p.second);
    patched.Add(p.second);
  }
  TopTools_IndexedMapOfShape src_faces, src_edges, src_vertices, out_faces, out_edges, out_vertices;
  TopExp::MapShapes(src.shape, TopAbs_FACE, src_faces);
  TopExp::MapShapes(src.shape, TopAbs_EDGE, src_edges);
  TopExp::MapShapes(src.shape, TopAbs_VERTEX, src_vertices);
  TopExp::MapShapes(out.shape, TopAbs_FACE, out_faces);
  TopExp::MapShapes(out.shape, TopAbs_EDGE, out_edges);
  TopExp::MapShapes(out.shape, TopAbs_VERTEX, out_vertices);
  for (int i = 1; i <= out_faces.Extent(); ++i) {
    const TopoDS_Face g = TopoDS::Face(out_faces(i));
    if (src_faces.Contains(g)) continue;
    const Handle(Geom_Surface) gs = BRep_Tool::Surface(g);
    bool found = false;
    for (const auto& p : patch_images)
      if (p.first.IsSame(g) || BRep_Tool::Surface(p.first) == gs) {
        h->AddModified(p.second, g);
        found = true;
      }
    for (int j = 1; !found && j <= src_faces.Extent(); ++j)
      if (!removed.Contains(src_faces(j)) && BRep_Tool::Surface(TopoDS::Face(src_faces(j))) == gs) {
        h->AddModified(src_faces(j), g);
        found = true;
      }
  }
  for (int i = 1; i <= out_edges.Extent(); ++i) {
    const TopoDS_Edge g = TopoDS::Edge(out_edges(i));
    if (src_edges.Contains(g) || BRep_Tool::Degenerated(g)) continue;
    double a = 0, b = 0;
    const Handle(Geom_Curve) gc = BRep_Tool::Curve(g, a, b);
    for (int j = 1; j <= src_edges.Extent(); ++j) {
      double c = 0, d = 0;
      if (!gc.IsNull() && BRep_Tool::Curve(TopoDS::Edge(src_edges(j)), c, d) == gc) {
        h->AddModified(src_edges(j), g);
        break;
      }
    }
  }
  for (int i = 1; i <= out_vertices.Extent(); ++i) {
    const TopoDS_Vertex g = TopoDS::Vertex(out_vertices(i));
    if (src_vertices.Contains(g)) continue;
    const gp_Pnt at = BRep_Tool::Pnt(g);
    for (int j = 1; j <= src_vertices.Extent(); ++j)
      if (BRep_Tool::Pnt(TopoDS::Vertex(src_vertices(j))).Distance(at) < 1e-7) {
        h->AddModified(src_vertices(j), g);
        break;
      }
  }
  for (const TopoDS_Face& f : faces)
    if (!patched.Contains(f)) h->Remove(f);
  propagate_history(src, h, out);
  return out;
}

}  // namespace

Tracked delete_faces_healed(const Tracked& src, const std::vector<TopoDS_Face>& picked) {
  BRepAlgoAPI_Defeaturing df;
  df.SetShape(src.shape);
  const std::vector<TopoDS_Face> faces = whole_surfaces(src.shape, picked);
  for (const TopoDS_Face& f : faces) df.AddFaceToRemove(f);
  df.SetRunParallel(Standard_False);
  df.SetToFillHistory(Standard_True);
  df.Build();
  // A feature defeaturing couldn't lift stays in the result, with or without a warning: the
  // opening is capped instead.
  bool lifted = df.IsDone() && !df.HasErrors();
  for (const TopoDS_Face& f : faces)
    if (lifted && !df.IsDeleted(f)) lifted = false;
  if (!lifted) return capped(src, faces);
  Tracked out;
  out.shape = df.Shape();
  propagate_history(src, df.History(), out);
  return out;
}

}  // namespace occt_kernel
}  // namespace runmat_geometry_io
