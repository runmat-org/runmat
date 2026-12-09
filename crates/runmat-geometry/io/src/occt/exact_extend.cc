// Extend a planar sheet across a curved boundary edge, for K1 (op 37, surface.extend).
//
// The natural extension of a plane is the plane itself: the strip is the region of the face's
// plane between the edge and the curve offset `dist` outward from it in that plane, so a disc's
// rim pushed out 5 mm makes the disc 5 mm larger in radius. A closed edge (a circle, a closed
// spline) grows a ring; an open edge a band closed by two straight ends square to the edge.
// The strip shares the edge with the face it extends, so the shell stays connected, and its
// new boundary edges are returned for the caller to label.

#include "runmat-geometry-io/src/occt/kernel_ffi.rs.h"
#include "exact_kernel.hxx"

#include <BRepAdaptor_Curve.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepBuilderAPI_MakeEdge.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepBuilderAPI_MakeVertex.hxx>
#include <BRepBuilderAPI_MakeWire.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepClass_FaceClassifier.hxx>
#include <BRepGProp.hxx>
#include <BRep_Tool.hxx>
#include <GProp_GProps.hxx>
#include <Geom_Curve.hxx>
#include <Geom_OffsetCurve.hxx>
#include <Geom_TrimmedCurve.hxx>
#include <TopExp.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Wire.hxx>
#include <gp_Pln.hxx>

#include <cmath>

namespace runmat_geometry_io {
namespace occt_kernel {

namespace {

// The signed area of a planar face made from `wire` on `pln` (negative: the wire runs clockwise
// about the plane's normal).
double signed_area(const gp_Pln& pln, const TopoDS_Wire& wire) {
  BRepBuilderAPI_MakeFace mf(pln, wire, Standard_True);
  if (!mf.IsDone()) fail("the extension strip could not be built");
  GProp_GProps g;
  BRepGProp::SurfaceProperties(mf.Face(), g);
  return g.Mass();
}

// `wire` running anticlockwise about `pln`'s normal when `outer`, clockwise when not (a hole).
TopoDS_Wire wound(const gp_Pln& pln, const TopoDS_Wire& wire, bool outer) {
  const double a = signed_area(pln, wire);
  return (a > 0) == outer ? wire : TopoDS::Wire(wire.Reversed());
}

}  // namespace

TopoDS_Face curved_extension_strip(const TopoDS_Face& face, const TopoDS_Edge& edge,
                                   const gp_Dir& normal, double dist,
                                   std::vector<TopoDS_Shape>& new_edges) {
  if (!(dist > 0)) fail("extend needs a positive distance");
  BRepAdaptor_Surface surf(face);
  if (surf.GetType() != GeomAbs_Plane) unsupported("extending edges of curved faces");
  const gp_Pln pln = surf.Plane();
  double f0 = 0, l0 = 0;
  Handle(Geom_Curve) c = BRep_Tool::Curve(edge, f0, l0);
  if (c.IsNull()) fail("the edge has no 3D curve to extend");
  Handle(Geom_TrimmedCurve) trimmed = new Geom_TrimmedCurve(c, f0, l0);
  // Geom_OffsetCurve moves each point along T x N: pick the sign that leaves the face.
  const double mid = 0.5 * (f0 + l0);
  gp_Pnt p;
  gp_Vec t;
  c->D1(mid, p, t);
  if (t.Magnitude() < 1e-12) fail("the edge has no direction at its middle");
  const gp_Vec side = t.Crossed(gp_Vec(normal)).Normalized();
  const double probe = std::min(dist, 1e-4);
  BRepClass_FaceClassifier inside(face, p.Translated(side * probe), 1e-7);
  const double sign = inside.State() == TopAbs_IN ? -1.0 : 1.0;
  Handle(Geom_OffsetCurve) offset = new Geom_OffsetCurve(trimmed, sign * dist, normal);

  const bool closed = BRep_Tool::IsClosed(edge) ||
                      c->Value(f0).Distance(c->Value(l0)) < BRep_Tool::Tolerance(edge);
  TopoDS_Face strip;
  if (closed) {
    BRepBuilderAPI_MakeEdge outer_edge(offset, offset->FirstParameter(), offset->LastParameter());
    if (!outer_edge.IsDone()) fail("the extension's outer edge could not be built");
    new_edges.push_back(outer_edge.Edge());
    const TopoDS_Wire outer = wound(pln, BRepBuilderAPI_MakeWire(outer_edge.Edge()).Wire(), true);
    const TopoDS_Wire inner = wound(pln, BRepBuilderAPI_MakeWire(edge).Wire(), false);
    // An edge offset outward encloses the face; inward (a hole's rim), it lies inside it and
    // swaps roles with the edge.
    const bool grows = std::abs(signed_area(pln, outer)) > std::abs(signed_area(pln, inner));
    BRepBuilderAPI_MakeFace mf(pln, grows ? outer : wound(pln, BRepBuilderAPI_MakeWire(edge).Wire(), true), Standard_True);
    if (!mf.IsDone()) fail("the extension ring could not be built");
    mf.Add(grows ? inner : wound(pln, BRepBuilderAPI_MakeWire(outer_edge.Edge()).Wire(), false));
    if (!mf.IsDone()) fail("the extension ring could not be built");
    strip = mf.Face();
  } else {
    TopoDS_Vertex va, vb;
    TopExp::Vertices(edge, va, vb);
    if (va.IsNull() || vb.IsNull()) fail("the edge has no end points");
    // The edge's vertices in its curve's direction.
    const gp_Pnt pf = c->Value(f0);
    if (BRep_Tool::Pnt(va).Distance(pf) > BRep_Tool::Pnt(vb).Distance(pf)) std::swap(va, vb);
    const TopoDS_Vertex oa = BRepBuilderAPI_MakeVertex(offset->Value(offset->FirstParameter()));
    const TopoDS_Vertex ob = BRepBuilderAPI_MakeVertex(offset->Value(offset->LastParameter()));
    BRepBuilderAPI_MakeEdge far_edge(offset, oa, ob);
    BRepBuilderAPI_MakeEdge end_a(va, oa), end_b(vb, ob);
    if (!far_edge.IsDone() || !end_a.IsDone() || !end_b.IsDone()) fail("the extension strip's edges could not be built");
    BRepBuilderAPI_MakeWire w;
    w.Add(edge);
    w.Add(end_b.Edge());
    w.Add(far_edge.Edge());
    w.Add(end_a.Edge());
    if (!w.IsDone()) fail("the extension strip's outline does not close");
    new_edges.push_back(far_edge.Edge());
    new_edges.push_back(end_a.Edge());
    new_edges.push_back(end_b.Edge());
    BRepBuilderAPI_MakeFace mf(pln, wound(pln, w.Wire(), true), Standard_True);
    if (!mf.IsDone()) fail("the extension strip could not be built");
    strip = mf.Face();
  }
  // The strip faces the way the face it extends does.
  gp_Dir sn = pln.Axis().Direction();
  if (!pln.Direct()) sn.Reverse();
  if (strip.Orientation() == TopAbs_REVERSED) sn.Reverse();
  if (sn.Dot(normal) < 0) strip.Reverse();
  if (!BRepCheck_Analyzer(strip).IsValid())
    fail("the extension crosses itself: extend a curved edge by less than its radius");
  return strip;
}

}  // namespace occt_kernel
}  // namespace runmat_geometry_io
