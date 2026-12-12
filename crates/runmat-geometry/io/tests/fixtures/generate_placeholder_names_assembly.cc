// placeholder_names_assembly.step: a STEP that writes the placeholder name NONE where a name goes,
// as a common exporter does. Dimensions in millimetres.
//
//   Two 10 mm cubes at x = 0 and x = 30, each its own product named NONE, and a 4 mm cube
//   product "Pin" placed twice (x = 60 and x = 90) under one assembly named NONE. Every face of
//   every part carries the name NONE (ADVANCED_FACE('NONE', ...)), and so does every component.
//
// Build: c++ -std=c++17 -I$OCCT/include/opencascade generate_placeholder_names_assembly.cc \
//   -L$OCCT/lib -Wl,--start-group $(ls $OCCT/lib/*.a) -Wl,--end-group -lpthread -ldl
// Run:   ./a.out placeholder_names_assembly.step

#include <BRepPrimAPI_MakeBox.hxx>
#include <IFSelect_ReturnStatus.hxx>
#include <Interface_Static.hxx>
#include <STEPCAFControl_Controller.hxx>
#include <STEPCAFControl_Writer.hxx>
#include <TDataStd_Name.hxx>
#include <TDocStd_Document.hxx>
#include <TopExp_Explorer.hxx>
#include <TopLoc_Location.hxx>
#include <XCAFApp_Application.hxx>
#include <XCAFDoc_DocumentTool.hxx>
#include <XCAFDoc_ShapeTool.hxx>
#include <gp_Trsf.hxx>

#include <iostream>

namespace {

TDF_Label add_part(const Handle(XCAFDoc_ShapeTool)& shapes, const TopoDS_Shape& shape,
                   const char* name) {
  TDF_Label label = shapes->AddShape(shape, Standard_False);
  TDataStd_Name::Set(label, name);
  for (TopExp_Explorer face(shape, TopAbs_FACE); face.More(); face.Next()) {
    TDataStd_Name::Set(shapes->AddSubShape(label, face.Current()), "NONE");
  }
  return label;
}

TopLoc_Location at_x(double x) {
  gp_Trsf move;
  move.SetTranslation(gp_Vec(x, 0, 0));
  return TopLoc_Location(move);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: generate_placeholder_names_assembly <out.step>\n";
    return 1;
  }
  Handle(TDocStd_Document) doc;
  XCAFApp_Application::GetApplication()->NewDocument("MDTV-XCAF", doc);
  Handle(XCAFDoc_ShapeTool) shapes = XCAFDoc_DocumentTool::ShapeTool(doc->Main());
  TDF_Label assembly = shapes->NewShape();
  TDataStd_Name::Set(assembly, "NONE");

  const TDF_Label left =
      add_part(shapes, BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10, 10, 10).Shape(), "NONE");
  const TDF_Label right =
      add_part(shapes, BRepPrimAPI_MakeBox(gp_Pnt(30, 0, 0), 10, 10, 10).Shape(), "NONE");
  const TDF_Label pin =
      add_part(shapes, BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 4, 4, 4).Shape(), "Pin");
  for (const auto& [part, location] :
       {std::pair{left, TopLoc_Location()}, std::pair{right, TopLoc_Location()},
        std::pair{pin, at_x(60)}, std::pair{pin, at_x(90)}}) {
    TDataStd_Name::Set(shapes->AddComponent(assembly, part, location), "NONE");
  }
  shapes->UpdateAssemblies();

  STEPCAFControl_Controller::Init();
  Interface_Static::SetIVal("write.stepcaf.subshapes.name", 1);
  STEPCAFControl_Writer writer;
  writer.SetNameMode(true);
  if (!writer.Transfer(doc, STEPControl_AsIs) ||
      writer.Write(argv[1]) != IFSelect_RetDone) {
    std::cerr << "write failed\n";
    return 1;
  }
  std::cout << "wrote " << argv[1] << '\n';
  return 0;
}
