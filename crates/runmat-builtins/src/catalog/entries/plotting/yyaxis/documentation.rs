use crate::*;
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
 authority:BuiltinDocumentationAuthority::Catalog,
 title:Some("yyaxis"),
 slug:Some("yyaxis"),
 summary:"Select the left or right y-axis for plotting.",
 description:"Use yyaxis left or yyaxis right to select a side of the current Cartesian axes. Both sides share x limits. Plotting with hold off replaces the active side. Use cla reset to remove the second ruler.",
 examples:&[BuiltinExample::checked("Plot two series with different scales","ax = axes(); yyaxis(ax,'left'); plot(ax,1:3,[1 2 3]); ylim(ax,[0 4]); yyaxis(ax,'right'); plot(ax,1:3,[40 30 60]); ylim(ax,[0 80]);","assert(isequal(ylim(ax),[0 80])); yyaxis(ax,'left'); assert(isequal(ylim(ax),[0 4]));",BuiltinExampleHarness::BrowserGraphics)],
 keywords:&["yyaxis","two y axes"],
 related:&["plotyy","ylim","hold"],
 ..BuiltinDocumentation::EMPTY
};
