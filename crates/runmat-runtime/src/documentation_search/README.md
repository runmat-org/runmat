# Search toolbox-local HTML through the Runtime

Build and query a local documentation index with the same selected
`RuntimeContext`. The indexer reads UTF-8 `.html` and `.htm` files under the
selected folder. It leaves out pages with no title or no distinct body text,
and ignores script, style, template and comment content. An embedded graphic's
title is not a document title. The index includes the literal text in HTML text
areas. Links and scripts never execute. Traversal skips symbolic links and
existing `helpsearch-v*` folders. The selected provider authorizes each file
open.

The selected provider must support bounded opened-file reads and atomic
replacement. The indexer applies limits to the directory inventory, path and
title sizes, source bytes and derived index. It refuses finite managed
execution until the HTML parser and directory cursor have a managed allocation
contract. It writes `runmat-helpsearch-v1.json` only after preparing the complete
payload. A failed rebuild before publication leaves the previous index in place.
Source reads are bounded per open; the build is not a simultaneous snapshot of
all files if someone edits the folder while it runs.

Search returns up to 50 relative paths and titles, in stable path order. A
page must contain every query term. Search terms are case-insensitive Unicode
letters, numbers or underscores. The index contains postings and titles, not
copies of the HTML. Read it only through the original selected filesystem.

## Build the index from RunMat

In a native session, call `builddocsearchdb(folder)` with one string scalar or
character row vector and no outputs. An absolute folder must be a selected
search-path entry or match the `help_location` declared by an on-path
toolbox's `info.xml`. A relative folder is resolved from the selected working
directory and must match that declaration. The display name in `info.xml`
does not act as a folder alias.
The engine keeps the selected search-path generation and filesystem authority
through publication. It rejects conflicting declarations and protects the
recorded installation root even if it was removed from the live search path.
An XML declaration cannot grant access outside its toolbox; an external help
folder needs its own explicit absolute path entry.

Use `<type>toolbox</type>` in a toolbox's `info.xml`. RunMat also reads its
earlier `package` spelling. The index records the authored name, product type,
and release. The XML parser does not fetch schemas or execute stylesheets. The
[MathWorks toolbox authoring guide](https://www.mathworks.com/help/matlab/matlab_prog/display-custom-documentation.html)
also describes `helptoc.xml` and product icons for the documentation viewer;
this search indexer does not consume those presentation files.

### Connect a selected application viewer

An app that owns a `RunMatSession` can install its viewer with
`install_web_viewer_service`, then call
`RunMatSession::present_toolbox_documentation_search` with the chosen folder
and query. Keep the session in the owning worker until the viewer
acknowledges the request. The tab
shows up to 50 titles and relative source paths. Expand a result to read
an excerpt from its current HTML text. The viewer does not fetch the source
file. Runtime checks each result's title and query terms before opening the
tab. If a result no longer matches, rebuild the index and search again.

For an app with its own results list, call `search_toolbox_documentation_index`
for the chosen folder and retain the result list in the selected Rust session.
Display the relative paths and pass a row number to
`present_toolbox_documentation_result` to open one full text snapshot.
Each open supplies a fresh authorized invocation in the same session and an
explicitly selected folder. Runtime checks that the original folder, search
path and filesystem still match. It then verifies the exact index result and
the actual HTML title and text before asking the installed viewer to open a tab.

In Desktop, **Help → Search toolbox documentation** opens a picker for the
indexed folder in the current local project. The worker retains that project
and the selected viewer for the search. The viewer shows generated text and
relative paths. It does not load the source HTML, styling, images, or links.

RunMat writes `runmat-helpsearch-v1.json`. The
[MathWorks reference](https://www.mathworks.com/help/matlab/ref/builddocsearchdb.html)
documents one folder argument and no return value. Its documented side effect
is a version-matched `helpsearch-v4` database for MATLAB's own documentation
search. MathWorks does not publish the database format there. A toolbox can
build a separate index from the same HTML on each product. RunMat does not
generate, read or replace MATLAB's database or claim that MATLAB can read
RunMat's index.

The native builtin builds the index and returns without opening a viewer.
There is no `docsearch` language binding. The website's prepared page catalog
and Desktop's remote project search do not read this index.
