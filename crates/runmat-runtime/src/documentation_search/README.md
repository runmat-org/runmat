# Search toolbox-local HTML through the Runtime

Build and query a local documentation index with the same selected
`RuntimeContext`. The indexer reads UTF-8 `.html` and `.htm` files under the
selected folder. It leaves out pages with no title or no distinct body text,
and ignores script, style, template and comment content. Links and scripts
never execute. Traversal skips symbolic links and existing `helpsearch-v*`
folders. The selected provider authorizes each file open.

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

## Scope of the engine interface

The staged toolbox entry accepts one string scalar or row character vector and
zero outputs. An absolute folder must be a selected search-path entry or match
the `help_location` declared by an on-path toolbox's `info.xml`. A relative
folder is resolved from the selected working directory; it must match that
declaration. The display name in `info.xml` is metadata, not a folder alias.
The engine keeps the selected search-path generation and filesystem authority
through publication. It rejects conflicting declarations and protects the
recorded installation root even if it was removed from the live search path.
An XML declaration cannot grant access outside its toolbox; an external help
folder needs its own explicit absolute path entry.

The optional toolbox metadata records the authored name, product type, and
release. The XML parser does not fetch schemas or execute stylesheets. The
[MathWorks toolbox authoring guide](https://www.mathworks.com/help/matlab/matlab_prog/display-custom-documentation.html)
also describes `helptoc.xml` and product icons for the documentation viewer;
this search indexer does not consume those presentation files.

### Connect a selected application viewer

An app can call `search_toolbox_documentation_index` for the chosen folder
and retain the result list in the selected Rust session. It can display the
relative paths and pass a row number to `present_toolbox_documentation_result`.
Each open supplies a fresh authorized invocation in the same session and an
explicitly selected folder. Runtime checks that the original folder, search
path and filesystem still match. It then verifies the exact index result and
the actual HTML title and text before asking the installed viewer to open a tab.

The viewer receives an escaped text snapshot of one bounded HTML page, with
its exact relative source path. Source HTML, links, styling, images, scripts,
and file URLs do not pass to the renderer. The viewer never resolves a stored
root or fetches a URL. A product UI still needs to select the toolbox and wire
its search list and click handling to these calls; native Desktop viewer
presentation also needs a current selected run. Full document and asset
navigation needs a separate scoped viewer capability.

This is a RunMat index, not MATLAB's version-specific `helpsearch-v4` database.
The [MathWorks reference](https://www.mathworks.com/help/matlab/ref/builddocsearchdb.html)
documents creating an index another copy of the same MATLAB version can read.
It does not specify the storage format. This implementation does not generate,
read or replace that database.

These Rust entry points do not register `builddocsearchdb` or `docsearch`.
Language integration still needs a selected product documentation view that
consumes this local index and follows the intended toolbox discovery policy.
The website's prepared page catalog and Desktop's remote project search do
not read toolbox-local HTML. Neither is a fallback for this engine interface.
