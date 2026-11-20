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

This is a RunMat index, not MATLAB's version-specific `helpsearch-v4` database.
The [MathWorks reference](https://www.mathworks.com/help/matlab/ref/builddocsearchdb.html)
documents creating an index another copy of the same MATLAB version can read.
It does not specify the storage format. This implementation does not generate,
read or replace that database.

These Rust entry points do not register `builddocsearchdb` or `docsearch`.
The language integration needs toolbox search-path and `info.xml` resolution
plus a selected product documentation view that consumes this local index.
The website's prepared page catalog and Desktop's remote project search do
not read toolbox-local HTML. Neither is a fallback for this engine interface.
