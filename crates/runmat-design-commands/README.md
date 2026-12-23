# runmat-design-commands

`runmat-design-commands` defines the command descriptors for every CAD and circuit board command in CompileCAD. A `CommandDescriptor` carries a command's id, label, icon key, typed input schema, an enablement predicate with the reason shown when it fails, and the model edit it produces. `EditorRows` lay the commands out per editor (`.part`, `.assembly`, `.drawing`, `.circuit`, `.circuit.layout` and the `.fea` viewport), and `ItemSchema`s give the editable properties of a selected item for the Properties panel. Quantities carry a physical dimension from the unit authority in `runmat-types`.

`runmat-cad` and `runmat-circuit` describe their commands with these types. The merged catalog serializes to a versioned JSON file (`design-commands.json`, format `runmat.design-commands`) that the desktop app loads for its editor rows, keymaps, command search and agent tools; this crate's `design_catalog` test writes and checks that file.

This crate is part of RunMat's CAD layer; most users want CompileCAD instead. Its API changes between releases and is not stable for outside use.

## Part of CompileCAD

CompileCAD models parts, assemblies, drawings and circuit boards as text files; the same command catalog drives the editors, the command search and the agent.

- Product: https://compilecad.com
- Docs: https://compilecad.com/docs/mcad/part/features
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
