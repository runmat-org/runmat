# runmat-plot

`runmat-plot` draws RunMat figures on the GPU with [wgpu](https://crates.io/crates/wgpu). It holds the figure model behind `plot`, `scatter`, `surf`, `mesh`, `contour`, `bar`, `quiver`, `patch`, `volume` and the other plotting builtins, renders it in an interactive window (`gui` feature), in a browser canvas over WebGPU (`web`), or headless to PNG and JPEG images (`static`), and draws app controls, menus and legends through an [egui](https://crates.io/crates/egui) overlay. It also renders 3D geometry scenes and field results, including sections, glyphs and streamlines, for CAD models and simulation studies.

This crate is part of RunMat's plotting system; most users want the plotting functions in the [`runmat`](https://crates.io/crates/runmat) CLI or the [`runmat` npm package](https://www.npmjs.com/package/runmat) instead. Its API is not stable for outside use.

In a checkout of the repository, the `render_scene` example renders a saved figure scene to a PNG on the native GPU:

```bash
cargo run -p runmat-plot --example render_scene -- scene.json out.png --size 1600x1000
```

## Part of RunMat

RunMat plots are interactive and GPU-rendered in 2D and 3D. The same renderer draws CompileCAD models and RunPhysics results.

- Product: https://runmat.com/math/plotting
- Docs: https://runmat.com/docs/runtime/plotting
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 with the RunMat Free Use grant. Each version converts to the Apache License 2.0 three years after it is first published. See https://runmat.com/license.
