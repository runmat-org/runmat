# runmat-rules

`runmat-rules` is the rule engine behind CompileCAD's circuit design rules and CAD check packs. Rules select items with CSS-like selectors and set properties on them; the engine resolves each property to one winning value and explains which rules lost and why. A host exposes its model by implementing the `ItemGraph` trait (items, kinds, names, classes, attributes, parent and children, and host pseudo-classes), and can declare a `Schema` so selectors are checked when rules are compiled.

- `selector`: type, `#id` and `.class` selectors; attribute tests (`=`, `!=`, `^=`, `$=`, `*=`, `~=`, and `<`, `<=`, `>`, `>=` on quantities with units); descendant and child combinators; host pseudo-classes such as `:net-class(power)` and `:layer(outer)`; `:not`, `:is`, `:where` and `:has`; and set operations (`,` union, `&` intersection, ` - ` difference).
- `cascade`: rules with declarations, resolved in precedence order (inline, then specificity, priority and source order, then inheritance, then default), with explanations and incremental re-evaluation.
- `pair`: two-sided rules, such as a clearance between `a` and `b`, with a memo keyed by pair signature.
- `value`: attribute values and quantities with SI dimensions.

The engine is deterministic: it uses only ordered maps, visits items in id order and breaks ties by a total order, so the same graph and rules always give the same matches, values and explanations. It has no dependencies.

This crate is part of CompileCAD's design-rule tooling; most users write rules and checks in CompileCAD instead. Its API is not stable for outside use.

## Usage

```rust
use runmat_rules::*;

// `graph` implements `ItemGraph`: item 0 is the net "VBUS" with class `power`,
// item 1 is a track inside it.
let units = BuiltinUnits;
let mut cascade: Cascade<f64, u32> = Cascade::new();
cascade.push_rule(Rule::new("all", Selector::parse("track", &units).unwrap()).set("width", 0.15));
cascade.push_rule(
    Rule::new("power", Selector::parse("net.power > track", &units).unwrap()).set("width", 0.5),
);
cascade.rebuild(&graph);

let explanation = cascade.explain(&graph, 1, "width");
assert_eq!(explanation.effective.unwrap().value, 0.5);
assert_eq!(explanation.overridden[0].rule_id, "all");
```

The crate-level documentation has the complete example, including a small `ItemGraph` implementation.

## Part of CompileCAD

CompileCAD models parts, assemblies, drawings and circuit boards. It shares one runtime, one matrix and GPU math layer, and one sign-in with RunMat and RunPhysics.

- Product page: https://compilecad.com
- Docs: https://compilecad.com/docs
- Repository: https://github.com/runmat-org/runmat

## License

RunMat is source-available under the Business Source License 1.1 (each release converts to Apache 2.0 three years after its release date). See https://runmat.com/license.
