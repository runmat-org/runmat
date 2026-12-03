---
description: Reference for build variants in a RunMat circuit. Fitted and not-fitted components, alternate parts and values, variants built on other variants, components in channels, and how ERC, the BOM and the assembly outputs follow each variant.
keywords: [variants, assembly variants, not fitted, DNP, do not populate, alternate parts, BOM variants, build options]
---
# Variants

A variant changes how components are fitted: `variant lite = { overrides = { D1 = not_fitted } }`. An override is `fitted`, `not_fitted`, or an alternate part or value, written as a record: `{ device = "C0805-10U", value = 10 uF }`, where `device` names the alternate library entry. `base = <variant>` builds on another variant, and a component inside a channel is named by its path (`"/ch[0]/CD2"`). ERC, the BOM and the assembly outputs follow the variant, so a not-fitted part neither raises ERC findings nor appears in that variant's pick-and-place file.

```circuit fragment
variant lite = { overrides = { D1 = not_fitted } }
variant field = { base = lite, overrides = { R1 = fitted, C4 = { device = "C0805-10U" } } }
```

In the Desktop, right-click components and choose Fitted to set them fitted, not fitted or fitted with an alternate part in a variant. The panel acts on the variant being viewed, or on the circuit's only variant; name another in Variant. When the file declares the variant, Fitted writes its `overrides` by component path. Otherwise Fitted writes the `variants` of the component's own statement. Choosing Fitted again removes the override.

The fabrication outputs write the BOM and pick-and-place file of each variant you choose. See [Fabrication outputs and netlists](/docs/ecad/fabrication).

## Read next

- [Rules and checks](/docs/ecad/circuit/rules-and-checks)
- [Simulation sections and measures](/docs/ecad/circuit/simulation)
