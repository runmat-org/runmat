use super::*;

layer_documentation!(
    GRU,
    "gruLayer",
    "Add a gated recurrent unit to a sequential deep learning network.",
    "Use `gruLayer(numHiddenUnits)` to process a sequence. The default output includes every time step; set `OutputMode='last'` to return the terminal hidden value for each observation.",
    &["GRU", "recurrent", "deep learning", "sequence"],
    "memory = gruLayer(8, 'Name', 'memory');\nmemory.NumHiddenUnits",
    "8",
    "assert(memory.NumHiddenUnits == 8);",
    "The three gate blocks are reset, update, and candidate. Select `ResetGateMode` to apply the reset before or after multiplying by recurrent weights, or to use separate recurrent biases. In host `forward` and `predict`, `HasStateInputs=true` supplies the initial hidden value through a named input instead of a State table row. `HasStateOutputs=true` exposes the final hidden value through a named output. A supported graph can connect that output to a later GRU of the same hidden width. GPU GRU execution and supervised training with external hidden predictors are not supported."
);
