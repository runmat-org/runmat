---
description: The Engineering Model Language (EML) grammar in EBNF. Files, imports, declarations, statements, expressions, units, tolerances, operator precedence and lexical rules shared by every file kind, with the .fea productions in their own section.
keywords: [EML grammar, Engineering Model Language, EBNF, syntax, .fea grammar, statements, expressions, operator precedence, parser, tolerance]
---
# EML grammar

Every Engineering Model Language (EML) file kind (`.part`, `.assembly`, `.drawing`, `.circuit`, `.circuit.layout`, `.module` and `.fea`) is read by one lexer, one expression grammar, one syntax tree and one formatter. Each file kind decides which words head its file-level declarations and which statement forms it takes; the words themselves are listed on [Keywords](/docs/eml/reference/keywords). Domain vocabulary, such as `extrude`, `mate` or `net`, is checked after parsing against each file kind's registry, never by the grammar.

This EBNF gives the syntax the parser accepts. `word` is any identifier, `name` an identifier or a quoted string where a name is not a plain word, and `string` a double-quoted string.

## Files and imports

```text
file              = import* declaration*
import            = "import" "{" import-name ("," import-name)* "}" "from" string pin?
                  | "import" "*" "as" name "from" string pin?
                  | "export" "{" import-name ("," import-name)* "}" "from" string   (* .module only *)
import-name       = name ("as" name)?
pin               = "@" string                                       (* "R3": a released revision *)

declaration       = "private"? declaration-word name header-tail block    (* part bracket { … } *)
                  | "private"? value-declaration-word value-tail          (* material oak = { … } *)
declaration-word  = word        (* part, assembly, drawing, circuit, sheet, layout, feature_def *)
value-declaration-word = word   (* in a .module or a .circuit library: material, input, profile,
                                   table, rule, footprint, symbol, part *)
```

A design file holds one declaration named after the file: `bracket.part` holds `part bracket`. A `.module` holds any number of value and block declarations. Imports come first. 0.7.2 forms are errors that name what to write: `use` lines (replaced by `import`), an import that writes a kind, and the `runmat` and `std` version header lines (the project's `runmat.toml` states the version in `runmat-version`).

## Statements

```text
block             = "{" member* "}"
member            = statement | block-statement

statement         = value-statement | assignment | constrain | export | check | property
                  | assign | link | command
value-statement   = "private"? value-word name (":" type)? ("=" expression)?
                                                                     (* input width : length = 80 mm *)
value-word        = "input" | "let" | word                           (* feature body = extrude(…) *)
assignment        = reference "=" expression                         (* placement = offset(…) *)
constrain         = "constrain" expression ("=" expression)?
export            = "export" name ("=" expression)?                  (* export top = region(region = top) *)
check             = "check" name ("=" expression)?
property          = "property" name (":" type)? "=" expression
assign            = "assign" expression "to" expression              (* a material assigned to a body *)
link              = "link" word expression "to" expression
command           = word expression*

block-statement   = word name? (":" type)? (clause-word expression)* block
                                                                     (* sketch outline on origin.xy { … } *)
                  | "when" expression block
                  | "check" name block
                  | "solved" block                                   (* the solver's cached results *)
clause-word       = "on" | "of" | "from" | "over" | "at" | "in" | "to" | "as" | "for"
type              = name ("<" name ">")?
```

`private` goes only before a declaration or a value statement; anywhere else it is an error. A statement ends at the end of its line once its value is complete, and a line that ends with an operator, `=`, `,` or an open bracket continues on the next line. `;` does not separate statements in a design file; it is an error that asks for a new line.

## Expressions

Every file kind shares this expression grammar:

```text
expression        = toleranced
toleranced        = coerced ("±" coerced)?                           (* 10 mm ± 0.1 mm; design files *)
coerced           = comparison ("as" unit-expression | "@" string)?  (* rcResistor(…) as ohm; design files *)
comparison        = range (("==" | "!=" | "<" | "<=" | ">" | ">=") range)?
range             = additive (".." additive)?
additive          = multiplicative (("+" | "-") multiplicative)*
multiplicative    = unary (("*" | "/") unary)*
unary             = ("+" | "-") unary | power
power             = postfix ("^" unary)?
postfix           = primary quantity-unit?
primary           = number | string | reference | call | prefix-call
                  | list | record | "(" expression ")"
reference         = name ("." name)*
call              = reference "(" (argument ("," argument)* ","?)? ")"
prefix-call       = reference expression                             (* volatile liveWind(); collect case.output.peak *)
argument          = expression | name "=" expression
list              = "[" (expression ("," expression)* ","?)? "]"
record            = "{" (field (("," | newline) field)* ","?)? "}"
field             = name "=" expression
quantity-unit     = unit-expression                                  (* after a number, list or group *)
unit-expression   = unit-factor (("*" | "/") unit-factor)*
unit-factor       = (unit-symbol | "(" unit-expression ")") ("^" "-"? integer)?
```

The toleranced form `±` (also written `+/-`), the result unit `as <unit>`, the pinned revision `@ "<revision>"` and the `%` unit are design-file forms; a `.fea` file does not take them. A record written on one line separates its fields with `, `; written over several lines, it has one field per line and no commas. A unit follows a number (`8 mm`), a list (`[0, 0, -100000] Pa` or `[10, 20.5] mm`) or a parenthesized group. The unit symbols are listed in [Values, units and expressions](/docs/eml/values-and-units#units).

## Lexical rules

- **Comments.** `//` starts a comment that runs to the end of the line. In a design file, `///` before a declaration is its doc comment, which hover shows.
- **Names** are case-sensitive. A name that is not a plain word is quoted: `"LDO-3V3"`. In a reference, each segment that is not a plain word is quoted on its own: `net."+3V3"`, `C1."1"`.
- **Strings** in a design file use double quotes; `'…'` is an error. A `.fea` file also takes single quotes (see [.fea files](#fea-files)).
- **Numbers** are decimal, with an optional fraction and exponent (`7850`, `0.3`, `12e-6`).
- **Separators.** Commas separate call arguments, parameters and list items; a trailing comma is allowed.

## Precedence

From tightest to loosest: a unit attached to its number, exponentiation, unary sign, multiplication and division, addition and subtraction, the range `..`, comparisons, then in design files `as` and `@`, and `±` loosest. `20 mm + 2 * 5 mm ± 0.1 mm` is `30 mm` with a tolerance of `0.1 mm`. Parentheses override precedence. Assignment is a statement, not an expression.

## .fea files

A `.fea` file reads with the shared expressions above and its own declarations and statements. The `.fea` parser accepts these productions. Which members a block takes, their types and units, procedure fields and operation signatures are checked after parsing, against closed registries; they are listed in the [declaration reference](/docs/simulation/reference/declarations), the [procedure reference](/docs/simulation/reference/procedures) and [operations and output queries](/docs/simulation/reference/operations-and-output-queries).

### Modules and declarations

```text
module            = import* declaration*
import            = "import" "{" import-name { "," import-name } "}" "from" string
import-name       = name [ "as" name ]

declaration       = geometry | mesh | material | model | study | sweep | execution | table
geometry          = "geometry" name ("from" reference)? block
mesh              = "mesh" name "on" reference block
material          = "material" name ("from" expression)? block
model             = "model" name parameter-list? block
study             = "study" name block
sweep             = "sweep" name "over" reference block
execution         = "execution" name block
table             = "table" name ":" name "over" name block

parameter-list    = "(" parameter ("," parameter)* ","? ")"
parameter         = "region" name ":" type | name ":" type
block             = "{" statement* "}"
```

### Statements

```text
statement         = input | let | assignment | requirement | property-assignment | applied-load
                  | output | output-definition | include | retain | use | command
                  | feature | source-update | signal | sample | generated
                  | model-definition | nested-block

input             = "input" name ":" type ("=" expression | block)?
let               = "let" name "=" expression
assignment        = reference "=" expression
requirement       = reference ("<=" | ">=") expression               (* memory_per_worker <= 32 GiB *)
property-assignment = "assign" expression "to" expression             (* assign material.steel to geometry.g.region.body *)
applied-load      = name "on" expression "=" expression              (* traction on geometry.g.region.end = [0, 0, -1] kPa *)
output            = "output" name "=" expression
output-definition = "output" name block
include           = "include" expression
retain            = "retain" name
use               = "use" reference
command           = ("select" | "expect" | "require") word+          (* select name "Beam"; expect exactly_one *)
feature           = "feature" name "=" expression
source-update     = "set" reference "=" expression                   (* set source.parameter.wall = 3 mm *)
signal            = "signal" name ":" name "over" name block
sample            = "sample" "from" expression "to" expression "at" expression
generated         = "generated" "by" reference block                 (* generated by impactPulse { … } *)
model-definition  = definition-kind name block
definition-kind   = "section" | "layup" | "orientation" | "constraint" | "load" | "load_case"
                  | "interface" | "connector" | "excitation" | "response_spectrum"
                  | "random_excitation" | "initial"
nested-block      = header block                                     (* region body : solid { … }, analysis s after analysis.p { … } *)
header            = word+
```

Typical headers of nested blocks are `region <name> : <role>`, `analysis <name>` and `analysis <name> after analysis.<step>`, `<family> <procedure>` inside an analysis, a constraint or load kind such as `structural.fixed`, `refine <name>`, `axis <input>`, `case <name>`, `cad_parameter <name> : <type>`, and the capability blocks of a material (`elastic`, `thermal`).

### Expressions

A `.fea` file reads the shared [expression grammar](#expressions) without the design-file forms: no `±`, `as <unit>`, `@ "<revision>"` or `%`. `name = identifier | keyword`: a `.fea` keyword can be a segment of a reference.

### Lexical rules

- **Statements** end at a line break when the preceding token cannot continue an expression. A semicolon ends a statement explicitly, so several statements fit on one line: `region body : solid { select name "Beam"; expect exactly_one }`.
- **Separators.** Commas separate call arguments, parameters, list items and record fields; a trailing comma is allowed.
- **Names** are case-sensitive. A keyword can appear as a segment of a reference (`load.end_traction`, `analysis.static`) and as a declared name [not yet in the current release](pending:language.keyword-names).
- **Strings** use double or single quotes and support the escapes `\n`, `\r`, `\t`, `\"`, `\'` and `\\`.

### Example

```fea fragment
study static_check {
    input service_load : force = 1.5 kN
    geometry = geometry.bracket
    mesh = mesh.bracket
    model = model.loaded(service_load = input.service_load)
    analysis solve { structural static {} }
    output peak = max(
        magnitude(analysis.solve.field.node.displacement),
        over = geometry.bracket.region.body,
    )
}
```

## Formatting and error recovery

`runmat fmt` and the editor's Format Document write one canonical layout for every file kind; see [How records and lists are laid out](/docs/eml/tools#how-records-and-lists-are-laid-out). After a syntax error the parser resumes at the next statement or declaration boundary, so one error does not hide the rest of the file. Each syntax error carries a stable code; see [Diagnostic codes](/docs/eml/reference/diagnostic-codes).

## Read next

- [Keywords](/docs/eml/reference/keywords)
- [Diagnostic codes](/docs/eml/reference/diagnostic-codes)
- [Values, units and expressions](/docs/eml/values-and-units)
