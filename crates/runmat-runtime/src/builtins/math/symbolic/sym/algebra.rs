//! Operate on expression trees directly. Keep rational coefficients exact
//! and use a sparse monomial representation for collection and expansion.
use super::super::support::{symbolic_variable_name_from_value, SymbolicOperand};
use crate::{call::BuiltinArguments, BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_value::{SymbolicArray, SymbolicExpr as E, Value};
use std::collections::{BTreeMap, BTreeSet};

fn bad(name: &'static str, why: &str) -> RuntimeError {
    crate::build_runtime_error(format!("{name}: {why}"))
        .with_builtin(name)
        .with_identifier(format!("RunMat:{name}:InvalidArgument"))
        .build()
}

fn one_output(name: &'static str) -> BuiltinResult<()> {
    if crate::output_count::current_output_count().unwrap_or(0) > 1 {
        return Err(bad(name, "expected at most one result"));
    }
    Ok(())
}

fn map(
    name: &'static str,
    x: &Value,
    mut op: impl FnMut(&E) -> BuiltinResult<E>,
) -> BuiltinResult<Value> {
    one_output(name)?;
    match x {
        Value::Symbolic(e) => op(e).map(Value::Symbolic),
        Value::SymbolicArray(a) => SymbolicArray::new(
            a.data().iter().map(op).collect::<BuiltinResult<Vec<_>>>()?,
            a.shape.clone(),
        )
        .map(Value::SymbolicArray)
        .map_err(|e| bad(name, &e)),
        _ => Err(bad(name, "expected a symbolic expression")),
    }
}

fn variables(x: &Value) -> BTreeSet<String> {
    match x {
        Value::Symbolic(e) => e.variables(),
        Value::SymbolicArray(a) => a.data().iter().flat_map(E::variables).collect(),
        _ => BTreeSet::new(),
    }
}
fn default_variable(x: &Value) -> String {
    let vars = variables(x);
    if vars.contains("x") {
        "x".into()
    } else {
        vars.into_iter().next().unwrap_or_else(|| "x".into())
    }
}

fn names(name: &'static str, x: &Value) -> BuiltinResult<Vec<String>> {
    let invalid = || bad(name, "expected distinct symbolic variables");
    let values = match x {
        Value::SymbolicArray(a) => a
            .data()
            .iter()
            .map(|e| e.variable_name().map(str::to_owned).ok_or_else(invalid))
            .collect::<BuiltinResult<Vec<_>>>()?,
        Value::Cell(c) => c
            .iter_column_major()
            .map(|v| {
                symbolic_variable_name_from_value(v)
                    .ok()
                    .flatten()
                    .ok_or_else(invalid)
            })
            .collect::<BuiltinResult<Vec<_>>>()?,
        _ => vec![symbolic_variable_name_from_value(x)
            .ok()
            .flatten()
            .ok_or_else(invalid)?],
    };
    if values.is_empty() || values.iter().collect::<BTreeSet<_>>().len() != values.len() {
        return Err(invalid());
    }
    Ok(values)
}
#[runtime_builtin(
    name = "subs",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::symbolic::sym::algebra"
)]
async fn subs_builtin(x: Value, args: BuiltinArguments) -> BuiltinResult<Value> {
    one_output("subs")?;
    let invalid = || {
        bad(
            "subs",
            "expected a replacement or matching variables and replacements",
        )
    };
    let (vars, new) = match args.len() {
        1 => (vec![default_variable(&x)], &args[0]),
        2 => (names("subs", &args[0])?, &args[1]),
        _ => return Err(invalid()),
    };
    let mut shape = vec![1, 1];
    let replacements = if let Value::Cell(c) = new {
        shape = c.shape.to_vec();
        c.iter_column_major()
            .map(|v| super::super::value_to_symbolic_scalar(v).ok_or_else(invalid))
            .collect::<BuiltinResult<Vec<_>>>()?
    } else if let Some(scalar) = super::super::value_to_symbolic_scalar(new) {
        vec![scalar]
    } else {
        let operand = SymbolicOperand::from_value(new).ok_or_else(invalid)?;
        shape = operand.shape().to_vec();
        (0..shape.iter().product::<usize>())
            .map(|i| operand.expr_at(i).clone())
            .collect()
    };
    if vars.len() == 1 && replacements.len() != 1 {
        let Value::Symbolic(e) = x else {
            return Err(invalid());
        };
        let data = replacements
            .iter()
            .map(|r| e.substitute(&vars[0], r).simplify())
            .collect();
        return SymbolicArray::new(data, shape)
            .map(Value::SymbolicArray)
            .map_err(|_| invalid());
    }
    if vars.len() != replacements.len() {
        return Err(invalid());
    }
    // Temporary symbols prevent a later substitution from changing a
    // replacement inserted earlier, including when swapping two variables.
    let mut used = variables(&x);
    used.extend(vars.iter().cloned());
    used.extend(replacements.iter().flat_map(E::variables));
    let mut index = 0;
    let temps: Vec<_> = vars
        .iter()
        .map(|_| loop {
            index += 1;
            let temp = format!("rmSubstitution{index}");
            if used.insert(temp.clone()) {
                break temp;
            }
        })
        .collect();
    map("subs", &x, |e| {
        let mut result = e.clone();
        for (v, t) in vars.iter().zip(&temps) {
            result = result.substitute(v, &E::variable(t.clone()));
        }
        for (t, r) in temps.iter().zip(&replacements) {
            result = result.substitute(t, r);
        }
        Ok(result.simplify())
    })
}

type Powers = Vec<u32>;
type Polynomial = BTreeMap<Powers, E>;
struct Expansion<'a> {
    name: &'static str,
    vars: &'a [String],
    remaining: usize,
}
impl Expansion<'_> {
    fn limit(&self) -> RuntimeError {
        bad(self.name, "symbolic expansion exceeds the work limit")
    }
    fn merge(poly: &mut Polynomial, key: Powers, value: E) {
        let coefficient = match poly.remove(&key) {
            Some(old) => E::add_expr(old, value),
            None => value,
        };
        if !coefficient.is_zero_constant() {
            poly.insert(key, coefficient);
        }
    }
    // Charge the size of the operands before cloning coefficient trees.
    // A single monomial can carry an arbitrarily large symbolic coefficient.
    fn charge(&mut self, e: &E, depth: usize) -> BuiltinResult<()> {
        if depth > 128 {
            return Err(self.limit());
        }
        self.remaining = self.remaining.checked_sub(1).ok_or_else(|| self.limit())?;
        match e {
            E::Neg(x) | E::Function(_, x) | E::Derivative { expr: x, .. } => {
                self.charge(x, depth + 1)?
            }
            E::Add(x, y)
            | E::Mul(x, y)
            | E::Div(x, y)
            | E::Pow(x, y)
            | E::Sub(x, y)
            | E::Equation(x, y) => {
                self.charge(x, depth + 1)?;
                self.charge(y, depth + 1)?;
            }
            E::FunctionCall(_, args) => {
                for arg in args.iter() {
                    self.charge(arg, depth + 1)?;
                }
            }
            E::Rational {
                numerator,
                denominator,
            } => {
                let words = (numerator.bits() + denominator.bits()) / 64;
                self.remaining = self
                    .remaining
                    .checked_sub(words as usize)
                    .ok_or_else(|| self.limit())?;
            }
            _ => {}
        }
        Ok(())
    }
    fn product(&mut self, a: &Polynomial, b: &Polynomial) -> BuiltinResult<Polynomial> {
        self.remaining = self
            .remaining
            .checked_sub(a.len().saturating_mul(b.len()))
            .ok_or_else(|| self.limit())?;
        let mut result = Polynomial::new();
        for (i, x) in a {
            for (j, y) in b {
                self.charge(x, 0)?;
                self.charge(y, 0)?;
                let powers = i
                    .iter()
                    .zip(j)
                    .map(|(l, r)| l.checked_add(*r).ok_or_else(|| self.limit()))
                    .collect::<BuiltinResult<_>>()?;
                Self::merge(&mut result, powers, E::mul_expr(x.clone(), y.clone()));
            }
        }
        for c in result.values() {
            self.charge(c, 0)?;
        }
        Ok(result)
    }
    fn terms(&mut self, e: &E) -> BuiltinResult<Polynomial> {
        let empty = vec![0; self.vars.len()];
        match e {
            E::Variable(v) => {
                if let Some(i) = self.vars.iter().position(|n| n == v.as_str()) {
                    let mut p = empty;
                    p[i] = 1;
                    return Ok(BTreeMap::from([(p, E::constant(1.))]));
                }
            }
            E::Add(a, b) | E::Sub(a, b) => {
                let mut out = self.terms(a)?;
                for (k, c) in self.terms(b)? {
                    Self::merge(
                        &mut out,
                        k,
                        if matches!(e, E::Sub(..)) {
                            E::neg_expr(c)
                        } else {
                            c
                        },
                    )
                }
                return Ok(out);
            }
            E::Neg(a) => {
                return Ok(self
                    .terms(a)?
                    .into_iter()
                    .map(|(k, c)| (k, E::neg_expr(c)))
                    .collect())
            }
            E::Mul(a, b) => {
                let a = self.terms(a)?;
                let b = self.terms(b)?;
                return self.product(&a, &b);
            }
            E::Div(a, b)
                if !self.vars.iter().any(|n| b.contains_variable(n)) && !b.is_zero_constant() =>
            {
                return Ok(self
                    .terms(a)?
                    .into_iter()
                    .map(|(k, c)| (k, E::div_expr(c, (**b).clone())))
                    .collect())
            }
            E::Pow(a, b) => {
                if let Some(n) = b
                    .numeric_constant_value()
                    .filter(|n| n.fract() == 0. && (1.0..=4096.).contains(n))
                {
                    let mut n = n as u32;
                    let mut factor = self.terms(a)?;
                    let mut out = BTreeMap::from([(empty, E::constant(1.))]);
                    while n != 0 {
                        if n & 1 == 1 {
                            out = self.product(&out, &factor)?;
                        }
                        n >>= 1;
                        if n != 0 {
                            factor = self.product(&factor, &factor)?;
                        }
                    }
                    return Ok(out);
                }
            }
            _ => {}
        }
        Ok(BTreeMap::from([(empty, e.clone())]))
    }
    fn rewrite(&mut self, e: &E) -> BuiltinResult<E> {
        self.charge(e, 0)?;
        if let E::Equation(lhs, rhs) = e {
            return Ok(E::equation(self.rewrite(lhs)?, self.rewrite(rhs)?));
        }
        if e.has_undefined_constant_subexpression() || e.has_nonfinite_constant() {
            return Ok(e.clone());
        }
        let poly = self.terms(e)?;
        let mut terms = Vec::new();
        for (powers, mut c) in poly.into_iter().rev() {
            for (variable, power) in self.vars.iter().zip(powers) {
                if power != 0 {
                    c = E::mul_expr(
                        c,
                        E::pow_expr(E::variable(variable.clone()), E::constant(power.into())),
                    );
                }
            }
            terms.push(c);
        }
        // Pairwise addition keeps the output expression depth logarithmic.
        while terms.len() > 1 {
            let mut it = terms.into_iter();
            terms = Vec::new();
            while let Some(a) = it.next() {
                terms.push(if let Some(b) = it.next() {
                    E::add_expr(a, b)
                } else {
                    a
                });
            }
        }
        Ok(terms.pop().unwrap_or_else(|| E::constant(0.)))
    }
}

fn rewrite(name: &'static str, x: &Value, vars: Vec<String>) -> BuiltinResult<Value> {
    if vars.len() > 64 {
        return Err(bad(name, "too many polynomial variables"));
    }
    let mut expansion = Expansion {
        name,
        vars: &vars,
        remaining: 100_000,
    };
    map(name, x, |e| expansion.rewrite(e))
}

#[runtime_builtin(
    name = "expand",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::symbolic::sym::algebra"
)]
async fn expand_builtin(x: Value) -> BuiltinResult<Value> {
    rewrite("expand", &x, variables(&x).into_iter().collect())
}
#[runtime_builtin(
    name = "collect",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::symbolic::sym::algebra"
)]
async fn collect_builtin(x: Value, rest: BuiltinArguments) -> BuiltinResult<Value> {
    let vars = match rest.len() {
        0 => vec![default_variable(&x)],
        1 => names("collect", &rest[0])?,
        _ => {
            return Err(bad(
                "collect",
                "expected an expression and optional variables",
            ))
        }
    };
    rewrite("collect", &x, vars)
}
pub(crate) fn simplify(x: &Value, rest: &BuiltinArguments) -> BuiltinResult<Value> {
    if !rest.is_empty() {
        return Err(bad("simplify", "symbolic options are not supported"));
    }
    map("simplify", x, |e| {
        let simple = e.clone().simplify();
        let vars: Vec<_> = simple.variables().into_iter().collect();
        if vars.len() > 64 {
            return Ok(simple);
        }
        let mut expansion = Expansion {
            name: "simplify",
            vars: &vars,
            remaining: 10_000,
        };
        if let Ok(candidate) = expansion.rewrite(&simple) {
            if candidate.to_string().len() < simple.to_string().len() {
                return Ok(candidate);
            }
        }
        Ok(simple)
    })
}
