use super::*;

pub(in super::super) fn infer_pages(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let a = input(request);
    let inverse = entry.identity.name == "pageinv";
    let code = entry.descriptor.errors[0].code;
    let mut errors = diagnostics(request, if inverse { 1 } else { 3 }, code);
    let mut dims = a.shape.known_dims().filter(|v| v.len() >= 2);
    if inverse {
        if matches!(&dims,Some(d) if d[0].is_some() && d[1].is_some() && d[0]!=d[1]) {
            errors.push(argument_error(code, "Expected square pages", 0));
        }
    } else if request.arguments.len() < 2 {
        errors.push(argument_error(code, "Right hand side is required", 0));
        dims = None;
    } else {
        if request.arguments.len() == 3 {
            match request
                .literals
                .literal_string_at(1)
                .map(|s| s.to_ascii_lowercase())
                .as_deref()
            {
                Some("none") => {}
                Some("transpose" | "ctranspose") => {
                    if let Some(d) = &mut dims {
                        d.swap(0, 1);
                    }
                }
                Some(_) => errors.push(argument_error(code, "Invalid page transpose", 1)),
                None => dims = None,
            }
        }
        dims = dims
            .zip(
                request
                    .arguments
                    .last()
                    .and_then(|v| v.shape.known_dims())
                    .filter(|v| v.len() >= 2),
            )
            .map(|(lhs, rhs)| {
                let arg = request.arguments.len() - 1;
                if lhs[0].is_some() && rhs[0].is_some() && lhs[0] != rhs[0] {
                    errors.push(argument_error(code, "Page row counts must agree", arg));
                }
                let mut out = vec![lhs[1], rhs[1]];
                for k in 2..lhs.len().max(rhs.len()) {
                    out.push(
                        match (
                            lhs.get(k).copied().unwrap_or(Some(1)),
                            rhs.get(k).copied().unwrap_or(Some(1)),
                        ) {
                            (Some(1), x) | (x, Some(1)) => x,
                            (Some(x), Some(y)) if x != y => {
                                errors.push(argument_error(
                                    code,
                                    "Incompatible page dimensions",
                                    arg,
                                ));
                                None
                            }
                            (x, y) => x.or(y),
                        },
                    );
                }
                out
            });
    }
    let mut solution = output(
        &a,
        dims.clone().map_or(ShapeFact::Unknown, ShapeFact::from),
        false,
        false,
    );
    if !inverse {
        solution.kind = ValueKindFact::Unknown;
    }
    let rc = output(
        &a,
        dims.map_or(ShapeFact::Unknown, |mut d| {
            d[0] = Some(1);
            d[1] = Some(1);
            ShapeFact::from(d)
        }),
        true,
        false,
    );
    finish_fixed_outputs(entry, request, vec![solution, rc], errors)
}
