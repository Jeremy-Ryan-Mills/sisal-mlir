use crate::ast::*;
use crate::diagnostic::Diagnostic;
use std::collections::{HashMap, HashSet, hash_map::Entry};
use std::fmt;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Type {
    Scalar(Scalar),
    Array(Scalar),
}

impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Integer => "integer",
            Self::Real => "real",
        })
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar(scalar) => write!(f, "{scalar}"),
            Self::Array(element) => write!(f, "array [{element}]"),
        }
    }
}

type Names<'a> = HashMap<&'a str, Type>;

fn declare<'a>(names: &mut Names<'a>, name: Name<'a>, ty: Type) -> Result<(), Diagnostic> {
    match names.entry(name.text) {
        Entry::Vacant(slot) => {
            slot.insert(ty);
            Ok(())
        }
        Entry::Occupied(_) => Err(Diagnostic::new(
            name.start,
            format!("duplicate definition of '{}'", name.text),
        )),
    }
}

fn resolve(spec: &TypeSpec<'_>, aliases: &Names<'_>) -> Result<Type, Diagnostic> {
    match spec {
        TypeSpec::Scalar(scalar) => Ok(Type::Scalar(*scalar)),
        TypeSpec::Alias(name) => aliases
            .get(name.text)
            .copied()
            .ok_or_else(|| Diagnostic::new(name.start, format!("unknown type '{}'", name.text))),
        TypeSpec::Array(start, element) => match resolve(element, aliases)? {
            Type::Scalar(scalar) => Ok(Type::Array(scalar)),
            Type::Array(_) => Err(Diagnostic::new(
                *start,
                "this subset supports rank-one arrays",
            )),
        },
    }
}

pub(crate) fn program(program: &Program<'_>) -> Result<(), Diagnostic> {
    let mut aliases = Names::new();
    for (name, spec) in &program.aliases {
        let ty = resolve(spec, &aliases)?;
        declare(&mut aliases, *name, ty)?;
    }
    let mut functions = HashSet::new();
    for f in &program.functions {
        if !functions.insert(f.name.text) {
            return Err(Diagnostic::new(
                f.name.start,
                format!("duplicate function '{}'", f.name.text),
            ));
        }
        let mut params = Names::new();
        for group in &f.parameters {
            let ty = resolve(&group.ty, &aliases)?;
            for name in &group.names {
                declare(&mut params, *name, ty)?;
            }
        }
        let result = resolve(&f.result, &aliases)?;
        if let Type::Array(_) = result {
            return Err(Diagnostic::new(
                f.name.start,
                "this subset supports scalar function results",
            ));
        }
        expect(&f.body, &mut vec![params], result, "function result")?;
    }
    Ok(())
}

fn lookup(name: Name<'_>, scopes: &[Names<'_>]) -> Result<Type, Diagnostic> {
    scopes
        .iter()
        .rev()
        .find_map(|names| names.get(name.text))
        .copied()
        .ok_or_else(|| Diagnostic::new(name.start, format!("unknown value '{}'", name.text)))
}

fn expect<'a>(
    expr: &Expr<'a>,
    scopes: &mut Vec<Names<'a>>,
    expected: Type,
    context: &str,
) -> Result<(), Diagnostic> {
    let actual = expression(expr, scopes)?;
    if expected == actual {
        Ok(())
    } else {
        Err(Diagnostic::new(
            expr.start,
            format!("{context} requires {expected}, found {actual}"),
        ))
    }
}

fn expression<'a>(expr: &Expr<'a>, scopes: &mut Vec<Names<'a>>) -> Result<Type, Diagnostic> {
    let integer = Type::Scalar(Scalar::Integer);
    match &expr.kind {
        ExprKind::Number {
            digits,
            scalar,
            negative,
        } => {
            match scalar {
                Scalar::Integer => {
                    digits
                        .parse::<i64>()
                        .ok()
                        .and_then(|v| i32::try_from(if *negative { -v } else { v }).ok())
                        .ok_or_else(|| {
                            Diagnostic::new(expr.start, "integer literal is outside the i32 range")
                        })?;
                }
                Scalar::Real => {
                    digits
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| {
                            Diagnostic::new(
                                expr.start,
                                "real literal is outside the finite f32 range",
                            )
                        })?;
                }
            }
            Ok(Type::Scalar(*scalar))
        }
        ExprKind::Variable(name) => lookup(*name, scopes),
        ExprKind::Index(name, index) => {
            let Type::Array(element) = lookup(*name, scopes)? else {
                return Err(Diagnostic::new(
                    name.start,
                    format!("'{}' is not an array", name.text),
                ));
            };
            expect(index, scopes, integer, "array index")?;
            Ok(Type::Scalar(element))
        }
        ExprKind::Binary(left, op, right) => {
            let ty = expression(left, scopes)?;
            let operator = match op {
                Operator::Add => "+",
                Operator::Subtract => "-",
                Operator::Multiply => "*",
            };
            if let Type::Array(_) = ty {
                return Err(Diagnostic::new(
                    left.start,
                    format!("operator '{operator}' requires scalar operands"),
                ));
            }
            expect(right, scopes, ty, operator)?;
            Ok(ty)
        }
        ExprKind::Sum(sum) => {
            expect(&sum.lower, scopes, integer, "lower bound")?;
            expect(&sum.upper, scopes, integer, "upper bound")?;
            scopes.push(HashMap::from([(sum.index.text, integer)]));
            for (name, value) in &sum.bindings {
                let ty = expression(value, scopes)?;
                declare(scopes.last_mut().expect("loop scope"), *name, ty)?;
            }
            let ty = expression(&sum.term, scopes)?;
            scopes.pop();
            match ty {
                Type::Scalar(_) => Ok(ty),
                Type::Array(_) => Err(Diagnostic::new(
                    sum.term.start,
                    "sum requires a scalar term",
                )),
            }
        }
    }
}
