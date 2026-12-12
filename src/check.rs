use crate::ast::{
    Expr, ExprKind, ForExpr, Function, LoopReturn, Name, Operator, Program, Scalar, TypeSpec,
};
use crate::diagnostic::Diagnostic;
use crate::ir::{self, Block, Instruction, Operation, Type, Value};
use std::collections::{HashMap, HashSet, hash_map::Entry};

type Names<'a, T> = HashMap<&'a str, T>;
const INTEGER: Type = Type::Scalar(Scalar::Integer);

fn declare<'a, T>(names: &mut Names<'a, T>, name: Name<'a>, value: T) -> Result<(), Diagnostic> {
    match names.entry(name.text) {
        Entry::Vacant(slot) => {
            slot.insert(value);
            Ok(())
        }
        Entry::Occupied(_) => Err(Diagnostic::new(
            name.start,
            format!("duplicate definition of '{}'", name.text),
        )),
    }
}

fn resolve(spec: &TypeSpec<'_>, aliases: &Names<'_, Type>) -> Result<Type, Diagnostic> {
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

pub(crate) fn program<'a>(program: &Program<'a>) -> Result<Vec<ir::Function<'a>>, Diagnostic> {
    let mut aliases = Names::new();
    for (name, spec) in &program.aliases {
        let ty = resolve(spec, &aliases)?;
        declare(&mut aliases, *name, ty)?;
    }
    let mut names = HashSet::new();
    program
        .functions
        .iter()
        .map(|function| {
            if !names.insert(function.name.text) {
                return Err(Diagnostic::new(
                    function.name.start,
                    format!("duplicate function '{}'", function.name.text),
                ));
            }
            check_function(function, &aliases)
        })
        .collect()
}

fn check_function<'a>(
    f: &Function<'a>,
    aliases: &Names<'_, Type>,
) -> Result<ir::Function<'a>, Diagnostic> {
    let mut params = Names::new();
    let mut parameters = Vec::new();
    for group in &f.parameters {
        let ty = resolve(&group.ty, aliases)?;
        for name in &group.names {
            let value = Value {
                id: parameters.len(),
                ty,
            };
            declare(&mut params, *name, Some(value))?;
            parameters.push(value);
        }
    }
    let ty = resolve(&f.result, aliases)?;
    if let Type::Array(_) = ty {
        return Err(Diagnostic::new(
            f.name.start,
            "this subset supports scalar function results",
        ));
    }
    let mut checker = Checker {
        next_id: parameters.len(),
        scopes: vec![params],
    };
    let mut instructions = Vec::new();
    let result = checker.expect(&f.body, &mut instructions, ty, "function result")?;
    Ok(ir::Function {
        name: f.name.text,
        parameters,
        body: Block {
            instructions,
            result,
        },
    })
}

struct Checker<'a> {
    next_id: usize,
    scopes: Vec<Names<'a, Option<Value>>>,
}

impl<'a> Checker<'a> {
    fn value(&mut self, ty: Type) -> Value {
        let value = Value {
            id: self.next_id,
            ty,
        };
        self.next_id += 1;
        value
    }

    fn lookup(&self, name: Name<'_>) -> Result<Value, Diagnostic> {
        let binding = self
            .scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(name.text))
            .ok_or_else(|| Diagnostic::new(name.start, format!("unknown value '{}'", name.text)))?;
        binding.ok_or_else(|| {
            Diagnostic::new(
                name.start,
                format!("'{}' used before its definition", name.text),
            )
        })
    }

    fn expect(
        &mut self,
        expr: &Expr<'a>,
        block: &mut Vec<Instruction>,
        expected: Type,
        context: &str,
    ) -> Result<Value, Diagnostic> {
        let value = self.expression(expr, block)?;
        if value.ty == expected {
            Ok(value)
        } else {
            Err(Diagnostic::new(
                expr.start,
                format!("{context} requires {expected}, found {}", value.ty),
            ))
        }
    }

    fn range_loop(
        &mut self,
        expr: &ForExpr<'a>,
        block: &mut Vec<Instruction>,
    ) -> Result<(Type, Operation), Diagnostic> {
        let lower = self.expect(&expr.lower, block, INTEGER, "lower bound")?;
        let upper = self.expect(&expr.upper, block, INTEGER, "upper bound")?;
        let index = self.value(INTEGER);
        self.scopes
            .push(HashMap::from([(expr.index.text, Some(index))]));
        let mut instructions = Vec::new();
        for (name, binding) in &expr.bindings {
            let value = self.expression(binding, &mut instructions)?;
            declare(
                self.scopes.last_mut().expect("loop scope"),
                *name,
                Some(value),
            )?;
        }
        let term = self.expression(&expr.term, &mut instructions)?;
        self.scopes.pop();
        let Type::Scalar(element) = term.ty else {
            let message = match expr.returns {
                LoopReturn::Sum => "sum requires a scalar term",
                LoopReturn::Array => "array of requires a scalar element in this rank-one subset",
            };
            return Err(Diagnostic::new(expr.term.start, message));
        };
        let range = ir::RangeLoop {
            index,
            lower,
            upper,
            body: Block {
                instructions,
                result: term,
            },
        };
        Ok(match expr.returns {
            LoopReturn::Sum => (term.ty, Operation::Sum(range)),
            LoopReturn::Array => (Type::Array(element), Operation::ArrayOf(range)),
        })
    }

    fn expression(
        &mut self,
        expr: &Expr<'a>,
        block: &mut Vec<Instruction>,
    ) -> Result<Value, Diagnostic> {
        let (ty, operation) = match &expr.kind {
            ExprKind::Number {
                digits,
                scalar,
                negative,
            } => {
                let op = match scalar {
                    Scalar::Integer => {
                        let n = digits
                            .parse::<i64>()
                            .ok()
                            .and_then(|v| i32::try_from(if *negative { -v } else { v }).ok())
                            .ok_or_else(|| {
                                Diagnostic::new(
                                    expr.start,
                                    "integer literal is outside the i32 range",
                                )
                            })?;
                        Operation::Integer(n)
                    }
                    Scalar::Real => {
                        let n = digits
                            .parse::<f32>()
                            .ok()
                            .filter(|v| v.is_finite())
                            .ok_or_else(|| {
                                Diagnostic::new(
                                    expr.start,
                                    "real literal is outside the finite f32 range",
                                )
                            })?;
                        Operation::Real(if *negative { -n } else { n })
                    }
                };
                (Type::Scalar(*scalar), op)
            }
            ExprKind::Variable(name) => return self.lookup(*name),
            ExprKind::Index(name, index) => {
                let array = self.lookup(*name)?;
                let Type::Array(element) = array.ty else {
                    return Err(Diagnostic::new(
                        name.start,
                        format!("'{}' is not an array", name.text),
                    ));
                };
                let index = self.expect(index, block, INTEGER, "array index")?;
                (Type::Scalar(element), Operation::Load { array, index })
            }
            ExprKind::Binary(left, op, right) => {
                let lhs = self.expression(left, block)?;
                let operator = match op {
                    Operator::Add => "+",
                    Operator::Subtract => "-",
                    Operator::Multiply => "*",
                };
                if let Type::Array(_) = lhs.ty {
                    return Err(Diagnostic::new(
                        left.start,
                        format!("operator '{operator}' requires scalar operands"),
                    ));
                }
                let rhs = self.expect(right, block, lhs.ty, operator)?;
                (lhs.ty, Operation::Binary(*op, lhs, rhs))
            }
            ExprKind::Let { bindings, body } => {
                // A let name shadows its outer binding throughout the block,
                // including its own initializer and preceding definitions.
                let mut locals = Names::new();
                for (name, _) in bindings {
                    declare(&mut locals, *name, None)?;
                }
                self.scopes.push(locals);
                for (name, expr) in bindings {
                    let value = self.expression(expr, block)?;
                    self.scopes
                        .last_mut()
                        .expect("let scope")
                        .insert(name.text, Some(value));
                }
                let result = self.expression(body, block);
                self.scopes.pop();
                return result;
            }
            ExprKind::For(expr) => self.range_loop(expr, block)?,
        };
        let result = self.value(ty);
        block.push(Instruction {
            result,
            start: expr.start,
            operation,
        });
        Ok(result)
    }
}
