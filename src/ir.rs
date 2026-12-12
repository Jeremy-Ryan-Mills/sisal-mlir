//! Resolved, typed operations. Bindings share their defining value, and array
//! values retain their logical origin until the target computes an offset.
use crate::ast::{Operator, Scalar};
use std::fmt;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Type {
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

#[derive(Clone, Copy)]
pub(crate) struct Value {
    pub id: usize,
    pub ty: Type,
}

pub(crate) struct Function<'a> {
    pub name: &'a str,
    pub parameters: Vec<Value>,
    pub body: Block,
}

pub(crate) struct Block {
    pub instructions: Vec<Instruction>,
    pub result: Value,
}

pub(crate) struct Instruction {
    pub result: Value,
    pub start: usize,
    pub operation: Operation,
}

pub(crate) enum Operation {
    Integer(i32),
    Real(f32),
    Binary(Operator, Value, Value),
    Load { array: Value, index: Value },
    Sum(RangeLoop),
    ArrayOf(RangeLoop),
}

pub(crate) struct RangeLoop {
    pub index: Value,
    pub lower: Value,
    pub upper: Value,
    pub body: Block,
}
