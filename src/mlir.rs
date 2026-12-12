//! Textual MLIR for the ordered CPU baseline. A rank-one array travels as a
//! memref plus its logical lower bound, including across local bindings.
use crate::ast::{Operator, Scalar};
use crate::ir::{Block, Function, Instruction, Operation, RangeLoop, Type, Value};
use std::fmt::{self, Write};
use std::path::Path;

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%v{}", self.id)
    }
}

fn element(value: Value) -> &'static str {
    match value.ty {
        Type::Scalar(Scalar::Integer) | Type::Array(Scalar::Integer) => "i32",
        Type::Scalar(Scalar::Real) | Type::Array(Scalar::Real) => "f32",
    }
}

pub(crate) fn emit(functions: &[Function<'_>], path: &Path, source: &str) -> String {
    let mut filename = String::new();
    for &byte in path.as_os_str().as_encoded_bytes() {
        match byte {
            b' '..=b'~' if byte != b'"' && byte != b'\\' => filename.push(char::from(byte)),
            _ => write!(filename, "\\{byte:02X}").expect("writing to a string"),
        }
    }
    let mut writer = Writer {
        text: String::from("module {\n"),
        depth: 1,
        filename,
        lines: std::iter::once(0)
            .chain(source.match_indices('\n').map(|(i, _)| i + 1))
            .collect(),
    };
    for function in functions {
        writer.function(function);
    }
    writer.text.push_str("}\n");
    writer.text
}

struct Writer {
    text: String,
    depth: usize,
    filename: String,
    lines: Vec<usize>,
}

impl Writer {
    fn line(&mut self, args: fmt::Arguments<'_>) {
        writeln!(self.text, "{:width$}{args}", "", width = self.depth * 2)
            .expect("writing to a string");
    }

    fn function(&mut self, f: &Function<'_>) {
        let mut params = Vec::new();
        for &param in &f.parameters {
            let ty = element(param);
            match param.ty {
                Type::Scalar(_) => params.push(format!("{param}: {ty}")),
                Type::Array(_) => {
                    params.push(format!("{param}: memref<?x{ty}>"));
                    params.push(format!("{param}_origin: i32"));
                }
            }
        }
        let result = f.body.result;
        let ty = element(result);
        self.line(format_args!(
            "func.func @sisal_{}({}) -> {ty} attributes {{llvm.emit_c_interface}} {{",
            f.name,
            params.join(", ")
        ));
        self.depth += 1;
        self.block(&f.body);
        self.line(format_args!("func.return {result} : {ty}"));
        self.depth -= 1;
        self.line(format_args!("}}"));
    }

    fn block(&mut self, block: &Block) {
        for instruction in &block.instructions {
            self.instruction(instruction);
        }
        // Functions and loop bodies return scalars. Each array created here
        // and its aliases have therefore had their last use in this block.
        for instruction in &block.instructions {
            if matches!(instruction.operation, Operation::ArrayOf(_)) {
                let array = instruction.result;
                self.line(format_args!(
                    "memref.dealloc {array} : memref<?x{}>",
                    element(array)
                ));
            }
        }
    }

    fn instruction(&mut self, inst: &Instruction) {
        let result = inst.result;
        let line = self.lines.partition_point(|&start| start <= inst.start);
        let column = inst.start - self.lines[line - 1] + 1;
        let loc = format!("loc(\"{}\":{line}:{column})", self.filename);
        match &inst.operation {
            Operation::Integer(n) => {
                self.line(format_args!("{result} = arith.constant {n} : i32 {loc}"))
            }
            Operation::Real(n) => self.line(format_args!(
                "{result} = arith.constant 0x{:08X} : f32 {loc}",
                n.to_bits()
            )),
            Operation::Binary(op, lhs, rhs) => {
                self.arithmetic(result, *op, *lhs, *rhs, &loc);
            }
            Operation::Load { array, index } => {
                let ty = element(*array);
                // Two i32 indices can differ by more than i32::MAX.
                self.line(format_args!(
                    "{result}_idx = arith.extsi {index} : i32 to i64"
                ));
                self.line(format_args!(
                    "{result}_lo = arith.extsi {array}_origin : i32 to i64"
                ));
                self.line(format_args!(
                    "{result}_off = arith.subi {result}_idx, {result}_lo : i64"
                ));
                self.line(format_args!("{result}_zero = arith.constant 0 : index"));
                self.line(format_args!(
                    "{result}_dim = memref.dim {array}, {result}_zero : memref<?x{ty}>"
                ));
                self.line(format_args!(
                    "{result}_len = arith.index_castui {result}_dim : index to i64"
                ));
                // A negative offset also fails this unsigned comparison.
                self.line(format_args!(
                    "{result}_ok = arith.cmpi ult, {result}_off, {result}_len : i64"
                ));
                self.line(format_args!(
                    "cf.assert {result}_ok, \"array index out of bounds\" {loc}"
                ));
                self.line(format_args!(
                    "{result}_pos = arith.index_cast {result}_off : i64 to index"
                ));
                self.line(format_args!(
                    "{result} = memref.load {array}[{result}_pos] : memref<?x{ty}> {loc}"
                ));
            }
            Operation::Sum(range) => self.sum(result, range, &loc),
            Operation::ArrayOf(range) => self.array_of(result, range, &loc),
        }
    }

    fn arithmetic(
        &mut self,
        dest: impl fmt::Display,
        op: Operator,
        lhs: impl fmt::Display,
        rhs: Value,
        loc: &str,
    ) {
        let op = match op {
            Operator::Add => "add",
            Operator::Subtract => "sub",
            Operator::Multiply => "mul",
        };
        if rhs.ty == Type::Scalar(Scalar::Real) {
            self.line(format_args!(
                "{dest} = arith.{op}f {lhs}, {rhs} : f32 {loc}"
            ));
            return;
        }
        // Every product, difference, and sum of two i32 operands fits in i64.
        self.line(format_args!("{dest}_a = arith.extsi {lhs} : i32 to i64"));
        self.line(format_args!("{dest}_b = arith.extsi {rhs} : i32 to i64"));
        self.line(format_args!(
            "{dest}_wide = arith.{op}i {dest}_a, {dest}_b : i64"
        ));
        self.line(format_args!(
            "{dest} = arith.trunci {dest}_wide : i64 to i32 {loc}"
        ));
        self.line(format_args!(
            "{dest}_check = arith.extsi {dest} : i32 to i64"
        ));
        self.line(format_args!(
            "{dest}_ok = arith.cmpi eq, {dest}_check, {dest}_wide : i64"
        ));
        self.line(format_args!(
            "cf.assert {dest}_ok, \"integer overflow\" {loc}"
        ));
    }

    fn range_bounds(&mut self, dest: Value, range: &RangeLoop) {
        // Widen before converting SISAL's inclusive upper bound to SCF's exclusive bound.
        self.line(format_args!(
            "{dest}_lo = arith.extsi {} : i32 to i64",
            range.lower
        ));
        self.line(format_args!(
            "{dest}_hi = arith.extsi {} : i32 to i64",
            range.upper
        ));
        self.line(format_args!("{dest}_one = arith.constant 1 : i64"));
        self.line(format_args!(
            "{dest}_end = arith.addi {dest}_hi, {dest}_one : i64"
        ));
    }

    fn range_body(&mut self, dest: Value, range: &RangeLoop) {
        self.line(format_args!(
            "{} = arith.trunci {dest}_iv : i64 to i32",
            range.index
        ));
        self.block(&range.body);
    }

    fn array_of(&mut self, dest: Value, range: &RangeLoop, loc: &str) {
        let ty = element(dest);
        self.range_bounds(dest, range);
        self.line(format_args!(
            "{dest}_nonempty = arith.cmpi slt, {dest}_lo, {dest}_end : i64"
        ));
        self.line(format_args!(
            "{dest}_span = arith.subi {dest}_end, {dest}_lo : i64"
        ));
        self.line(format_args!("{dest}_zero = arith.constant 0 : i64"));
        self.line(format_args!(
            "{dest}_count = arith.select {dest}_nonempty, {dest}_span, {dest}_zero : i64"
        ));
        self.line(format_args!(
            "{dest}_len = arith.index_cast {dest}_count : i64 to index"
        ));
        // An empty SISAL array has bounds [1, 0].
        self.line(format_args!(
            "{dest}_base = arith.select {dest}_nonempty, {dest}_lo, {dest}_one : i64"
        ));
        self.line(format_args!(
            "{dest}_origin = arith.trunci {dest}_base : i64 to i32"
        ));
        self.line(format_args!(
            "{dest} = memref.alloc({dest}_len) : memref<?x{ty}> {loc}"
        ));
        // The native allocator may return null for a zero-length allocation.
        self.line(format_args!(
            "{dest}_ptr = memref.extract_aligned_pointer_as_index {dest} : memref<?x{ty}> -> index"
        ));
        self.line(format_args!("{dest}_null = arith.constant 0 : index"));
        self.line(format_args!(
            "{dest}_allocated = arith.cmpi ne, {dest}_ptr, {dest}_null : index"
        ));
        self.line(format_args!(
            "{dest}_empty = arith.cmpi eq, {dest}_count, {dest}_zero : i64"
        ));
        self.line(format_args!(
            "{dest}_ok = arith.ori {dest}_allocated, {dest}_empty : i1"
        ));
        self.line(format_args!(
            "cf.assert {dest}_ok, \"array allocation failed\" {loc}"
        ));
        self.line(format_args!(
            "scf.for {dest}_iv = {dest}_lo to {dest}_end step {dest}_one : i64 {{"
        ));
        self.depth += 1;
        self.range_body(dest, range);
        self.line(format_args!(
            "{dest}_off = arith.subi {dest}_iv, {dest}_lo : i64"
        ));
        self.line(format_args!(
            "{dest}_pos = arith.index_cast {dest}_off : i64 to index"
        ));
        self.line(format_args!(
            "memref.store {}, {dest}[{dest}_pos] : memref<?x{ty}> {loc}",
            range.body.result
        ));
        self.depth -= 1;
        self.line(format_args!("}} {loc}"));
    }

    fn sum(&mut self, dest: Value, range: &RangeLoop, loc: &str) {
        let ty = element(dest);
        let float = dest.ty == Type::Scalar(Scalar::Real);
        let zero = if float { "0.0" } else { "0" };
        self.range_bounds(dest, range);
        self.line(format_args!("{dest}_zero = arith.constant {zero} : {ty}"));
        self.line(format_args!("{dest} = scf.for {dest}_iv = {dest}_lo to {dest}_end step {dest}_one iter_args({dest}_acc = {dest}_zero) -> ({ty}) : i64 {{"));
        self.depth += 1;
        self.range_body(dest, range);
        self.arithmetic(
            format_args!("{dest}_next"),
            Operator::Add,
            format_args!("{dest}_acc"),
            range.body.result,
            loc,
        );
        if float {
            // The first term starts a left reduction. Adding +0 would lose a singleton -0.
            self.line(format_args!(
                "{dest}_first = arith.cmpi eq, {dest}_iv, {dest}_lo : i64"
            ));
            self.line(format_args!(
                "{dest}_term = arith.select {dest}_first, {}, {dest}_next : {ty}",
                range.body.result
            ));
            self.line(format_args!("scf.yield {dest}_term : {ty}"));
        } else {
            self.line(format_args!("scf.yield {dest}_next : {ty}"));
        }
        self.depth -= 1;
        self.line(format_args!("}} {loc}"));
    }
}
