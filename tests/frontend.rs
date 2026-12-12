use std::io::Write;
use std::process::{Command, Output, Stdio};

fn invoke(args: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_sisalc"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

fn check(source: &str) {
    let out = invoke(&["--check", "-"], source);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stdout.is_empty());
}

fn reject(source: &str, diagnostic: &str) {
    let out = invoke(&["--check", "-"], source);
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    assert!(error.contains(diagnostic), "{error}");
}

#[test]
fn checks_example_from_disk() {
    let out = invoke(&["--check", "examples/dot_product.sis"], "");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn checks_nested_scopes_and_case_insensitive_names() {
    check(
        "% a comment with λ\nTYPE V = array [integer]; type W = V;
    FUNCTION F(A : W; n : INTEGER RETURNS integer)
      FOR i IN -1, N
        x := a[I]; y := for j in 1, i returns value of sum x * j end for;
      RETURNS VALUE OF SUM y + x END FOR
    END FUNCTION",
    );
}

#[test]
fn checks_let_bindings_in_definition_order() {
    check(
        "function f(a: array [integer] returns integer)
             let b := a; x := b[1];
             in (let x := 2 in x end let) + x end let
           end function",
    );
    for (body, diagnostic) in [
        (
            "let y := 1; Y := 2 in y end let",
            "duplicate definition of 'y'",
        ),
        (
            "let y := x; x := 3 in y end let",
            "'x' used before its definition",
        ),
        (
            "let x := x + 1 in x end let",
            "'x' used before its definition",
        ),
        ("(let y := x in y end let) + y", "unknown value 'y'"),
        ("let in x end let", "unexpected 'in'"),
    ] {
        reject(
            &format!("function f(x: integer returns integer) {body} end function"),
            diagnostic,
        );
    }
}

#[test]
fn checks_scalar_literals_and_boundaries() {
    check(
        "function f(returns integer) -2147483648 + 2147483647 end function
           function g(returns real) 1. + 1e2 * -2.5e-1 end function",
    );
    for literal in ["2147483648", "-2147483649", "9999999999999999999999"] {
        reject(
            &format!("function f(returns integer) {literal} end function"),
            "outside the i32 range",
        );
    }
    reject(
        "function f(returns real) 1e99 end function",
        "finite f32 range",
    );
}

#[test]
fn reports_syntax_errors_at_original_source_locations() {
    reject(
        "% unicode comment π\nfunction DOT(returns real) 1.0 end function",
        "-:2:10: error: unexpected 'DOT'",
    );
    reject(
        "function f(returns integer)\n @",
        "-:2:2: error: invalid character",
    );
    reject(
        "function f(returns integer) 0\n",
        "-:2:1: error: unexpected end of file",
    );
}

#[test]
fn rejects_name_and_type_errors() {
    for (source, error) in [
        (
            "type v = missing; function f(returns integer) 0 end function",
            "unknown type 'missing'",
        ),
        (
            "type v = integer; type V = real; function f(returns integer) 0 end function",
            "duplicate definition of 'v'",
        ),
        (
            "function f(returns integer) 0 end function function F(returns real) 1. end function",
            "duplicate function 'f'",
        ),
        (
            "function f(x, X: real returns real) x end function",
            "duplicate definition of 'x'",
        ),
        (
            "function f(x: real returns real) y end function",
            "unknown value 'y'",
        ),
        (
            "function f(x: real returns real) x * 2 end function",
            "* requires real, found integer",
        ),
        (
            "function f(returns integer) 2.0 end function",
            "function result requires integer, found real",
        ),
        (
            "function f(a: array [integer] returns integer) a[0.5] end function",
            "array index requires integer",
        ),
        (
            "function f(a: integer returns integer) a[0] end function",
            "'a' is not an array",
        ),
        (
            "function f(a: array [integer] returns integer) a * 1 end function",
            "requires scalar operands",
        ),
        (
            "function f(returns integer) for i in 1, 2.0 returns value of sum i end for end function",
            "upper bound requires integer",
        ),
        (
            "function f(returns integer) for i in 1, 2 i := 1 returns value of sum i end for end function",
            "duplicate definition of 'i'",
        ),
        (
            "function f(a: array [real] returns real) for i in 1, 2 returns value of sum a end for end function",
            "sum requires a scalar term",
        ),
        (
            "function f(returns integer) (for i in 1, 2 returns value of sum i end for) + i end function",
            "unknown value 'i'",
        ),
    ] {
        reject(source, error);
    }
}

#[test]
fn cli_reports_usage_and_missing_files() {
    assert!(invoke(&["--help"], "").status.success());
    assert!(!invoke(&["--check"], "").status.success());
    let out = invoke(&["--check", "examples/missing.sis"], "");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("examples/missing.sis"));
}

#[test]
fn emits_structured_ir_with_source_locations() {
    let out = invoke(&["--emit-mlir", "examples/dot_product.sis"], "");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ir = String::from_utf8(out.stdout).unwrap();
    assert!(ir.contains("func.func @sisal_dot_product("));
    assert!(ir.contains("scf.for"));
    assert!(ir.contains("memref.load"));
    assert!(ir.contains("loc(\"examples/dot_product.sis\":5:14)"));
    assert!(!ir.contains("memref.alloc"));
}

#[test]
fn squared_distance_materializes_one_temporary_between_two_loops() {
    let out = invoke(&["--emit-mlir", "examples/squared_distance.sis"], "");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ir = String::from_utf8(out.stdout).unwrap();
    assert_eq!(ir.matches("scf.for ").count(), 2);
    assert_eq!(ir.matches("memref.alloc(").count(), 1);
    assert_eq!(ir.matches("memref.dealloc ").count(), 1);
    assert_eq!(ir.matches("memref.store ").count(), 1);
}

#[test]
fn array_construction_preserves_rank_and_result_restrictions() {
    reject(
        "function f(a: array [real] returns real)
              let b := for i in 1, 2 returns array of a end for in 0. end let
            end function",
        "array of requires a scalar element",
    );
    reject(
        "function f(returns array [integer]) for i in 1, 2 returns array of i end for end function",
        "this subset supports scalar function results",
    );
    reject(
        "function f(returns integer) for i in 1, 2 returns array of i end for end function",
        "function result requires integer, found array [integer]",
    );
}

#[test]
fn invalid_module_emits_no_partial_ir() {
    let out = invoke(
        &["--emit-mlir", "-"],
        "function ok(returns integer) 1 end function\nfunction bad(returns real) unknown end function",
    );
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown value 'unknown'"));
}
