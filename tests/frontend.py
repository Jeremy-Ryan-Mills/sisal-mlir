import pathlib
import subprocess
import sys
import unittest

COMPILER = str(pathlib.Path(sys.argv.pop(1)).resolve())


def invoke(args, source=""):
    return subprocess.run([COMPILER, *args], input=source, capture_output=True, text=True)


ACCEPTED = [
    "function f(x: integer returns integer) -x end function",
    "function f(returns array [integer]) for i in 1, 2 returns array of i end for end function",
    (
        "% a comment with λ\nTYPE V = array [integer]; type W = V;\n    FUNCTION F(A : "
        "W; n : INTEGER RETURNS integer)\n      FOR i IN -1, N\n        x := a[I]; y :="
        " for j in 1, i returns value of sum x * j end for;\n      RETURNS VALUE OF "
        "SUM y + x END FOR\n    END FUNCTION"
    ),
    (
        "function f(a: array [integer] returns integer)\n             let b := a; x :="
        " b[1];\n             in (let x := 2 in x end let) + x end let\n           end "
        "function"
    ),
    (
        "function f(returns integer) -2147483648 + 2147483647 end function"
        "\n           function g(returns real) 1. + 1e2 * -2.5e-1 end function"
    ),
    (
        "function f(returns real) 1E2 + -1e-99 end function"
    ),
    (
        "function f(returns integer) (2 + 3) * 4 - 5 - 6 end function"
    ),
]

REJECTED = [
    (
        "function f(x: integer returns integer) let y := 1; Y := 2 in y end let end "
        "function",
        "duplicate definition of 'y'",
    ),
    (
        "function f(x: integer returns integer) let y := x; x := 3 in y end let end "
        "function",
        "'x' used before its definition",
    ),
    (
        "function f(x: integer returns integer) let x := x + 1 in x end let end "
        "function",
        "'x' used before its definition",
    ),
    (
        "function f(x: integer returns integer) (let y := x in y end let) + y end "
        "function",
        "unknown value 'y'",
    ),
    (
        "function f(x: integer returns integer) let in x end let end function",
        "unexpected 'in'",
    ),
    (
        "function f(returns real) 1e99 end function",
        "finite f32 range",
    ),
    (
        "% unicode comment π\nfunction DOT(returns real) 1.0 end function",
        "-:2:10: error: unexpected 'DOT'",
    ),
    (
        "function f(returns integer)\n @",
        "-:2:2: error: invalid character",
    ),
    (
        "function f(returns integer) 0\n",
        "-:2:1: error: unexpected end of file",
    ),
    (
        "type v = missing; function f(returns integer) 0 end function",
        "unknown type 'missing'",
    ),
    (
        "type v = integer; type V = real; function f(returns integer) 0 end function",
        "duplicate definition of 'v'",
    ),
    (
        "function f(returns integer) 0 end function function F(returns real) 1. end "
        "function",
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
        "function f(returns integer) for i in 1, 2.0 returns value of sum i end for "
        "end function",
        "upper bound requires integer",
    ),
    (
        "function f(returns integer) for i in 1, 2 i := 1 returns value of sum i end "
        "for end function",
        "duplicate definition of 'i'",
    ),
    (
        "function f(a: array [real] returns real) for i in 1, 2 returns value of sum "
        "a end for end function",
        "sum requires a scalar term",
    ),
    (
        "function f(returns integer) (for i in 1, 2 returns value of sum i end for) +"
        " i end function",
        "unknown value 'i'",
    ),
    (
        "function f(a: array [real] returns real)\n              let b := for i in 1, "
        "2 returns array of a end for in 0. end let\n            end function",
        "array of requires a scalar element",
    ),
    ("function f(returns array [integer]) 1 end function",
     "function result requires array [integer], found integer"),
    (
        "function f(returns integer) for i in 1, 2 returns array of i end for end "
        "function",
        "function result requires integer, found array [integer]",
    ),
    (
        "function f(returns integer) 2147483648 end function",
        "outside the i32 range",
    ),
    (
        "function f(returns integer) -2147483649 end function",
        "outside the i32 range",
    ),
    (
        "function f(returns integer) 9999999999999999999999 end function",
        "outside the i32 range",
    ),
    (
        "type v = array [array [real]]; function f(returns integer) 0 end function",
        "rank-one arrays",
    ),
    (
        "function aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa(returns integer) 0 end function",
        "identifiers up to 31",
    ),
    (
        "function f(returns real) .5 end function",
        "invalid character",
    ),
    (
        "function f(returns real) 1e+ end function",
        "unexpected 'e'",
    ),
    (
        "function f(returns integer) let x := 1 y := 2 in x end let end function",
        "unexpected 'y'",
    ),
    (
        "",
        "unexpected end of file",
    ),
]


class FrontendTests(unittest.TestCase):
    def test_accepted_programs(self):
        for source in ACCEPTED:
            with self.subTest(source=source):
                result = invoke(["--check", "-"], source)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, "")

    def test_rejected_programs(self):
        for source, message in REJECTED:
            with self.subTest(source=source):
                result = invoke(["--check", "-"], source)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn(message, result.stderr)

    def test_calls(self):
        for mode in ["--check", "--emit-sisal", "--emit-mlir", "--emit-llvm"]:
            with self.subTest(mode=mode):
                result = invoke([mode, "tests/native/calls.sis"])
                self.assertEqual(result.returncode, 0, result.stderr)
        result = invoke(["--emit-sisal", "-"],
                        "function f(x,y:integer returns integer) x+y end function\n"
                        "function g(returns integer) F(1, f(2,3)) end function")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("call @sisal_f"), 2)
        self.assertIn('loc("-":2:29)', result.stdout)

    def test_invalid_calls(self):
        integer = "function f(x: integer returns integer) x end function "
        array = "function f(x: array [real] returns real) x[0] end function "
        cases = [
            ("function g(returns integer)\n missing(1) end function",
             "-:2:2: error: unknown function 'missing'"),
            (integer + "function g(returns integer) f() end function", "expects 1 arguments, found 0"),
            (integer + "function g(returns integer) f(1,2) end function", "expects 1 arguments, found 2"),
            (integer + "function g(returns integer) f(1.0) end function", "argument 1 to 'f' requires integer, found real"),
            (integer + "function g(returns real) f(1) end function", "function result requires real, found integer"),
            (integer + "function g(returns integer) f(1,) end function", "unexpected ')'"),
            (array + "function g(returns real) f(1.0) end function", "requires array [real], found real"),
            (array + "function g(a: array [integer] returns real) f(a) end function", "requires array [real], found array [integer]"),
            ("function g(returns integer) f(1) end function " + integer, "unknown function 'f'"),
            ("forward function f(x: real returns integer) " + integer, "does not match its forward declaration"),
            ("forward function f(x: integer returns real) " + integer, "does not match its forward declaration"),
            ("forward function f(returns integer) " + integer, "does not match its forward declaration"),
            ("forward function f(x: integer returns integer) forward function F(y: integer returns integer) " + integer,
             "duplicate forward declaration of 'f'"),
            ("forward function missing(returns integer) " + integer, "forward function 'missing' has no definition"),
            ("forward function f(x,X: integer returns integer) " + integer, "duplicate definition of 'x'"),
        ]
        for source, message in cases:
            with self.subTest(source=source):
                result = invoke(["--emit-llvm", "-"], source)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn(message, result.stderr)

    def test_conditionals(self):
        for mode in ["--check", "--emit-sisal", "--emit-mlir", "--emit-llvm"]:
            for source in ["tests/native/conditionals.sis", "examples/relu_sum.sis"]:
                with self.subTest(mode=mode, source=source):
                    result = invoke([mode, source])
                    self.assertEqual(result.returncode, 0, result.stderr)
        result = invoke(["--emit-sisal", "examples/relu_sum.sis"])
        self.assertIn("scf.if", result.stdout)
        self.assertIn('loc("examples/relu_sum.sis":2:5)', result.stdout)

    def test_invalid_conditionals(self):
        cases = [
            ("if 1 then 2 else 3 end if", "if condition requires boolean, found integer"),
            ("if true then 2 else 3.0 end if", "else branch requires integer, found real"),
            ("if true then 2 elseif 0 then 3 else 4 end if", "if condition requires boolean"),
            ("if true then 2 end if", "expected else"),
            ("if true 2 else 3 end if", "expected then"),
            ("if true then let x := 2 in x end let else x end if", "unknown value 'x'"),
            ("if true then for i in 1, 2 returns array of i end for else 0 end if", "scalar conditional results"),
            ("if 1 < 2.0 then 1 else 0 end if", "comparison requires integer, found real"),
            ("if true < false then 1 else 0 end if", "ordered comparison requires numeric operands"),
            ("if true + false then 1 else 0 end if", "requires numeric operands"),
            ("if (for i in 1,2 returns array of i end for) = 1 then 1 else 0 end if", "comparison requires scalar operands"),
            ("for i in 1, 2 returns value of sum true end for", "sum requires a numeric term"),
            ("let a := for i in 1, 2 returns array of true end for in 0 end let", "numeric array elements"),
        ]
        for body, message in cases:
            with self.subTest(body=body):
                result = invoke(["--emit-llvm", "-"], f"function f(returns integer) {body} end function")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn(message, result.stderr)
        result = invoke(["--check", "-"], "function f(a: array [boolean] returns boolean) a[0] end function")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("numeric array elements", result.stderr)

    def test_math_functions(self):
        source = "function f(x: real returns real)\n  SQRT(Exp(x)) end function"
        for mode in ["--emit-sisal", "--emit-mlir"]:
            result = invoke([mode, "-"], source)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("math.exp", result.stdout)
            self.assertIn("math.sqrt", result.stdout)
            self.assertIn('loc("-":2:8)', result.stdout)
            self.assertIn('loc("-":2:3)', result.stdout)
        result = invoke(["--emit-llvm", "-"], source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("call float @llvm.exp.f32", result.stdout)
        self.assertIn("call float @llvm.sqrt.f32", result.stdout)

        source = ("function f(a: array [real]; n: integer returns real)\n"
                  "let b := for i in 1,n returns array of exp(a[i]) end for\n"
                  "in for i in 1,n returns value of sum sqrt(b[i]) end for end let end function")
        result = invoke(["-O1", "--emit-mlir", "-"], source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("scf.for "), 1)
        self.assertNotIn("memref.alloc(", result.stdout)

    def test_user_math_functions_take_precedence(self):
        source = ("forward function sqrt(x: integer returns integer)\n"
                  "function exp(x: integer returns integer) x + 1 end function\n"
                  "function f(returns integer) sqrt(exp(3)) end function\n"
                  "function sqrt(x: integer returns integer) x * 2 end function")
        result = invoke(["--emit-sisal", "-"], source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("call @sisal_exp", result.stdout)
        self.assertIn("call @sisal_sqrt", result.stdout)
        self.assertNotIn("math.", result.stdout)

    def test_invalid_math_calls(self):
        for expression, message in [
            ("sqrt()", "expects 1 arguments, found 0"),
            ("exp(1.0, 2.0)", "expects 1 arguments, found 2"),
            ("sqrt(1)", "argument 1 to 'sqrt' requires real, found integer"),
            ("exp(true)", "argument 1 to 'exp' requires real, found boolean"),
            ("sqrt(a)", "argument 1 to 'sqrt' requires real, found array [real]"),
        ]:
            with self.subTest(expression=expression):
                source = f"function f(a: array [real] returns real) {expression} end function"
                result = invoke(["--emit-llvm", "-"], source)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn(message, result.stderr)

    def test_extrema(self):
        def program(name, term):
            return ("function f(a: array [real]; lo, hi: integer returns real)\n"
                    f"  for i in lo, hi returns value of {name} {term} end for end function")

        for name, operation in [("greatest", "arith.maximumf"), ("least", "arith.minimumf")]:
            result = invoke(["--emit-sisal", "-"], program(name, "a[i]"))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f'"sisal.ordered_{name}"', result.stdout)
            result = invoke(["-O1", "--emit-mlir", "-"], program(name, "a[i]"))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(operation, result.stdout)
            self.assertIn('loc("-":2:3)', result.stdout)
            for term, message in [("a", "a scalar term"), ("true", "a numeric term")]:
                result = invoke(["--emit-llvm", "-"], program(name, term))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"{name} requires {message}", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_extrema_fusion(self):
        for element, name, term, operation in [
            ("real", "greatest", "a[i] * a[i]", "arith.maximumf"),
            ("real", "least", "-a[i]", "arith.minimumf"),
            ("integer", "greatest", "a[i]", "arith.maxsi"),
            ("integer", "least", "a[i]", "arith.minsi"),
        ]:
            source = (f"function f(a: array [{element}]; lo, hi: integer returns {element})\n"
                      f"  let b := for i in lo, hi returns array of {term} end for\n"
                      f"  in for i in lo, hi returns value of {name} b[i] end for end let end function")
            for mode, loops in [("-O0", 2), ("-O1", 1)]:
                with self.subTest(element=element, name=name, mode=mode):
                    result = invoke([mode, "--emit-mlir", "-"], source)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.count("scf.for "), loops)
                    self.assertEqual(result.stdout.count("memref.alloc("), loops - 1)
                    self.assertEqual(result.stdout.count("memref.dealloc "), loops - 1)
                    self.assertIn(operation, result.stdout)
                    self.assertIn('loc("-":2:', result.stdout)
                    self.assertIn('loc("-":3:6)', result.stdout)

    def test_real_division(self):
        source = ("function f(a: array [real]; n: integer; y: real returns real)\n"
                  "let b := for i in 1,n returns array of a[i] / y end for\n"
                  "in for i in 1,n returns value of sum b[i] end for end let end function")
        for mode, loops in [("-O0", 2), ("-O1", 1)]:
            result = invoke([mode, "--emit-mlir", "-"], source)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count("scf.for "), loops)
            self.assertIn("arith.divf", result.stdout)
            self.assertIn("real division by zero", result.stdout)
            self.assertIn('loc("-":2:40)', result.stdout)
        for expression, message in [
            ("1 / 2", "only for real operands"),
            ("1 / 2.0", "only for real operands"),
            ("1.0 / 2", "/ requires real, found integer"),
            ("true / false", "requires numeric operands"),
            ("a / 2.0", "requires scalar operands"),
            ("1.0 /", "expected expression"),
        ]:
            source = f"function f(a: array [real] returns real) {expression} end function"
            result = invoke(["--emit-llvm", "-"], source)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(message, result.stderr)
            self.assertEqual(result.stdout, "")

    def test_unary_expressions(self):
        for body, type_name in [("--(2+3)", "integer"), ("~~true", "boolean"),
                                ("-2147483648", "integer"), ("-(1.0)", "real"),
                                ("-if true then 1 else 2 end if", "integer")]:
            with self.subTest(body=body):
                result = invoke(["--emit-llvm", "-"], f"function f(returns {type_name}) {body} end function")
                self.assertEqual(result.returncode, 0, result.stderr)
        for body, message in [("-true", "unary '-' requires a numeric scalar"),
                              ("~1", "operator '~' requires boolean"),
                              ("-(for i in 1,2 returns array of i end for)", "unary '-' requires a numeric scalar"),
                              ("-2147483649", "outside the i32 range")]:
            with self.subTest(body=body):
                result = invoke(["--emit-llvm", "-"], f"function f(returns integer) {body} end function")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn(message, result.stderr)
        source = ("function f(a:array [real];n:integer returns real) "
                  "let b:=for i in 1,n returns array of -a[i] end for "
                  "in for i in 1,n returns value of sum -b[i] end for end let end function")
        result = invoke(["-O1", "--emit-mlir", "-"], source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("scf.for "), 1)
        self.assertNotIn("memref.alloc", result.stdout)

    def test_array_results(self):
        source = ("function build(returns array [integer]) "
                  "for i in -2,0 returns array of i end for end function\n"
                  "function read(returns integer) let a := build() in a[-1] end let end function")
        header = invoke(["--emit-header", "-"], source)
        self.assertEqual(header.returncode, 0, header.stderr)
        self.assertIn("void _mlir_ciface_sisal_build(sisal_result_i32 *result);", header.stdout)
        self.assertIn("int32_t _mlir_ciface_sisal_read(void);", header.stdout)
        for mode in ["-O0", "-O1"]:
            result = invoke([mode, "--emit-mlir", "examples/relu.sis"])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("-> (memref<?xf32>, i32)", result.stdout)
            self.assertEqual(result.stdout.count("memref.alloc("), 1)
            self.assertNotIn("memref.dealloc", result.stdout)
            self.assertNotIn("memref.copy", result.stdout)
            result = invoke([mode, "--emit-mlir", "-"], source)
            self.assertEqual(result.returncode, 0, result.stderr)
            build, read = result.stdout.split("func.func @sisal_read(")
            self.assertNotIn("memref.dealloc", build)
            self.assertEqual(read.count("memref.dealloc"), 1)
        for body, message in [
            ("function f(returns array [real]) build() end function",
             "function result requires array [real], found array [integer]"),
            ("function f(returns real) build() end function",
             "function result requires real, found array [integer]"),
        ]:
            failure = invoke(["--emit-obj", "-"], source + "\n" + body)
            self.assertNotEqual(failure.returncode, 0)
            self.assertEqual(failure.stdout, "")
            self.assertIn(message, failure.stderr)

    def test_c_header(self):
        source = ("function mixed(a:array [real];n:integer;b:array [integer];flag:boolean returns boolean) flag end function "
                  "function empty(returns real) 0.0 end function")
        expected = ("bool _mlir_ciface_sisal_mixed(const sisal_array_f32 *arg0, int32_t arg0_origin, "
                    "int32_t arg1, const sisal_array_i32 *arg2, int32_t arg2_origin, bool arg3);")
        for optimization in ["-O0", "-O1"]:
            with self.subTest(optimization=optimization):
                result = subprocess.run([COMPILER, optimization, "--emit-header", "-"],
                                        input=source, env={"PATH": ""}, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(expected, result.stdout)
                self.assertIn("float _mlir_ciface_sisal_empty(void);", result.stdout)
        result = invoke(["--emit-header", "-"],
                        "forward function f(x:integer returns integer) "
                        "function f(y:integer returns integer) y end function")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("_mlir_ciface_sisal_f("), 1)

    def test_cli(self):
        help_text = invoke(["--help"])
        self.assertEqual(help_text.returncode, 0)
        self.assertIn("--parallel", help_text.stdout)
        version = invoke(["--version"])
        self.assertEqual(version.returncode, 0)
        self.assertIn("LLVM 18.1.3", version.stdout)
        for args in [[], ["--check"], ["--unknown", "-"], ["--check", "-", "extra"],
                     ["-O2", "--check", "-"], ["-O1"], ["--parallel", "--parallel", "--check", "-"],
                     ["-O0", "--parallel", "-O1", "--check", "-"]]:
            self.assertNotEqual(invoke(args).returncode, 0)
        missing = invoke(["--check", "examples/missing.sis"])
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("examples/missing.sis", missing.stderr)

    def emit(self, path):
        result = invoke(["--emit-mlir", path])
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_dot_product(self):
        result = invoke(["--check", "examples/dot_product.sis"])
        self.assertEqual(result.returncode, 0, result.stderr)
        ir = self.emit("examples/dot_product.sis")
        self.assertIn("func.func @sisal_dot_product(", ir)
        self.assertEqual(ir.count("scf.for "), 1)
        self.assertIn("memref.load", ir)
        self.assertIn('loc("examples/dot_product.sis":5:14)', ir)
        self.assertNotIn("memref.alloc", ir)

    def test_range_checks(self):
        for name, checks in [("dot_product", 2), ("squared_distance", 2),
                             ("scale_bias_relu", 1), ("relu_array_sum", 1)]:
            with self.subTest(name=name):
                result = invoke(["-O1", "--emit-mlir", f"examples/{name}.sis"])
                self.assertEqual(result.returncode, 0, result.stderr)
                before, body = result.stdout.split("scf.for ")
                self.assertEqual(before.count("array index out of bounds"), checks)
                self.assertNotIn("array index out of bounds", body)
                self.assertNotIn("memref.dim", body)
                self.assertEqual(body.count("memref.load "), checks)

        for term in ["a[i + 1]", "a[lo]", "if i > lo then a[i] else 0.0 end if",
                     "a[i] / a[i]"]:
            with self.subTest(term=term):
                source = ("function f(a:array [real]; lo, hi:integer returns real) "
                          f"for i in lo, hi returns value of sum {term} end for end function")
                result = invoke(["-O1", "--emit-mlir", "-"], source)
                self.assertEqual(result.returncode, 0, result.stderr)
                before, body = result.stdout.split("scf.for ")
                self.assertNotIn("array index out of bounds", before)
                self.assertIn("array index out of bounds", body)

    def test_squared_distance(self):
        ir = self.emit("examples/squared_distance.sis")
        self.assertEqual(ir.count("scf.for "), 2)
        self.assertEqual(ir.count("memref.alloc("), 1)
        self.assertEqual(ir.count("memref.dealloc "), 1)
        self.assertEqual(ir.count("memref.store "), 1)

    def test_sisal_dialect(self):
        for path, arrays, sums in [
            ("examples/dot_product.sis", 0, 1),
            ("examples/squared_distance.sis", 1, 1),
        ]:
            with self.subTest(path=path):
                result = invoke(["--emit-sisal", path])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.count('"sisal.array_of"'), arrays)
                self.assertEqual(result.stdout.count('"sisal.ordered_sum"'), sums)
                self.assertEqual(result.stdout.count('"sisal.yield"'), arrays + sums)
                self.assertNotIn("scf.for", result.stdout)
                self.assertIn(f'loc("{path}":', result.stdout)

    def test_lowering_runs_in_process(self):
        result = subprocess.run(
            [COMPILER, "--emit-mlir", "examples/squared_distance.sis"],
            env={"PATH": ""}, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("scf.for "), 2)
        self.assertNotIn('"sisal.', result.stdout)

    def test_fused_squared_distance(self):
        for mode, loop in [("--emit-sisal", '"sisal.ordered_sum"'), ("--emit-mlir", "scf.for ")]:
            result = invoke(["-O1", mode, "examples/squared_distance.sis"])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count(loop), 1)
            for removed in ['"sisal.array_of"', "memref.alloc", "memref.store", "memref.dealloc"]:
                self.assertNotIn(removed, result.stdout)
            self.assertIn('loc("examples/squared_distance.sis":', result.stdout)
        result = invoke(["-O0", "--emit-mlir", "examples/squared_distance.sis"])
        self.assertEqual(result.stdout.count("scf.for "), 2)

    def test_conditional_producer_fusion(self):
        for mode, loops, arrays in [("-O0", 2, 1), ("-O1", 1, 0)]:
            result = invoke([mode, "--emit-mlir", "examples/relu_array_sum.sis"])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count("scf.for "), loops)
            self.assertEqual(result.stdout.count("memref.alloc("), arrays)
            self.assertIn("arith.cmpf ogt", result.stdout)
            self.assertIn('loc("examples/relu_array_sum.sis":4:', result.stdout)
        result = invoke(["-O1", "--emit-sisal", "tests/native/conditionals.sis"])
        self.assertEqual(result.returncode, 0, result.stderr)
        guarded = result.stdout.split("func.func @sisal_guarded_sum(")[1].split("func.func")[0]
        self.assertNotIn('"sisal.array_of"', guarded)
        self.assertIn("scf.if", guarded)
        self.assertIn('"sisal.load"', guarded)

    def test_array_map_fusion(self):
        for mode, loops in [("-O0", 2), ("-O1", 1)]:
            result = invoke([mode, "--emit-mlir", "examples/scale_bias_relu.sis"])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count("scf.for "), loops)
            self.assertEqual(result.stdout.count("memref.alloc("), loops)
            self.assertEqual(result.stdout.count("memref.dealloc "), loops - 1)
            self.assertIn('loc("examples/scale_bias_relu.sis":5:', result.stdout)
            self.assertIn("array index out of bounds", result.stdout)

        prefix = ("function f(a: array [real]; n: integer returns array [real]) "
                  "let b := for i in 1,n returns array of a[i] end for ")
        for body, arrays in [
            ("in for i in 1,n returns array of b[i] * b[i] end for", 1),
            (("; c := for i in 1,n returns array of -b[i] end for "
              "in for i in 1,n returns array of c[i] + 1.0 end for"), 1),
            ("in for i in 1,n returns array of b[1] end for", 2),
            ("in for i in 0,n returns array of b[i] end for", 2),
            ("in for i in 1,n returns array of b[i] + a[i] end for", 2),
            ("in for i in 1,n returns array of 1.0 / b[i] end for", 2),
            ("; c := for i in 1,n returns array of -b[i] end for; x := b[1] in c", 2),
        ]:
            with self.subTest(body=body):
                result = invoke(["-O1", "--emit-sisal", "-"], prefix + body + " end let end function")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.count('"sisal.array_of"'), arrays)

    def test_gpu_maps(self):
        for options, name, slots in [([], "relu", 1), (["-O1"], "scale_bias_relu", 3)]:
            with self.subTest(name=name):
                path = f"examples/{name}.sis"
                result = invoke([*options, "--emit-gpu", path])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("gpu.func @sisal_", result.stdout)
                self.assertIn("gpu.known_block_size = array<i32: 128, 1, 1>", result.stdout)
                self.assertIn(f"memref<{slots}xi32>", result.stdout)
                before, body = result.stdout.split("scf.if ")
                self.assertIn("gpu.global_id", before)
                self.assertIn("arith.cmpi ult", before)
                self.assertNotIn("memref.load %arg0", before)
                self.assertIn("memref.load %arg0", body)
                self.assertEqual(body.count("arith.bitcast"), slots - 1)
                self.assertEqual(body.count("memref.store "), 1)
                self.assertIn("arith.select", body)
                self.assertIn(f'loc("{path}":', body)
                for absent in ["memref.alloc", "cf.assert", "scf.for", '"sisal.']:
                    self.assertNotIn(absent, result.stdout)

        source = ("function f(a:array[real]; s:real; b:array[real]; lo,hi:integer returns array[real]) "
                  "for i in lo,hi returns array of s * a[i] + b[i] end for end function")
        result = invoke(["--emit-gpu", "-"], source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("memref.load %arg0", result.stdout)
        self.assertIn("memref.load %arg1", result.stdout)
        self.assertRegex(result.stdout, r"memref.store .*?, %arg2\[")
        self.assertIn("memref<2xi32>", result.stdout)

    def test_spirv_emission(self):
        result = subprocess.run(
            [COMPILER, "-O1", "--emit-spirv", "examples/scale_bias_relu.sis"],
            env={"PATH": ""}, capture_output=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout[:4], b"\x03\x02\x23\x07")
        self.assertEqual(len(result.stdout) % 4, 0)
        result = invoke(["--emit-spirv", "examples/softmax.sis"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("single map", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_gpu_arithmetic_branches(self):
        for mode in ["-O0", "-O1"]:
            result = invoke([mode, "--emit-gpu", "examples/leaky_relu.sis"])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("arith.cmpf olt", result.stdout)
            self.assertEqual(result.stdout.count("scf.if "), 2)
            branch = result.stdout.split("scf.if ")[-1]
            self.assertIn("arith.mulf", branch.split("} else {")[0])
            self.assertIn('loc("examples/leaky_relu.sis":5:38)', result.stdout)

        signature = "function f(a:array[real]; s:real; lo,hi:integer returns array[real]) "
        conditional = ("if x < 0.0 then s * x elseif x > 2.0 then {term} else x end if")
        fused = (signature + "let b := for i in lo,hi returns array of a[i] + 1.0 end for "
                 "in for i in lo,hi x := b[i] returns array of " + conditional +
                 " end for end let end function")
        direct = (signature + "for i in lo,hi x := a[i] returns array of " + conditional +
                  " end for end function")
        result = invoke(["-O1", "--emit-gpu", "-"], fused.format(term="x - 2.0"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("scf.if "), 3)
        self.assertEqual(result.stdout.count("memref.store "), 1)
        self.assertIn("arith.subf", result.stdout)
        for term in ["a[i]", "x / s"]:
            with self.subTest(guarded=term):
                result = invoke(["-O1", "--emit-sisal", "-"], fused.format(term=term))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.count('"sisal.array_of"'), 2)
                result = invoke(["-O1", "--emit-gpu", "-"], direct.format(term=term))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("nontrapping", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_gpu_rejections(self):
        for path, reason in [("dot_product", "return a real array"), ("softmax", "single map")]:
            result = invoke(["-O1", "--emit-gpu", f"examples/{path}.sis"])
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn(reason, result.stderr)

        prefix = "function f(a:array [real]; lo,hi:integer returns array [real])\n"
        for bounds, term, reason in [
            ("lo,hi", "a[lo]", "at the loop index"),
            ("lo,hi", "a[i + 1]", "nontrapping"),
            ("lo,hi", "a[i] / a[i]", "nontrapping"),
            ("lo,hi", "if a[i] > 0.0 then a[i] else 0.0 end if", "nontrapping"),
            ("1,hi", "a[i]", "two final integer parameters"),
        ]:
            with self.subTest(term=term, bounds=bounds):
                source = prefix + f"for i in {bounds} returns array of {term} end for end function"
                result = invoke(["-O1", "--emit-gpu", "-"], source)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn('loc("-":2:', result.stderr)
                self.assertIn(reason, result.stderr)

        source = prefix + "for i in lo,hi returns array of a[i] end for end function\n"
        result = invoke(["--emit-gpu", "-"], source + "function g(returns integer) 1 end function")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exactly one SISAL function", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_parallel_maps(self):
        for name in ["relu", "scale_bias_relu"]:
            path = f"examples/{name}.sis"
            for mode in ["-O0", "-O1"]:
                with self.subTest(name=name, mode=mode):
                    serial = invoke([mode, "--emit-mlir", path])
                    self.assertEqual(serial.returncode, 0, serial.stderr)
                    self.assertNotIn("scf.parallel", serial.stdout)
                    result = invoke([mode, "--parallel", "--emit-mlir", path])
                    self.assertEqual(result.returncode, 0, result.stderr)
                    maps = 2 if mode == "-O0" and name == "scale_bias_relu" else 1
                    self.assertEqual(result.stdout.count("scf.parallel "), maps)
                    self.assertEqual(result.stdout.count("memref.store "), maps)
                    self.assertNotIn("scf.for ", result.stdout)
                    before, body = result.stdout.split("scf.parallel ", 1)
                    self.assertIn("array index out of bounds", before)
                    self.assertNotIn("array index out of bounds", body)
                    self.assertIn("memref.load ", body)
                    self.assertIn(f'loc("{path}":', body)
            llvm = invoke(["--parallel", "-O1", "--emit-llvm", path])
            self.assertEqual(llvm.returncode, 0, llvm.stderr)
            self.assertIn("@_mlir_ciface_sisal_", llvm.stdout)

    def test_parallel_preserves_order(self):
        for term in ["a[i + 1]", "a[lo]", "a[i] / a[i]",
                     "if a[i] > 0.0 then a[lo] else 0.0 end if"]:
            with self.subTest(term=term):
                source = ("function f(a:array [real]; lo, hi:integer returns array [real]) "
                          f"for i in lo, hi returns array of {term} end for end function")
                result = invoke(["-O1", "--parallel", "--emit-mlir", "-"], source)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn("scf.parallel", result.stdout)
                _, body = result.stdout.split("scf.for ")
                self.assertIn("array index out of bounds", body)

        source = ("function f(lo, hi:integer returns array [integer]) "
                  "for i in lo, hi returns array of i + 1 end for end function")
        result = invoke(["-O1", "--parallel", "--emit-mlir", "-"], source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("scf.parallel", result.stdout)
        self.assertIn("integer overflow", result.stdout.split("scf.for ")[1])

        for name in ["sum", "greatest", "least"]:
            source = ("function f(a:array [real]; lo, hi:integer returns real) "
                      f"for i in lo, hi returns value of {name} a[i] end for end function")
            result = invoke(["--parallel", "--emit-mlir", "-"], source)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("scf.parallel", result.stdout)
            self.assertIn("scf.for ", result.stdout)
            self.assertIn("iter_args", result.stdout)

    def test_softmax(self):
        for mode, loops, temporaries in [("-O0", 5, 2), ("-O1", 4, 1)]:
            result = invoke([mode, "--emit-mlir", "examples/softmax.sis"])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count("scf.for "), loops)
            self.assertEqual(result.stdout.count("memref.alloc("), temporaries + 1)
            self.assertEqual(result.stdout.count("memref.dealloc "), temporaries)
            self.assertEqual(result.stdout.count("math.exp "), 1)
            self.assertEqual(result.stdout.count("array index out of bounds"),
                             5 if mode == "-O0" else 2)
            self.assertIn("arith.maximumf", result.stdout)
            self.assertIn("arith.divf", result.stdout)
            self.assertIn("real division by zero", result.stdout)
            self.assertIn('loc("examples/softmax.sis":5:', result.stdout)

        result = invoke(["-O1", "--parallel", "--emit-mlir", "examples/softmax.sis"])
        self.assertEqual(result.returncode, 0, result.stderr)
        before, maps = result.stdout.split("scf.parallel ")
        weights, after = maps.split("scf.reduce ", 1)
        self.assertIn("arith.maximumf", before)
        self.assertIn("math.exp ", weights)
        self.assertNotIn("cf.assert", weights)
        self.assertIn("arith.addf", after)
        self.assertIn("real division by zero", after)
        self.assertEqual(result.stdout.count("scf.for "), 3)

    def test_helper_inlining(self):
        for optimization, loops, arrays, calls in [("-O0", 2, 1, 2), ("-O1", 1, 0, 0)]:
            with self.subTest(optimization=optimization):
                result = invoke([optimization, "--emit-mlir", "examples/squared_distance_helpers.sis"])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.count("scf.for "), loops)
                self.assertEqual(result.stdout.count("memref.alloc("), arrays)
                self.assertEqual(result.stdout.count("call @sisal_"), calls)
                # Public helpers remain callable from native code after inlining.
                self.assertIn("func.func @sisal_difference", result.stdout)
                self.assertIn("func.func @sisal_square", result.stdout)
                self.assertIn('loc("examples/squared_distance_helpers.sis":2:5)', result.stdout)

    def test_inlined_trap_blocks_fusion(self):
        source = ("function checked(x:integer returns integer) 2147483647+x end function "
                  "function f(a:array [real];n:integer returns real) "
                  "let b:=for i in 1,n returns array of a[i] end for "
                  "in for i in 1,n x:=checked(i) returns value of sum b[i] end for end let end function")
        result = invoke(["-O1", "--emit-sisal", "-"], source)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("call @sisal_checked", result.stdout)
        self.assertEqual(result.stdout.count('"sisal.array_of"'), 1)

    def test_fusion_eligibility(self):
        def program(body, element="real"):
            return (f"function f(a: array [{element}]; lo, hi: integer returns {element}) "
                    + body + " end function")

        producer = "let b := for i in lo, hi returns array of a[i] end for "
        cases = [
            (program(producer + "in for j in lo, hi returns value of sum b[j] + b[j] end for end let"), 0),
            (program("let b := for i in 1, 3 returns array of a[i] end for "
                     "in for j in 1, 3 returns value of sum b[j] end for end let"), 0),
            (program(producer + "in for j in lo, hi returns value of sum b[j] end for end let", "integer"), 1),
            (program(producer + "in for j in lo, hi returns value of least b[lo] end for end let"), 1),
            (program(producer + "in for j in lo, hi returns value of greatest 1.0 / b[j] end for end let"), 1),
            (program(producer + "in (for j in lo, hi returns value of least b[j] end for) + b[lo] end let"), 1),
            (program(producer + "in for j in lo, hi returns value of sum b[lo] end for end let"), 1),
            (program(producer + "in for j in lo, hi - 1 returns value of sum b[j] end for end let"), 1),
            (program(producer + "in (for j in lo, hi returns value of sum b[j] end for) + b[lo] end let"), 1),
            (program(producer + "in for j in lo, hi returns value of sum b[j] + a[j] end for end let"), 1),
            (program(producer + "; x := a[lo] in for j in lo, hi returns value of sum b[j] + x end for end let"), 1),
            (program(producer + "in for j in lo, hi x := 2147483647 + j "
                     "returns value of sum b[j] end for end let"), 1),
        ]
        for source, arrays in cases:
            with self.subTest(source=source):
                result = invoke(["-O1", "--emit-sisal", "-"], source)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.count('"sisal.array_of"'), arrays)

    def test_llvm_emission(self):
        for optimization in ["-O0", "-O1"]:
            with self.subTest(optimization=optimization):
                result = subprocess.run(
                    [COMPILER, optimization, "--emit-llvm", "examples/squared_distance.sis"],
                    env={"PATH": ""}, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("define float @sisal_squared_distance(", result.stdout)
                self.assertIn("define float @_mlir_ciface_sisal_squared_distance(", result.stdout)
                self.assertNotIn(" = alloca ", result.stdout)
                self.assertEqual("@malloc" in result.stdout, optimization == "-O0")

    def test_object_emission_through_a_pipe(self):
        for optimization in ["-O0", "-O1"]:
            with self.subTest(optimization=optimization):
                result = subprocess.run(
                    [COMPILER, optimization, "--emit-obj", "examples/squared_distance.sis"],
                    env={"PATH": ""}, capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr.decode())
                self.assertGreater(len(result.stdout), 0)
                if sys.platform == "linux":
                    self.assertTrue(result.stdout.startswith(b"\x7fELF"))

    @unittest.skipUnless(pathlib.Path("/dev/full").exists(), "requires a failing output device")
    def test_output_write_failure(self):
        for mode in ["--emit-header", "--emit-sisal", "--emit-mlir", "--emit-llvm", "--emit-obj"]:
            with self.subTest(mode=mode), open("/dev/full", "wb") as output:
                result = subprocess.run(
                    [COMPILER, mode, "examples/squared_distance.sis"],
                    stdout=output, stderr=subprocess.PIPE,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stderr)

    def test_invalid_program_emits_no_partial_output(self):
        for mode in ["--emit-header", "--emit-sisal", "--emit-mlir", "--emit-llvm", "--emit-obj"]:
            with self.subTest(mode=mode):
                result = invoke([mode, "-"],
                                "function ok(returns integer) 1 end function\n"
                                "function bad(returns real) unknown end function")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("unknown value 'unknown'", result.stderr)



if __name__ == "__main__":
    unittest.main()
