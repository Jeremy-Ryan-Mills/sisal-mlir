include "mlir/IR/OpBase.td"

def Sisal_Dialect : Dialect {
  let name = "sisal";
  let cppNamespace = "::sisal";
}

def Sisal_Scalar : AnyTypeOf<[I32, F32]>;

class Sisal_RangeOp<string mnemonic> : Op<Sisal_Dialect, mnemonic, [SingleBlock]> {
  let arguments = (ins I32:$lower, I32:$upper);
  let regions = (region SizedRegion<1>:$body);
  let hasRegionVerifier = 1;
}

def Sisal_ArrayOfOp : Sisal_RangeOp<"array_of"> {
  let summary = "Build a rank-one array over an inclusive integer range";
  let description = [{
    The body takes the logical index and yields one element. The caller owns
    the resulting allocation. A nonempty array starts at the lower bound.
    An empty array has origin 1.
  }];
  let results = (outs MemRefRankOf<[I32, F32], [1]>:$array, I32:$origin);
  let hasVerifier = 1;
}

def Sisal_OrderedSumOp : Sisal_RangeOp<"ordered_sum"> {
  let summary = "Sum terms in increasing logical index order";
  let description = [{
    An empty range returns zero. Otherwise the first term starts the sum.
    Integer addition traps on overflow and floating-point addition uses
    source order.
  }];
  let results = (outs Sisal_Scalar:$sum);
}

def Sisal_YieldOp : Op<Sisal_Dialect, "yield",
    [Terminator, ParentOneOf<["ArrayOfOp", "OrderedSumOp"]>]> {
  let summary = "Return the scalar term for one range iteration";
  let arguments = (ins Sisal_Scalar:$value);
}
