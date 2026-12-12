// The source subset cannot query an empty array's origin directly.
func.func @empty_origin() -> i32 {
  %lo = arith.constant 9 : i32
  %hi = arith.constant 8 : i32
  %a, %origin = "sisal.array_of"(%lo, %hi) ({
  ^bb0(%i: i32):
    "sisal.yield"(%i) : (i32) -> ()
  }) : (i32, i32) -> (memref<?xi32>, i32)
  memref.dealloc %a : memref<?xi32>
  return %origin : i32
}

// CHECK-LABEL: func.func @empty_origin
// CHECK: %[[ONE:.*]] = arith.constant 1 : i32
// CHECK: return %[[ONE]] : i32
