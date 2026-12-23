// CHECK-LABEL: func.func @matching
// BOUNDS-LABEL: func.func @matching
// BOUNDS-NOT: array index out of bounds
// BOUNDS: return
// CHECK-NOT: "sisal.array_of"
// CHECK: "sisal.ordered_sum"
// CHECK: arith.addf
// CHECK-NOT: "sisal.load"
// CHECK-NOT: memref.dealloc
// CHECK: return
func.func @matching(%lo: i32, %hi: i32, %x: f32) -> f32 {
  %a, %origin = "sisal.array_of"(%lo, %hi) ({
  ^bb0(%i: i32):
    "sisal.yield"(%x) : (f32) -> ()
  }) : (i32, i32) -> (memref<?xf32>, i32)
  %sum = "sisal.ordered_sum"(%lo, %hi) ({
  ^bb0(%i: i32):
    %v = "sisal.load"(%a, %origin, %i) : (memref<?xf32>, i32, i32) -> f32
    %twice = arith.addf %v, %v : f32
    "sisal.yield"(%twice) : (f32) -> ()
  }) : (i32, i32) -> f32
  memref.dealloc %a : memref<?xf32>
  return %sum : f32
}

// CHECK-LABEL: func.func @wrong_origin
// BOUNDS-LABEL: func.func @wrong_origin
// BOUNDS: array index out of bounds
// BOUNDS: scf.for
// CHECK: "sisal.array_of"
// CHECK: "sisal.ordered_sum"
// CHECK: "sisal.load"
// CHECK: memref.dealloc
func.func @wrong_origin(%lo: i32, %hi: i32, %x: f32) -> f32 {
  %a, %origin = "sisal.array_of"(%lo, %hi) ({
  ^bb0(%i: i32):
    "sisal.yield"(%x) : (f32) -> ()
  }) : (i32, i32) -> (memref<?xf32>, i32)
  %sum = "sisal.ordered_sum"(%lo, %hi) ({
  ^bb0(%i: i32):
    %v = "sisal.load"(%a, %hi, %i) : (memref<?xf32>, i32, i32) -> f32
    "sisal.yield"(%v) : (f32) -> ()
  }) : (i32, i32) -> f32
  memref.dealloc %a : memref<?xf32>
  return %sum : f32
}

// CHECK-LABEL: func.func @escaping
// CHECK: "sisal.array_of"
// CHECK: "sisal.ordered_sum"
// CHECK: "sisal.load"
// CHECK: return
func.func @escaping(%lo: i32, %hi: i32, %x: f32) -> (memref<?xf32>, f32) {
  %a, %origin = "sisal.array_of"(%lo, %hi) ({
  ^bb0(%i: i32):
    "sisal.yield"(%x) : (f32) -> ()
  }) : (i32, i32) -> (memref<?xf32>, i32)
  %sum = "sisal.ordered_sum"(%lo, %hi) ({
  ^bb0(%i: i32):
    %v = "sisal.load"(%a, %origin, %i) : (memref<?xf32>, i32, i32) -> f32
    "sisal.yield"(%v) : (f32) -> ()
  }) : (i32, i32) -> f32
  return %a, %sum : memref<?xf32>, f32
}

// MAP-LABEL: func.func @consecutive
// MAP: "sisal.array_of"
// MAP-NOT: "sisal.array_of"
// MAP-NOT: "sisal.load"
// MAP: arith.negf
// MAP-NOT: memref.dealloc
// MAP: return
func.func @consecutive(%lo: i32, %hi: i32, %x: f32) -> (memref<?xf32>, i32) {
  %a, %origin = "sisal.array_of"(%lo, %hi) ({
  ^bb0(%i: i32):
    "sisal.yield"(%x) : (f32) -> ()
  }) : (i32, i32) -> (memref<?xf32>, i32)
  %b, %start = "sisal.array_of"(%lo, %hi) ({
  ^bb0(%i: i32):
    %v = "sisal.load"(%a, %origin, %i) : (memref<?xf32>, i32, i32) -> f32
    %neg = arith.negf %v : f32
    "sisal.yield"(%neg) : (f32) -> ()
  }) : (i32, i32) -> (memref<?xf32>, i32)
  memref.dealloc %a : memref<?xf32>
  return %b, %start : memref<?xf32>, i32
}
