// CHECK-LABEL: func.func @copy
// CHECK: %[[OUT:.*]] = memref.alloc(
// CHECK: cf.assert {{.*}}, "array index out of bounds"
// CHECK: scf.parallel (%[[POS:.*]]) =
// CHECK-NOT: cf.assert
// CHECK: %[[VALUE:.*]] = memref.load
// CHECK: memref.store %[[VALUE]], %[[OUT]][%[[POS]]]
// CHECK: return %[[OUT]]
// GPU-LABEL: func.func @copy(
// GPU: cf.assert {{.*}}, "array index out of bounds"
// GPU: gpu.launch_func
// GPU-LABEL: gpu.func @copy_kernel(
// GPU-NOT: cf.assert
// GPU: memref.load
// GPU: memref.store
// GPU: gpu.return
func.func @copy(%a: memref<?xf32>, %origin: i32, %lo: i32, %hi: i32) -> memref<?xf32> {
  %b, %start = "sisal.array_of"(%lo, %hi) ({
  ^bb0(%i: i32):
    %v = "sisal.load"(%a, %origin, %i) : (memref<?xf32>, i32, i32) -> f32
    "sisal.yield"(%v) : (f32) -> ()
  }) : (i32, i32) -> (memref<?xf32>, i32)
  return %b : memref<?xf32>
}

// Writes to a captured buffer can conflict across iterations.
// CHECK-LABEL: func.func @shared_store
// CHECK-NOT: scf.parallel
// CHECK: scf.for
// CHECK: memref.store
// CHECK: return
// GPU-LABEL: func.func @shared_store(
// GPU-NOT: gpu.launch_func
// GPU: scf.for
func.func @shared_store(%a: memref<?xi32>, %lo: i32, %hi: i32) -> memref<?xi32> {
  %zero = arith.constant 0 : index
  %b, %start = "sisal.array_of"(%lo, %hi) ({
  ^bb0(%i: i32):
    memref.store %i, %a[%zero] : memref<?xi32>
    "sisal.yield"(%i) : (i32) -> ()
  }) : (i32, i32) -> (memref<?xi32>, i32)
  return %b : memref<?xi32>
}
