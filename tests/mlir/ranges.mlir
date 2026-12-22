func.func @identity(%lo: i32, %hi: i32) -> i32 {
  %array, %origin = "sisal.array_of"(%lo, %hi) ({
  ^bb0(%i: i32):
    "sisal.yield"(%i) : (i32) -> ()
  }) : (i32, i32) -> (memref<?xi32>, i32)
  %sum = "sisal.ordered_sum"(%lo, %hi) ({
  ^bb0(%i: i32):
    "sisal.yield"(%i) : (i32) -> ()
  }) : (i32, i32) -> i32
  memref.dealloc %array : memref<?xi32>
  return %sum : i32
}

// -----

func.func @wrong_index(%n: i32) -> i32 {
  // expected-error @+1 {{body must take one i32 logical index}}
  %sum = "sisal.ordered_sum"(%n, %n) ({
  ^bb0(%i: index):
    "sisal.yield"(%n) : (i32) -> ()
  }) : (i32, i32) -> i32
  return %sum : i32
}

// -----

func.func @wrong_element(%n: i32) {
  // expected-error @+1 {{body must yield 'f32'}}
  %a, %lo = "sisal.array_of"(%n, %n) ({
  ^bb0(%i: i32):
    "sisal.yield"(%i) : (i32) -> ()
  }) : (i32, i32) -> (memref<?xf32>, i32)
  return
}

// -----

func.func @wrong_shape(%n: i32) {
  // expected-error @+1 {{array must have dynamic length}}
  %a, %lo = "sisal.array_of"(%n, %n) ({
  ^bb0(%i: i32):
    "sisal.yield"(%i) : (i32) -> ()
  }) : (i32, i32) -> (memref<4xi32>, i32)
  return
}

// -----

func.func @checked_load(%array: memref<?xf32>, %lo: i32, %i: i32) -> f32 {
  %v = "sisal.load"(%array, %lo, %i) : (memref<?xf32>, i32, i32) -> f32
  return %v : f32
}

// -----

func.func @wrong_load_type(%array: memref<?xf32>, %lo: i32) -> i32 {
  // expected-error @+1 {{result must match the array element type}}
  %v = "sisal.load"(%array, %lo, %lo) : (memref<?xf32>, i32, i32) -> i32
  return %v : i32
}

// -----

func.func @wrong_greatest_term(%n: i32) -> f32 {
  // expected-error @+1 {{body must yield 'f32'}}
  %max = "sisal.ordered_greatest"(%n, %n) ({
  ^bb0(%i: i32):
    "sisal.yield"(%i) : (i32) -> ()
  }) : (i32, i32) -> f32
  return %max : f32
}

// -----

func.func @wrong_least_index(%n: i32) -> i32 {
  // expected-error @+1 {{body must take one i32 logical index}}
  %min = "sisal.ordered_least"(%n, %n) ({
  ^bb0(%i: i64):
    "sisal.yield"(%n) : (i32) -> ()
  }) : (i32, i32) -> i32
  return %min : i32
}
