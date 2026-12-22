#include "calls.h"
#include "cases.h"
#include "conditionals.h"
#include <stdio.h>

int main(void) {
  float reals[] = {2.0f, 3.0f};
  int32_t integers[] = {-4, 7};
  sisal_array_f32 real_array = {reals, reals, 0, 2, 1};
  sisal_array_i32 integer_array = {integers, integers, 0, 2, 1};
  sisal_result_i32 indices;
  _mlir_ciface_sisal_indices(&indices);
  int32_t first =
      _mlir_ciface_sisal_integer_element(&indices.array, indices.origin, -2);
  sisal_release_i32(&indices);
  sisal_result_f32 activations;
  _mlir_ciface_sisal_relu_vector(&activations, &real_array, 1, 1, 2);
  float total = _mlir_ciface_sisal_sum_vector(&activations.array,
                                              activations.origin, 1, 2);
  sisal_release_f32(&activations);
  if (first != -2 || total != 5.0f ||
      _mlir_ciface_sisal_dot_product(&real_array, 1, &real_array, 1, 2) !=
          13.0f ||
      _mlir_ciface_sisal_integer_element(&integer_array, -2, -1) != 7 ||
      _mlir_ciface_sisal_choose(true, 2.0f, 3.0f) != 2.0f ||
      !_mlir_ciface_sisal_negate_boolean(false) ||
      _mlir_ciface_sisal_call_forward() != 6 ||
      _mlir_ciface_sisal_constant() != -12.5f) {
    fputs("C header ABI check failed\n", stderr);
    return 1;
  }
  return 0;
}
