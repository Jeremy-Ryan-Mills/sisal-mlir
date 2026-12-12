#include "squared-distance.h"
#include <stdio.h>

int main(void) {
  float left[] = {1.0f, 2.0f, 3.0f};
  float right[] = {4.0f, 6.0f, 3.0f};
  sisal_array_f32 a = {left, left, 0, 3, 1};
  sisal_array_f32 b = {right, right, 0, 3, 1};
  float distance = _mlir_ciface_sisal_squared_distance(&a, 1, &b, 1, 1, 3);
  printf("Squared distance: %.1f\n", (double)distance);
  return 0;
}
