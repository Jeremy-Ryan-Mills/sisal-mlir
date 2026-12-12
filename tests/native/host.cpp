#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

struct Vector {
  const float *allocated;
  const float *aligned;
  int64_t offset, length, stride;
  explicit Vector(const std::vector<float> &data)
      : allocated(data.data()), aligned(data.data()), offset(0),
        length(static_cast<int64_t>(data.size())), stride(1) {}
};

extern "C" {
float _mlir_ciface_sisal_dot_product(const Vector *, int32_t, const Vector *,
                                     int32_t, int32_t);
int32_t _mlir_ciface_sisal_range_sum(int32_t, int32_t);
int32_t _mlir_ciface_sisal_nested(int32_t);
int32_t _mlir_ciface_sisal_arithmetic(int32_t, int32_t);
float _mlir_ciface_sisal_constant();
int32_t _mlir_ciface_sisal_scoped(int32_t);
float _mlir_ciface_sisal_squared_distance(const Vector *, int32_t,
                                          const Vector *, int32_t, int32_t,
                                          int32_t);
int32_t _mlir_ciface_sisal_range_element(int32_t, int32_t, int32_t);
int32_t _mlir_ciface_sisal_sum_rows();
}

static float dot(const std::vector<float> &a, int32_t aLo,
                 const std::vector<float> &b, int32_t bLo, int32_t n) {
  Vector left(a), right(b);
  return _mlir_ciface_sisal_dot_product(&left, aLo, &right, bLo, n);
}

// Keep checks active in Release builds.
template <typename T> static void equal(T actual, T expected) {
  if (actual != expected) {
    std::cerr << "expected " << expected << ", got " << actual << '\n';
    std::exit(1);
  }
}

int main(int argc, char **argv) {
  constexpr int32_t min = std::numeric_limits<int32_t>::min();
  constexpr int32_t max = std::numeric_limits<int32_t>::max();
  if (argc > 1) {
    std::string_view test = argv[1];
    if (test == "below-origin")
      dot({1.0}, 2, {1.0}, 1, 1);
    else if (test == "past-end")
      dot({1.0}, 1, {1.0}, 1, 2);
    else if (test == "wide-offset")
      dot({1.0}, min, {1.0}, 1, 1);
    else if (test == "sum-overflow")
      _mlir_ciface_sisal_range_sum(max - 1, max);
    else if (test == "product-overflow")
      _mlir_ciface_sisal_arithmetic(0, min);
    else if (test == "array-below")
      _mlir_ciface_sisal_range_element(-2, 0, -3);
    else if (test == "array-above")
      _mlir_ciface_sisal_range_element(-2, 0, 1);
    else if (test == "array-empty")
      _mlir_ciface_sisal_range_element(9, 8, 1);
    else if (test == "array-allocation")
      _mlir_ciface_sisal_range_element(min, max, 0);
    else {
      std::cerr << "unknown test case " << test << '\n';
      return 1;
    }
    return 0;
  }

  equal(dot({99.0, 2.0, 3.0, 99.0}, 0, {4.0, 5.0, 99.0}, 1, 2), 23.0F);
  equal(dot({}, 1, {}, 1, 0), 0.0F);
  float negativeZero = dot({-0.0}, 1, {1.0}, 1, 1);
  equal(negativeZero, 0.0F);
  equal(std::signbit(negativeZero), true);
  equal(dot({1e20F, -1e20F, 1.0}, 1, {1.0, 1.0, 1.0}, 1, 3), 1.0F);
  std::vector<float> aData{99.0, 2.0, 6.0, 99.0}, bData{4.0, 3.0, 99.0};
  Vector a(aData), b(bData);
  equal(_mlir_ciface_sisal_squared_distance(&a, -2, &b, -1, -1, 0), 13.0F);
  equal(_mlir_ciface_sisal_squared_distance(&a, -2, &b, -1, 0, 0), 9.0F);
  equal(_mlir_ciface_sisal_squared_distance(&a, -2, &b, -1, max, min), 0.0F);
  equal(_mlir_ciface_sisal_range_sum(max, max), max);
  equal(_mlir_ciface_sisal_range_sum(min, min), min);
  equal(_mlir_ciface_sisal_range_sum(0, -1), 0);
  equal(_mlir_ciface_sisal_nested(2), 54);
  equal(_mlir_ciface_sisal_arithmetic(3, 4), -4);
  equal(_mlir_ciface_sisal_constant(), -12.5F);
  equal(_mlir_ciface_sisal_scoped(7), 8);
  equal(_mlir_ciface_sisal_range_element(-3, 2, -2), -2);
  equal(_mlir_ciface_sisal_range_element(min, min, min), min);
  equal(_mlir_ciface_sisal_range_element(max, max, max), max);
  equal(_mlir_ciface_sisal_sum_rows(), 3);
}
