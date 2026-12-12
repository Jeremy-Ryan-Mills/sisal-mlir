#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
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
int32_t _mlir_ciface_sisal_negate_integer(int32_t);
float _mlir_ciface_sisal_negate_real(float);
int32_t _mlir_ciface_sisal_negate_expression(int32_t);
float _mlir_ciface_sisal_negated_copy_sum(const Vector *, int32_t, int32_t);
bool _mlir_ciface_sisal_negate_boolean(bool);
bool _mlir_ciface_sisal_not_comparison(int32_t);
bool _mlir_ciface_sisal_unary_precedence(int32_t);

float _mlir_ciface_sisal_choose(bool, float, float);
float _mlir_ciface_sisal_guarded_access(const Vector *, int32_t, int32_t,
                                        int32_t, int32_t);
int32_t _mlir_ciface_sisal_guarded_overflow(int32_t);
int32_t _mlir_ciface_sisal_factorial(int32_t);
float _mlir_ciface_sisal_conditional_array(bool);
int32_t _mlir_ciface_sisal_branch_scope(int32_t);
float _mlir_ciface_sisal_boolean_call(float);
bool _mlir_ciface_sisal_boolean_equal(bool, bool);
bool _mlir_ciface_sisal_boolean_different(bool, bool);
int32_t _mlir_ciface_sisal_compare_integer(int32_t, int32_t);
int32_t _mlir_ciface_sisal_compare_real(float, float);
bool _mlir_ciface_sisal_comparison_precedence();
float _mlir_ciface_sisal_helper_distance(const Vector *, int32_t,
                                         const Vector *, int32_t, int32_t,
                                         int32_t);
float _mlir_ciface_sisal_relu(float);
float _mlir_ciface_sisal_relu_sum(const Vector *, int32_t, int32_t, int32_t);

int32_t _mlir_ciface_sisal_call_forward();
int32_t _mlir_ciface_sisal_later(int32_t);
float _mlir_ciface_sisal_scalar_calls();
float _mlir_ciface_sisal_call_borrowed(const Vector *, int32_t, int32_t,
                                       int32_t);
float _mlir_ciface_sisal_call_temporary(int32_t, int32_t);
float _mlir_ciface_sisal_call_loop(int32_t);
float _mlir_ciface_sisal_call_direct_array();
int32_t _mlir_ciface_sisal_recursive(int32_t);
int32_t _mlir_ciface_sisal_mutual_a(int32_t);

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
float _mlir_ciface_sisal_copied_sum(const Vector *, int32_t, int32_t);
float _mlir_ciface_sisal_trapping_call_consumer(const Vector *, int32_t,
                                                int32_t);
float _mlir_ciface_sisal_trapping_consumer(const Vector *, int32_t, int32_t);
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

template <typename T> static int32_t comparisonMask(T left, T right) {
  return (left == right ? 1 : 0) + (left != right ? 2 : 0) +
         (left < right ? 4 : 0) + (left <= right ? 8 : 0) +
         (left > right ? 16 : 0) + (left >= right ? 32 : 0);
}

int main(int argc, char **argv) {
  constexpr int32_t min = std::numeric_limits<int32_t>::min();
  constexpr int32_t max = std::numeric_limits<int32_t>::max();
  if (argc > 1) {
    // MLIR's assert lowering prints to stdout immediately before aborting.
    if (std::setvbuf(stdout, nullptr, _IONBF, 0) != 0)
      return 1;
    std::string_view test = argv[1];
    if (test == "below-origin")
      dot({1.0}, 2, {1.0}, 1, 1);
    else if (test == "past-end")
      dot({1.0}, 1, {1.0}, 1, 2);
    else if (test == "wide-offset")
      dot({1.0}, min, {1.0}, 1, 1);
    else if (test == "sum-overflow")
      _mlir_ciface_sisal_range_sum(max - 1, max);
    else if (test == "negate-overflow")
      _mlir_ciface_sisal_negate_integer(min);
    else if (test == "product-overflow")
      _mlir_ciface_sisal_arithmetic(0, min);
    else if (test == "helper-bounds") {
      std::vector<float> data{1.0};
      Vector array(data);
      _mlir_ciface_sisal_helper_distance(&array, -2, &array, -2, -2, -1);
    } else if (test == "conditional-overflow")
      _mlir_ciface_sisal_guarded_overflow(1);
    else if (test == "factorial-overflow")
      _mlir_ciface_sisal_factorial(13);
    else if (test == "conditional-bounds") {
      std::vector<float> data{1.0};
      Vector array(data);
      _mlir_ciface_sisal_guarded_access(&array, 0, 0, 1, 1);
    } else if (test == "call-overflow")
      _mlir_ciface_sisal_later(max);
    else if (test == "call-bounds") {
      std::vector<float> data{1.0};
      Vector array(data);
      _mlir_ciface_sisal_call_borrowed(&array, -2, -2, -1);
    } else if (test == "array-below")
      _mlir_ciface_sisal_range_element(-2, 0, -3);
    else if (test == "array-above")
      _mlir_ciface_sisal_range_element(-2, 0, 1);
    else if (test == "array-empty")
      _mlir_ciface_sisal_range_element(9, 8, 1);
    else if (test == "array-allocation")
      _mlir_ciface_sisal_range_element(min, max, 0);
    else if (test == "fused-source-bounds" || test == "fusion-trap-order" ||
             test == "inlined-trap-order") {
      std::vector<float> data{1.0, 2.0};
      Vector array(data);
      if (test == "fused-source-bounds")
        _mlir_ciface_sisal_copied_sum(&array, 1, 3);
      else if (test == "inlined-trap-order")
        _mlir_ciface_sisal_trapping_call_consumer(&array, 1, 3);
      else
        _mlir_ciface_sisal_trapping_consumer(&array, 1, 3);
    } else {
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
  equal(_mlir_ciface_sisal_helper_distance(&a, -2, &b, -1, -1, 0), 13.0F);
  equal(_mlir_ciface_sisal_helper_distance(&a, -2, &b, -1, max, min), 0.0F);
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
  std::vector<float> zeros{-0.0};
  Vector zeroArray(zeros);
  equal(std::signbit(_mlir_ciface_sisal_copied_sum(&zeroArray, 1, 1)), true);
  std::vector<float> cancellation{1e20F, -1e20F, 1.0F};
  Vector cancellationArray(cancellation);
  equal(_mlir_ciface_sisal_copied_sum(&cancellationArray, 1, 3), 1.0F);
  equal(_mlir_ciface_sisal_copied_sum(&zeroArray, 1, 0), 0.0F);

  equal(_mlir_ciface_sisal_call_forward(), 6);
  equal(_mlir_ciface_sisal_scalar_calls(), 24.0F);
  equal(_mlir_ciface_sisal_call_borrowed(&a, -2, -1, 0), 10.0F);
  equal(_mlir_ciface_sisal_call_temporary(-2, 1), 10.0F);
  equal(_mlir_ciface_sisal_call_temporary(max, min), 0.0F);
  equal(_mlir_ciface_sisal_call_temporary(min, min), 2.5F);
  equal(_mlir_ciface_sisal_call_temporary(max, max), 2.5F);
  equal(_mlir_ciface_sisal_call_loop(3), 27.0F);
  equal(_mlir_ciface_sisal_call_loop(0), 0.0F);
  equal(_mlir_ciface_sisal_call_direct_array(), 6.0F);
  equal(_mlir_ciface_sisal_recursive(0), 0);
  equal(_mlir_ciface_sisal_recursive(3), 15);
  equal(_mlir_ciface_sisal_mutual_a(0), 0);
  equal(_mlir_ciface_sisal_mutual_a(3), 15);

  equal(_mlir_ciface_sisal_choose(true, 2.0F, 3.0F), 2.0F);
  equal(_mlir_ciface_sisal_choose(false, 2.0F, 3.0F), 3.0F);
  equal(_mlir_ciface_sisal_guarded_access(&a, -2, -2, 1, min), 0.0F);
  equal(_mlir_ciface_sisal_guarded_access(&a, -2, -2, 1, max), 0.0F);
  equal(_mlir_ciface_sisal_guarded_access(&a, -2, -2, 1, 0), 6.0F);
  equal(_mlir_ciface_sisal_guarded_overflow(0), 0);
  equal(_mlir_ciface_sisal_factorial(0), 1);
  equal(_mlir_ciface_sisal_factorial(12), 479001600);
  equal(_mlir_ciface_sisal_conditional_array(true), 3.0F);
  equal(_mlir_ciface_sisal_conditional_array(false), 4.0F);
  equal(_mlir_ciface_sisal_branch_scope(4), 6);
  equal(_mlir_ciface_sisal_branch_scope(-4), -1);
  equal(_mlir_ciface_sisal_boolean_call(2.0F), 2.0F);
  equal(_mlir_ciface_sisal_boolean_call(0.0F), 1.0F);
  equal(_mlir_ciface_sisal_comparison_precedence(), true);
  for (bool left : {false, true})
    for (bool right : {false, true}) {
      equal(_mlir_ciface_sisal_boolean_equal(left, right), left == right);
      equal(_mlir_ciface_sisal_boolean_different(left, right), left != right);
    }
  for (int32_t left : {min, -1, 0, 1, max})
    for (int32_t right : {min, -1, 0, 1, max})
      equal(_mlir_ciface_sisal_compare_integer(left, right),
            comparisonMask(left, right));
  float nan = std::numeric_limits<float>::quiet_NaN();
  float infinity = std::numeric_limits<float>::infinity();
  for (float left : {-infinity, -2.0F, -0.0F, 0.0F, 1.5F, infinity, nan})
    for (float right : {-infinity, -2.0F, -0.0F, 0.0F, 1.5F, infinity, nan})
      equal(_mlir_ciface_sisal_compare_real(left, right),
            comparisonMask(left, right));
  equal(_mlir_ciface_sisal_relu(-2.0F), 0.0F);
  equal(_mlir_ciface_sisal_relu(2.0F), 2.0F);
  equal(std::signbit(_mlir_ciface_sisal_relu(-0.0F)), false);
  equal(_mlir_ciface_sisal_relu(nan), 0.0F);
  equal(_mlir_ciface_sisal_relu(infinity), infinity);
  std::vector<float> activations{-3.0F, 2.0F, -0.0F, 4.0F};
  Vector activationArray(activations);
  equal(_mlir_ciface_sisal_relu_sum(&activationArray, -2, -2, 1), 6.0F);
  equal(_mlir_ciface_sisal_relu_sum(&activationArray, -2, max, min), 0.0F);

  for (int32_t value : {min + 1, -1, 0, 1, max})
    equal(_mlir_ciface_sisal_negate_integer(value), -value);
  equal(_mlir_ciface_sisal_negate_expression(2), -6);
  for (float value : {-infinity, -2.0F, -0.0F, 0.0F, 2.0F, infinity}) {
    equal(_mlir_ciface_sisal_negate_real(value), -value);
    equal(std::signbit(_mlir_ciface_sisal_negate_real(value)),
          std::signbit(-value));
  }
  equal(std::isnan(_mlir_ciface_sisal_negate_real(nan)), true);
  equal(std::signbit(_mlir_ciface_sisal_negate_real(nan)), !std::signbit(nan));
  equal(_mlir_ciface_sisal_negate_boolean(false), true);
  equal(_mlir_ciface_sisal_negate_boolean(true), false);
  equal(_mlir_ciface_sisal_not_comparison(-1), false);
  equal(_mlir_ciface_sisal_not_comparison(0), true);
  equal(_mlir_ciface_sisal_unary_precedence(3), true);
  equal(_mlir_ciface_sisal_unary_precedence(-3), false);
  equal(std::signbit(_mlir_ciface_sisal_negated_copy_sum(&zeroArray, 1, 1)),
        true);
  equal(_mlir_ciface_sisal_negated_copy_sum(&cancellationArray, 1, 3), 1.0F);
  equal(_mlir_ciface_sisal_negated_copy_sum(&zeroArray, 1, 0), 0.0F);

  std::mt19937 random(42);
  // Large ranges catch accidental per-iteration stack allocation in lowering.
  for (int32_t length : {1, 2, 7, 31, 128, 1024, 1048576}) {
    std::vector<float> left(length), right(length);
    float expected = 0.0F;
    for (int32_t i = 0; i < length; ++i) {
      left[i] = (static_cast<int32_t>(random() % 20001) - 10000) / 71.0F;
      right[i] = (static_cast<int32_t>(random() % 20001) - 10000) / 113.0F;
      float difference = left[i] - right[i];
      float term = difference * difference;
      expected = i == 0 ? term : expected + term;
    }
    Vector lhs(left), rhs(right);
    equal(
        _mlir_ciface_sisal_squared_distance(&lhs, -3, &rhs, -3, -3, length - 4),
        expected);
    equal(
        _mlir_ciface_sisal_helper_distance(&lhs, -3, &rhs, -3, -3, length - 4),
        expected);
  }
}
