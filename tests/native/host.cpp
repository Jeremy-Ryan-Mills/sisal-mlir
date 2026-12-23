#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

#include "calls.h"
#include "cases.h"
#include "conditionals.h"

static sisal_array_f32 arrayView(const std::vector<float> &data) {
  return {data.data(), data.data(), 0, static_cast<int64_t>(data.size()), 1};
}

static float dot(const std::vector<float> &a, int32_t aLo,
                 const std::vector<float> &b, int32_t bLo, int32_t n) {
  auto left = arrayView(a), right = arrayView(b);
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

static void checkArrayResults() {
  std::vector<float> inputs{99.0F, -3.0F, 2.0F, -0.0F};
  auto view = arrayView(inputs);
  sisal_result_f32 result;
  _mlir_ciface_sisal_relu_vector(&result, &view, -3, -2, 0);
  equal(result.origin, -2);
  equal(result.array.length, int64_t{3});
  equal(result.array.offset, int64_t{0});
  equal(result.array.stride, int64_t{1});
  equal(result.array.aligned[0], 0.0F);
  equal(result.array.aligned[1], 2.0F);
  equal(std::signbit(result.array.aligned[2]), false);
  sisal_release_f32(&result);

  _mlir_ciface_sisal_relu_vector(&result, &view, -3, 9, 8);
  equal(result.array.length, int64_t{0});
  equal(result.origin, 1);
  sisal_release_f32(&result);

  _mlir_ciface_sisal_copy_vector(&result, &view, -3);
  inputs[0] = -1.0F;
  equal(result.origin, -3);
  equal(result.array.length, int64_t{4});
  equal(result.array.aligned[0], 99.0F);
  sisal_release_f32(&result);

  sisal_array_f32 empty{nullptr, nullptr, 0, 0, 1};
  equal(_mlir_ciface_sisal_dot_product(&empty, -7, &empty, 0, 0), 0.0F);
  _mlir_ciface_sisal_copy_vector(&result, &empty, -7);
  equal(result.array.length, int64_t{0});
  equal(result.origin, -7);
  sisal_release_f32(&result);

  // The start of the aligned data need not be the allocation's base.
  sisal_array_f32 slice{inputs.data(), inputs.data() + 1, 0, 2, 1};
  equal(_mlir_ciface_sisal_sum_vector(&slice, -2, -2, -1), -1.0F);

  sisal_result_i32 indices;
  constexpr int32_t last = std::numeric_limits<int32_t>::max();
  constexpr int32_t first = std::numeric_limits<int32_t>::min();
  for (int32_t start : {first, -1, last - 2}) {
    _mlir_ciface_sisal_make_indices(&indices, start, start + 2);
    equal(indices.origin, start);
    equal(indices.array.length, int64_t{3});
    for (int32_t offset = 0; offset < 3; ++offset)
      equal(indices.array.aligned[offset], start + offset);
    sisal_release_i32(&indices);
  }
  _mlir_ciface_sisal_make_indices(&indices, last, last);
  equal(indices.origin, last);
  equal(indices.array.length, int64_t{1});
  equal(indices.array.aligned[0], last);
  sisal_release_i32(&indices);
  equal(_mlir_ciface_sisal_index_at(-1), -1);
  equal(_mlir_ciface_sisal_repeated_copy(1024), 4096.0F);
}

static void checkMapFusion() {
  std::vector<float> inputs{99.0F, -2.0F, 0.0F, 3.0F,
                            std::numeric_limits<float>::quiet_NaN()};
  auto view = arrayView(inputs);
  sisal_result_f32 result;
  _mlir_ciface_sisal_scale_bias_relu(&result, &view, -3, -2.0F, 1.0F, -2, 1);
  equal(result.origin, -2);
  equal(result.array.length, int64_t{4});
  equal(result.array.aligned[0], 5.0F);
  equal(result.array.aligned[1], 1.0F);
  equal(result.array.aligned[2], 0.0F);
  equal(result.array.aligned[3], 0.0F);
  sisal_release_f32(&result);

  // The rounded product cancels the bias. Contracting to an FMA would leave
  // a positive residual and change the ReLU result.
  constexpr float epsilon = std::numeric_limits<float>::epsilon();
  inputs[0] = 1.0F + epsilon;
  _mlir_ciface_sisal_scale_bias_relu(&result, &view, -3, inputs[0],
                                     -(1.0F + 2.0F * epsilon), -3, -3);
  equal(result.array.aligned[0], 0.0F);
  sisal_release_f32(&result);

  _mlir_ciface_sisal_scale_bias_relu(&result, &view, -3, 1.0F, 0.0F, 1, 0);
  equal(result.array.length, int64_t{0});
  equal(result.origin, 1);
  sisal_release_f32(&result);
}

static void checkMath() {
  constexpr float infinity = std::numeric_limits<float>::infinity();
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  equal(_mlir_ciface_sisal_exponential(0.0F), 1.0F);
  for (float x : {-8.5F, -1.0F, 0.5F, 10.0F}) {
    double expected = std::exp(static_cast<double>(x));
    double actual = _mlir_ciface_sisal_exponential(x);
    equal(std::abs(actual - expected) <= 2.0e-7 * expected, true);
  }
  equal(_mlir_ciface_sisal_exponential(-1000.0F), 0.0F);
  equal(_mlir_ciface_sisal_exponential(1000.0F), infinity);
  equal(_mlir_ciface_sisal_exponential(-infinity), 0.0F);
  equal(_mlir_ciface_sisal_exponential(infinity), infinity);
  equal(std::isnan(_mlir_ciface_sisal_exponential(nan)), true);

  equal(_mlir_ciface_sisal_square_root(6.25F), 2.5F);
  equal(_mlir_ciface_sisal_square_root(infinity), infinity);
  float negativeZero = _mlir_ciface_sisal_square_root(-0.0F);
  equal(negativeZero, 0.0F);
  equal(std::signbit(negativeZero), true);
  equal(std::isnan(_mlir_ciface_sisal_square_root(-1.0F)), true);
  equal(std::isnan(_mlir_ciface_sisal_square_root(nan)), true);

  std::vector<float> inputs{0.0F, -infinity, 0.0F};
  auto view = arrayView(inputs);
  equal(_mlir_ciface_sisal_root_exp_sum(&view, 1, 3), 2.0F);
}

static void checkSoftmax() {
  auto check = [](const std::vector<float> &logits, int32_t origin, int32_t lo,
                  int32_t hi, const std::vector<double> &expected) {
    auto view = arrayView(logits);
    sisal_result_f32 result;
    _mlir_ciface_sisal_softmax(&result, &view, origin, lo, hi);
    equal(result.origin, expected.empty() ? 1 : lo);
    equal(result.array.length, static_cast<int64_t>(expected.size()));
    equal(result.array.offset, int64_t{0});
    equal(result.array.stride, int64_t{1});
    for (size_t i = 0; i < expected.size(); ++i) {
      double actual = result.array.aligned[i];
      if (std::isnan(expected[i]))
        equal(std::isnan(actual), true);
      else
        equal(std::abs(actual - expected[i]) <= 2.0e-7 * expected[i], true);
    }
    sisal_release_f32(&result);
  };

  constexpr int32_t last = std::numeric_limits<int32_t>::max();
  constexpr float infinity = std::numeric_limits<float>::infinity();
  constexpr float nan = std::numeric_limits<float>::quiet_NaN();
  const double higher = 1.0 / (1.0 + std::exp(-1.0));
  check({}, -4, -3, -4, {});
  check({-1000.0F}, last, last, last, {1.0});
  check({2000.0F, 1000.0F, 1001.0F, 2000.0F}, -3, -2, -1,
        {1.0 - higher, higher});
  check({-999.0F, -1000.0F}, 0, 0, 1, {higher, 1.0 - higher});
  check({-1000.0F, 1000.0F, 1000.0F}, 1, 1, 3, {0.0, 0.5, 0.5});
  check({-infinity, 1.0F}, 1, 1, 2, {0.0, 1.0});
  check({-infinity, -infinity}, 1, 1, 2, {nan, nan});
  check({1.0F, infinity}, 1, 1, 2, {nan, nan});
  check({nan, 1.0F}, 1, 1, 2, {nan, nan});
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
    else if (test == "second-array")
      dot({1.0}, 1, {1.0}, -2, 1);
    else if (test == "second-ends-first")
      dot({1.0, 2.0}, 1, {1.0}, 1, 3);
    else if (test == "wide-offset")
      dot({1.0}, min, {1.0}, 1, 1);
    else if (test == "sum-overflow")
      _mlir_ciface_sisal_range_sum(max - 1, max);
    else if (test == "sum-before-bounds") {
      int32_t values[] = {max, 1};
      sisal_array_i32 view{values, values, 0, 2, 1};
      _mlir_ciface_sisal_sum_integers(&view, 1, 3);
    } else if (test == "greatest-bounds" || test == "fused-least-bounds") {
      std::vector<float> values{1.0F};
      auto array = arrayView(values);
      if (test == "greatest-bounds")
        _mlir_ciface_sisal_vector_greatest(&array, -1, -1, 0);
      else
        _mlir_ciface_sisal_negated_least(&array, -1, -1, 0);
    } else if (test == "negate-overflow")
      _mlir_ciface_sisal_negate_integer(min);
    else if (test == "product-overflow")
      _mlir_ciface_sisal_arithmetic(0, min);
    else if (test == "divide-zero")
      _mlir_ciface_sisal_divide(1.0F, 0.0F);
    else if (test == "divide-negative-zero")
      _mlir_ciface_sisal_divide(0.0F, -0.0F);
    else if (test == "divide-overflow")
      _mlir_ciface_sisal_divide(std::numeric_limits<float>::max(), -0.5F);
    else if (test == "scaled-sum-zero" || test == "divide-before-bounds") {
      std::vector<float> values{1.0F};
      auto array = arrayView(values);
      _mlir_ciface_sisal_scaled_sum(&array, 1,
                                    test == "scaled-sum-zero" ? 1 : 2, 0.0F);
    } else if (test == "softmax-bounds") {
      std::vector<float> logits{1.0F};
      auto view = arrayView(logits);
      sisal_result_f32 result;
      _mlir_ciface_sisal_softmax(&result, &view, -1, -2, -1);
      sisal_release_f32(&result);
    } else if (test == "map-trap-order" || test == "map-source-bounds") {
      std::vector<float> values{0.0F};
      auto array = arrayView(values);
      sisal_result_f32 result;
      if (test == "map-trap-order")
        _mlir_ciface_sisal_trapping_map(&result, &array, 1, 2);
      else
        _mlir_ciface_sisal_scale_bias_relu(&result, &array, 1, 2.0F, 1.0F, 1,
                                           2);
      sisal_release_f32(&result);
    } else if (test == "helper-bounds") {
      std::vector<float> data{1.0};
      auto array = arrayView(data);
      _mlir_ciface_sisal_helper_distance(&array, -2, &array, -2, -2, -1);
    } else if (test == "conditional-overflow")
      _mlir_ciface_sisal_guarded_overflow(1);
    else if (test == "factorial-overflow")
      _mlir_ciface_sisal_factorial(13);
    else if (test == "conditional-bounds") {
      std::vector<float> data{1.0};
      auto array = arrayView(data);
      _mlir_ciface_sisal_guarded_access(&array, 0, 0, 1, 1);
    } else if (test == "guarded-sum-bounds") {
      std::vector<float> values{1.0};
      auto array = arrayView(values);
      _mlir_ciface_sisal_guarded_sum(&array, 1, 0, 2);
    } else if (test == "call-overflow")
      _mlir_ciface_sisal_later(max);
    else if (test == "call-bounds") {
      std::vector<float> data{1.0};
      auto array = arrayView(data);
      _mlir_ciface_sisal_call_borrowed(&array, -2, -2, -1);
    } else if (test == "array-below")
      _mlir_ciface_sisal_range_element(-2, 0, -3);
    else if (test == "array-above")
      _mlir_ciface_sisal_range_element(-2, 0, 1);
    else if (test == "array-empty")
      _mlir_ciface_sisal_range_element(9, 8, 1);
    else if (test == "returned-array-bounds")
      _mlir_ciface_sisal_index_at(1);
    else if (test == "null-descriptor")
      _mlir_ciface_sisal_integer_element(nullptr, 1, 1);
    else if (test == "null-result")
      _mlir_ciface_sisal_make_indices(nullptr, 1, 1);
    else if (test == "negative-input-length") {
      float value = 2.0F;
      sisal_array_f32 valid{&value, &value, 0, 1, 1};
      sisal_array_f32 invalid{&value, &value, 0, -1, 1};
      _mlir_ciface_sisal_dot_product(&valid, 1, &invalid, 1, 1);
    } else if (test == "bad-offset" || test == "bad-stride" ||
               test == "null-base" || test == "null-data" ||
               test == "unaligned-data") {
      int32_t values[] = {1, 2};
      sisal_array_i32 invalid{values, values, 0, 1, 1};
      if (test == "bad-offset")
        invalid.offset = 1;
      else if (test == "bad-stride")
        invalid.stride = 2;
      else if (test == "null-base")
        invalid.allocated = nullptr;
      else if (test == "null-data")
        invalid.aligned = nullptr;
      else
        invalid.aligned = reinterpret_cast<const int32_t *>(
            reinterpret_cast<const char *>(values) + 1);
      _mlir_ciface_sisal_integer_element(&invalid, -1, -1);
    } else if (test == "negative-length" || test == "copy-size-overflow") {
      float element = 1.0F;
      int64_t length = test == "negative-length" ? -1 : int64_t{1} << 62;
      sisal_array_f32 invalid{&element, &element, 0, length, 1};
      sisal_result_f32 result;
      _mlir_ciface_sisal_copy_vector(&result, &invalid, 1);
      sisal_release_f32(&result);
    } else if (test == "array-allocation")
      _mlir_ciface_sisal_range_element(min, max, 0);
    else if (test == "fused-source-bounds" || test == "fusion-trap-order" ||
             test == "inlined-trap-order") {
      std::vector<float> data{1.0, 2.0};
      auto array = arrayView(data);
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

  checkArrayResults();
  checkMapFusion();
  checkMath();
  checkSoftmax();
  equal(dot({99.0, 2.0, 3.0, 99.0}, 0, {4.0, 5.0, 99.0}, 1, 2), 23.0F);
  equal(dot({}, 1, {}, 1, 0), 0.0F);
  float negativeZero = dot({-0.0}, 1, {1.0}, 1, 1);
  equal(negativeZero, 0.0F);
  equal(std::signbit(negativeZero), true);
  equal(dot({1e20F, -1e20F, 1.0}, 1, {1.0, 1.0, 1.0}, 1, 3), 1.0F);
  std::vector<float> aData{99.0, 2.0, 6.0, 99.0}, bData{4.0, 3.0, 99.0};
  auto a = arrayView(aData), b = arrayView(bData);
  equal(_mlir_ciface_sisal_squared_distance(&a, -2, &b, -1, -1, 0), 13.0F);
  equal(_mlir_ciface_sisal_squared_distance(&a, -2, &b, -1, 0, 0), 9.0F);
  equal(_mlir_ciface_sisal_squared_distance(&a, -2, &b, -1, max, min), 0.0F);
  equal(_mlir_ciface_sisal_squared_distance(&a, max, &b, max, max, max),
        9025.0F);
  equal(_mlir_ciface_sisal_squared_distance(&a, min, &b, min, min, min),
        9025.0F);
  equal(_mlir_ciface_sisal_helper_distance(&a, -2, &b, -1, -1, 0), 13.0F);
  equal(_mlir_ciface_sisal_helper_distance(&a, -2, &b, -1, max, min), 0.0F);
  equal(_mlir_ciface_sisal_range_sum(max, max), max);
  equal(_mlir_ciface_sisal_range_sum(min, min), min);
  equal(_mlir_ciface_sisal_range_sum(0, -1), 0);
  equal(_mlir_ciface_sisal_range_greatest(-6, -2), -2);
  equal(_mlir_ciface_sisal_range_least(2, 6), 2);
  equal(_mlir_ciface_sisal_range_greatest(max - 1, max), max);
  equal(_mlir_ciface_sisal_range_least(min, min + 1), min);
  equal(_mlir_ciface_sisal_range_greatest(max, min), min);
  equal(_mlir_ciface_sisal_range_least(max, min), max);
  int32_t limits[] = {min, 0, max};
  sisal_array_i32 integers{limits, limits, 0, 3, 1};
  equal(_mlir_ciface_sisal_copied_greatest(&integers, -1, -1, 1), max);
  equal(_mlir_ciface_sisal_copied_least(&integers, -1, -1, 1), min);
  equal(_mlir_ciface_sisal_copied_greatest(&integers, -1, max, min), min);
  equal(_mlir_ciface_sisal_copied_least(&integers, -1, max, min), max);
  equal(_mlir_ciface_sisal_nested(2), 54);
  equal(_mlir_ciface_sisal_arithmetic(3, 4), -4);
  equal(_mlir_ciface_sisal_constant(), -12.5F);
  equal(_mlir_ciface_sisal_scoped(7), 8);
  equal(_mlir_ciface_sisal_range_element(-3, 2, -2), -2);
  equal(_mlir_ciface_sisal_range_element(min, min, min), min);
  equal(_mlir_ciface_sisal_range_element(max, max, max), max);
  equal(_mlir_ciface_sisal_sum_rows(), 3);
  std::vector<float> zeros{-0.0};
  auto zeroArray = arrayView(zeros);
  equal(std::signbit(_mlir_ciface_sisal_copied_sum(&zeroArray, 1, 1)), true);
  std::vector<float> cancellation{1e20F, -1e20F, 1.0F};
  auto cancellationArray = arrayView(cancellation);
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
  std::vector<float> extrema{nan,  -infinity, -8.0F,    -2.0F,
                             4.0F, 7.0F,      infinity, nan};
  auto extremes = arrayView(extrema);
  equal(_mlir_ciface_sisal_vector_greatest(&extremes, -4, -2, -1), -2.0F);
  equal(_mlir_ciface_sisal_vector_least(&extremes, -4, 0, 1), 4.0F);
  equal(_mlir_ciface_sisal_vector_greatest(&extremes, -4, -3, 2), infinity);
  equal(_mlir_ciface_sisal_vector_least(&extremes, -4, -3, 2), -infinity);
  equal(_mlir_ciface_sisal_vector_greatest(&extremes, -4, max, min), -infinity);
  equal(_mlir_ciface_sisal_vector_least(&extremes, -4, max, min), infinity);
  equal(_mlir_ciface_sisal_negated_greatest(&extremes, -4, -2, -1), 8.0F);
  equal(_mlir_ciface_sisal_negated_least(&extremes, -4, 0, 1), -7.0F);
  equal(_mlir_ciface_sisal_negated_greatest(&extremes, -4, max, min),
        -infinity);
  equal(_mlir_ciface_sisal_negated_least(&extremes, -4, max, min), infinity);
  for (auto reduce :
       {_mlir_ciface_sisal_vector_greatest, _mlir_ciface_sisal_vector_least,
        _mlir_ciface_sisal_negated_greatest,
        _mlir_ciface_sisal_negated_least}) {
    equal(std::isnan(reduce(&extremes, -4, -4, 0)), true);
    equal(std::isnan(reduce(&extremes, -4, 0, 3)), true);
  }
  std::vector<float> signs{-0.0F, 0.0F, -0.0F};
  auto signedZeros = arrayView(signs);
  for (int32_t start : {0, 1}) {
    equal(std::signbit(_mlir_ciface_sisal_vector_greatest(&signedZeros, 0,
                                                          start, start + 1)),
          false);
    equal(std::signbit(_mlir_ciface_sisal_vector_least(&signedZeros, 0, start,
                                                       start + 1)),
          true);
    equal(std::signbit(_mlir_ciface_sisal_negated_greatest(&signedZeros, 0,
                                                           start, start + 1)),
          false);
    equal(std::signbit(_mlir_ciface_sisal_negated_least(&signedZeros, 0, start,
                                                        start + 1)),
          true);
  }
  equal(_mlir_ciface_sisal_divide(1.0F, 3.0F), 1.0F / 3.0F);
  equal(_mlir_ciface_sisal_divide(infinity, -2.0F), -infinity);
  equal(std::isnan(_mlir_ciface_sisal_divide(1.0F, nan)), true);
  equal(std::signbit(_mlir_ciface_sisal_divide(-0.0F, 3.0F)), true);
  equal(
      _mlir_ciface_sisal_divide(std::numeric_limits<float>::denorm_min(), 2.0F),
      0.0F);
  equal(_mlir_ciface_sisal_division_precedence(8.0F), -2.0F);
  equal(_mlir_ciface_sisal_guarded_division(5.0F, -0.0F), 5.0F);
  equal(_mlir_ciface_sisal_guarded_division(5.0F, 2.0F), 2.5F);
  equal(_mlir_ciface_sisal_scaled_sum(&a, 0, 2, 2.0F), 4.0F);
  equal(_mlir_ciface_sisal_scaled_sum(&a, 0, 0, 0.0F), 0.0F);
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
  auto activationArray = arrayView(activations);
  equal(_mlir_ciface_sisal_relu_sum(&activationArray, -2, -2, 1), 6.0F);
  equal(_mlir_ciface_sisal_relu_sum(&activationArray, -2, max, min), 0.0F);
  equal(_mlir_ciface_sisal_guarded_sum(&activationArray, -2, -3, 1), 3.0F);
  equal(_mlir_ciface_sisal_relu_array_sum(&activationArray, -2, -2, 1), 6.0F);
  equal(_mlir_ciface_sisal_relu_array_sum(&activationArray, -2, max, min),
        0.0F);
  std::vector<float> special{nan, -0.0F, -infinity, infinity};
  auto specialArray = arrayView(special);
  float zero = _mlir_ciface_sisal_relu_array_sum(&specialArray, 0, 0, 2);
  equal(zero, 0.0F);
  equal(std::signbit(zero), false);
  equal(_mlir_ciface_sisal_relu_array_sum(&specialArray, 0, 3, 3), infinity);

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
    auto lhs = arrayView(left), rhs = arrayView(right);
    equal(
        _mlir_ciface_sisal_squared_distance(&lhs, -3, &rhs, -3, -3, length - 4),
        expected);
    equal(
        _mlir_ciface_sisal_helper_distance(&lhs, -3, &rhs, -3, -3, length - 4),
        expected);
  }
}
