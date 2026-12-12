#[repr(C)]
struct Vector {
    allocated: *const f32,
    aligned: *const f32,
    offset: i64,
    length: i64,
    stride: i64,
}

impl From<&[f32]> for Vector {
    fn from(data: &[f32]) -> Self {
        Self {
            allocated: data.as_ptr(),
            aligned: data.as_ptr(),
            offset: 0,
            length: i64::try_from(data.len()).unwrap(),
            stride: 1,
        }
    }
}

unsafe extern "C" {
    fn _mlir_ciface_sisal_dot_product(a: &Vector, a_lo: i32, b: &Vector, b_lo: i32, n: i32) -> f32;
    fn _mlir_ciface_sisal_range_sum(lo: i32, hi: i32) -> i32;
    fn _mlir_ciface_sisal_nested(n: i32) -> i32;
    fn _mlir_ciface_sisal_arithmetic(a: i32, b: i32) -> i32;
    fn _mlir_ciface_sisal_constant() -> f32;
    fn _mlir_ciface_sisal_scoped(x: i32) -> i32;
    fn _mlir_ciface_sisal_squared_distance(
        a: &Vector,
        a_lo: i32,
        b: &Vector,
        b_lo: i32,
        lo: i32,
        hi: i32,
    ) -> f32;
    fn _mlir_ciface_sisal_range_element(lo: i32, hi: i32, k: i32) -> i32;
    fn _mlir_ciface_sisal_sum_rows() -> i32;
}

fn dot(a: &[f32], a_lo: i32, b: &[f32], b_lo: i32, n: i32) -> f32 {
    // Both descriptors borrow live contiguous slices for the duration of this call.
    unsafe { _mlir_ciface_sisal_dot_product(&a.into(), a_lo, &b.into(), b_lo, n) }
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("below-origin") => {
            dot(&[1.0], 2, &[1.0], 1, 1);
        }
        Some("past-end") => {
            dot(&[1.0], 1, &[1.0], 1, 2);
        }
        Some("wide-offset") => {
            dot(&[1.0], i32::MIN, &[1.0], 1, 1);
        }
        Some("sum-overflow") => unsafe {
            _mlir_ciface_sisal_range_sum(i32::MAX - 1, i32::MAX);
        },
        Some("product-overflow") => unsafe {
            _mlir_ciface_sisal_arithmetic(0, i32::MIN);
        },
        Some("array-below") => unsafe {
            _mlir_ciface_sisal_range_element(-2, 0, -3);
        },
        Some("array-above") => unsafe {
            _mlir_ciface_sisal_range_element(-2, 0, 1);
        },
        Some("array-empty") => unsafe {
            _mlir_ciface_sisal_range_element(9, 8, 1);
        },
        Some("array-allocation") => unsafe {
            _mlir_ciface_sisal_range_element(i32::MIN, i32::MAX, 0);
        },
        Some(case) => panic!("unknown test case {case}"),
        None => {
            assert_eq!(
                dot(&[99.0, 2.0, 3.0, 99.0], 0, &[4.0, 5.0, 99.0], 1, 2),
                23.0
            );
            assert_eq!(dot(&[], 1, &[], 1, 0), 0.0);
            assert_eq!(
                dot(&[-0.0], 1, &[1.0], 1, 1).to_bits(),
                (-0.0_f32).to_bits()
            );
            assert_eq!(dot(&[1e20, -1e20, 1.0], 1, &[1.0; 3], 1, 3), 1.0);
            let a_data = [99.0, 2.0, 6.0, 99.0];
            let b_data = [4.0, 3.0, 99.0];
            let a = Vector::from(a_data.as_slice());
            let b = Vector::from(b_data.as_slice());
            // Both arrays cover [-1, 0], at different physical offsets.
            unsafe {
                assert_eq!(
                    _mlir_ciface_sisal_squared_distance(&a, -2, &b, -1, -1, 0),
                    13.0
                );
                assert_eq!(
                    _mlir_ciface_sisal_squared_distance(&a, -2, &b, -1, 0, 0),
                    9.0
                );
                assert_eq!(
                    _mlir_ciface_sisal_squared_distance(&a, -2, &b, -1, i32::MAX, i32::MIN),
                    0.0
                );
            }
            // These native functions take only scalar arguments by value.
            unsafe {
                assert_eq!(_mlir_ciface_sisal_range_sum(i32::MAX, i32::MAX), i32::MAX);
                assert_eq!(_mlir_ciface_sisal_range_sum(i32::MIN, i32::MIN), i32::MIN);
                assert_eq!(_mlir_ciface_sisal_range_sum(0, -1), 0);
                assert_eq!(_mlir_ciface_sisal_nested(2), 54);
                assert_eq!(_mlir_ciface_sisal_arithmetic(3, 4), -4);
                assert_eq!(_mlir_ciface_sisal_constant(), -12.5);
                assert_eq!(_mlir_ciface_sisal_scoped(7), 8);
                assert_eq!(_mlir_ciface_sisal_range_element(-3, 2, -2), -2);
                assert_eq!(
                    _mlir_ciface_sisal_range_element(i32::MIN, i32::MIN, i32::MIN),
                    i32::MIN
                );
                assert_eq!(
                    _mlir_ciface_sisal_range_element(i32::MAX, i32::MAX, i32::MAX),
                    i32::MAX
                );
                assert_eq!(_mlir_ciface_sisal_sum_rows(), 3);
            }
        }
    }
}
