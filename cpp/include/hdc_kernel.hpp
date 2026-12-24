#ifndef HDC_ROBOTICS_KERNEL_HPP
#define HDC_ROBOTICS_KERNEL_HPP

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Returns the active compile-time SIMD backend name:
 * "AVX-512", "AVX2", "ARM_NEON", or "SCALAR_CPP20".
 */
const char* hdc_simd_backend(void);

/**
 * Invertible bitwise XOR role binding: out[i] = a[i] ^ b[i].
 */
void hdc_bind(const uint8_t* a, const uint8_t* b, uint8_t* out, size_t nbytes);

/**
 * Bit-packed cyclic right-shift permutation matching numpy.packbits big-endian
 * bit order: Pi^shift(in) = roll(in, shift).
 */
void hdc_permute(const uint8_t* in, uint8_t* out, size_t nbytes, int64_t shift);

/**
 * Exact bit-sliced Boolean majority bundle for N = 3 packed hypervectors.
 */
void hdc_bundle3(
    const uint8_t* v0,
    const uint8_t* v1,
    const uint8_t* v2,
    uint8_t* out,
    size_t nbytes
);

/**
 * Exact bit-sliced Boolean majority bundle for N = 5 packed hypervectors.
 */
void hdc_bundle5(
    const uint8_t* v0,
    const uint8_t* v1,
    const uint8_t* v2,
    const uint8_t* v3,
    const uint8_t* v4,
    uint8_t* out,
    size_t nbytes
);

/**
 * Normalized Hamming distance via SIMD / hardware POPCNT in [0.0, 1.0].
 */
double hdc_hamming_distance(const uint8_t* a, const uint8_t* b, size_t nbytes);

/**
 * Opaque stateful C++20 supervisor handle for zero-allocation 1,000+ Hz loops.
 */
typedef struct HDCSupervisorHandle HDCSupervisorHandle;

/**
 * Result struct returned by hdc_supervisor_step().
 */
typedef struct HDCStepResult {
    int32_t ready;
    int32_t payload_drop;
    double hamming_distance;
    int32_t torque_bin;
    int32_t accel_bin;
    double latency_us;
    int32_t expected_torque_bin;
    int32_t has_absence_vector;
} HDCStepResult;

/**
 * Create a native C++20 supervisor initialized from pre-bound role codebooks
 * (guaranteeing 100% bit-exact parity with Python PayloadDropSupervisor).
 *
 * bound_torque: contiguous array of shape [num_bins * nbytes]
 * bound_accel:  contiguous array of shape [num_bins * nbytes]
 * role_absence: array of shape [nbytes]
 * nominal_sig:  array of shape [nbytes]
 */
HDCSupervisorHandle* hdc_supervisor_create(
    size_t nbytes,
    size_t window_size,
    int32_t num_bins,
    double anomaly_threshold,
    double torque_min,
    double torque_max,
    double accel_min,
    double accel_max,
    int32_t expected_torque_bin,
    int32_t absence_torque_bin_max,
    const uint8_t* bound_torque,
    const uint8_t* bound_accel,
    const uint8_t* role_absence,
    const uint8_t* nominal_sig
);

void hdc_supervisor_destroy(HDCSupervisorHandle* handle);

void hdc_supervisor_reset(HDCSupervisorHandle* handle);

void hdc_supervisor_set_nominal(
    HDCSupervisorHandle* handle,
    const uint8_t* nominal_sig,
    int32_t expected_torque_bin
);

void hdc_supervisor_set_absence_max(
    HDCSupervisorHandle* handle,
    int32_t absence_torque_bin_max
);

/**
 * Execute one deterministic 10,000-bit reflex audit step in native C++20.
 *
 * has_expected_effort: 1 if expected_effort is valid, 0 to use calibrated bin.
 * out_absence_vec:     optional buffer of size [nbytes] (may be NULL).
 */
HDCStepResult hdc_supervisor_step(
    HDCSupervisorHandle* handle,
    double effort,
    double velocity,
    double timestamp,
    int32_t has_expected_effort,
    double expected_effort,
    uint8_t* out_absence_vec
);

#ifdef __cplusplus
}
#endif

#endif  // HDC_ROBOTICS_KERNEL_HPP
