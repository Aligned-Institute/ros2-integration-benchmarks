#include "hdc_kernel.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#define HDC_USE_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define HDC_USE_AVX2 1
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define HDC_USE_NEON 1
#endif

namespace {

inline int32_t quantize_scalar(double value, double min_val, double max_val, int32_t num_bins) noexcept {
    const double clamped = std::clamp(value, min_val, max_val);
    const double normalized = (clamped - min_val) / (max_val - min_val);
    return static_cast<int32_t>(normalized * static_cast<double>(num_bins - 1));
}

// Shift contiguous span: out[i] = (cur[i] >> bit_shift) | (prev[i] << inv_shift)
inline void shift_span_simd(
    const uint8_t* __restrict cur,
    const uint8_t* __restrict prev,
    uint8_t* __restrict out,
    size_t len,
    unsigned int bit_shift
) noexcept {
    const unsigned int inv_shift = 8u - bit_shift;
    size_t i = 0;

#if defined(HDC_USE_AVX512)
    const uint8_t right_mask_val = static_cast<uint8_t>(0xFFu >> bit_shift);
    const uint8_t left_mask_val = static_cast<uint8_t>(0xFFu << inv_shift);
    const __m512i rmask = _mm512_set1_epi8(static_cast<char>(right_mask_val));
    const __m512i lmask = _mm512_set1_epi8(static_cast<char>(left_mask_val));
    for (; i + 64 <= len; i += 64) {
        const __m512i vc = _mm512_loadu_si512(cur + i);
        const __m512i vp = _mm512_loadu_si512(prev + i);
        const __m512i sr = _mm512_and_si512(_mm512_srli_epi16(vc, static_cast<int>(bit_shift)), rmask);
        const __m512i sl = _mm512_and_si512(_mm512_slli_epi16(vp, static_cast<int>(inv_shift)), lmask);
        _mm512_storeu_si512(out + i, _mm512_or_si512(sr, sl));
    }
#elif defined(HDC_USE_AVX2)
    const uint8_t right_mask_val = static_cast<uint8_t>(0xFFu >> bit_shift);
    const uint8_t left_mask_val = static_cast<uint8_t>(0xFFu << inv_shift);
    const __m256i rmask = _mm256_set1_epi8(static_cast<char>(right_mask_val));
    const __m256i lmask = _mm256_set1_epi8(static_cast<char>(left_mask_val));
    for (; i + 32 <= len; i += 32) {
        const __m256i vc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur + i));
        const __m256i vp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev + i));
        const __m256i sr = _mm256_and_si256(_mm256_srli_epi16(vc, static_cast<int>(bit_shift)), rmask);
        const __m256i sl = _mm256_and_si256(_mm256_slli_epi16(vp, static_cast<int>(inv_shift)), lmask);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_or_si256(sr, sl));
    }
#elif defined(HDC_USE_NEON)
    const int8x16_t v_rshift = vdupq_n_s8(-static_cast<int8_t>(bit_shift));
    const int8x16_t v_lshift = vdupq_n_s8(static_cast<int8_t>(inv_shift));
    for (; i + 16 <= len; i += 16) {
        const uint8x16_t vc = vld1q_u8(cur + i);
        const uint8x16_t vp = vld1q_u8(prev + i);
        const uint8x16_t sr = vshlq_u8(vc, v_rshift);
        const uint8x16_t sl = vshlq_u8(vp, v_lshift);
        vst1q_u8(out + i, vorrq_u8(sr, sl));
    }
#endif

    for (; i < len; ++i) {
        out[i] = static_cast<uint8_t>((cur[i] >> bit_shift) | (prev[i] << inv_shift));
    }
}

}  // namespace

struct HDCSupervisorHandle {
    size_t nbytes;
    size_t window_size;
    int32_t num_bins;
    double anomaly_threshold;
    double torque_min;
    double torque_max;
    double accel_min;
    double accel_max;
    int32_t expected_torque_bin;
    int32_t absence_torque_bin_max;

    std::vector<uint8_t> bound_torque;   // [num_bins * nbytes]
    std::vector<uint8_t> bound_accel;    // [num_bins * nbytes]
    std::vector<uint8_t> role_absence;   // [nbytes]
    std::vector<uint8_t> nominal_sig;    // [nbytes]

    // Pre-allocated ring buffer & scratchpads (zero heap allocations in step())
    std::vector<uint8_t> ring_buf;       // [window_size * nbytes]
    std::vector<uint8_t> perm_buf;       // [window_size * nbytes]
    std::vector<uint8_t> active_sig;     // [nbytes]
    std::vector<uint8_t> tmp_vec;        // [nbytes]

    size_t ring_head = 0;
    size_t ring_count = 0;
    bool has_prev = false;
    double prev_velocity = 0.0;
    double prev_timestamp = 0.0;
};

extern "C" {

const char* hdc_simd_backend(void) {
#if defined(HDC_USE_AVX512)
    return "AVX-512";
#elif defined(HDC_USE_AVX2)
    return "AVX2";
#elif defined(HDC_USE_NEON)
    return "ARM_NEON";
#else
    return "SCALAR_CPP20";
#endif
}

void hdc_bind(const uint8_t* __restrict a, const uint8_t* __restrict b, uint8_t* __restrict out, size_t nbytes) {
    size_t i = 0;
#if defined(HDC_USE_AVX512)
    for (; i + 64 <= nbytes; i += 64) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        _mm512_storeu_si512(out + i, _mm512_xor_si512(va, vb));
    }
#elif defined(HDC_USE_AVX2)
    for (; i + 32 <= nbytes; i += 32) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_xor_si256(va, vb));
    }
#elif defined(HDC_USE_NEON)
    for (; i + 16 <= nbytes; i += 16) {
        const uint8x16_t va = vld1q_u8(a + i);
        const uint8x16_t vb = vld1q_u8(b + i);
        vst1q_u8(out + i, veorq_u8(va, vb));
    }
#endif
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t wa, wb;
        std::memcpy(&wa, a + i, 8);
        std::memcpy(&wb, b + i, 8);
        const uint64_t wr = wa ^ wb;
        std::memcpy(out + i, &wr, 8);
    }
    for (; i < nbytes; ++i) {
        out[i] = static_cast<uint8_t>(a[i] ^ b[i]);
    }
}

void hdc_permute(const uint8_t* __restrict in, uint8_t* __restrict out, size_t nbytes, int64_t shift) {
    if (nbytes == 0) {
        return;
    }
    const int64_t total_bits = static_cast<int64_t>(nbytes) * 8;
    int64_t s = shift % total_bits;
    if (s < 0) {
        s += total_bits;
    }
    if (s == 0) {
        if (in != out) {
            std::memcpy(out, in, nbytes);
        }
        return;
    }

    const size_t byte_shift = static_cast<size_t>(s / 8);
    const unsigned int bit_shift = static_cast<unsigned int>(s % 8);

    if (bit_shift == 0) {
        // Pure cyclic byte rotation: out[i] = in[(i - byte_shift) mod nbytes]
        const size_t tail = nbytes - byte_shift;
        std::memcpy(out, in + tail, byte_shift);
        std::memcpy(out + byte_shift, in, tail);
        return;
    }

    // out[i] = (in[(i - byte_shift) % n] >> bit_shift) | (in[(i - byte_shift - 1) % n] << (8 - bit_shift))
    // Split into contiguous non-wrapping spans for full SIMD throughput.
    const size_t tail = nbytes - byte_shift;
    const unsigned int inv_shift = 8u - bit_shift;

    if (byte_shift == 0) {
        out[0] = static_cast<uint8_t>((in[0] >> bit_shift) | (in[nbytes - 1] << inv_shift));
        if (nbytes > 1) {
            shift_span_simd(in + 1, in, out + 1, nbytes - 1, bit_shift);
        }
        return;
    }

    // Span 1: i in [0, byte_shift) -> cur = in[tail + i], prev = in[tail + i - 1]
    // Note: tail = nbytes - byte_shift >= 1, so tail - 1 >= 0.
    shift_span_simd(in + tail, in + tail - 1, out, byte_shift, bit_shift);

    // Boundary: i = byte_shift -> cur = in[0], prev = in[nbytes - 1]
    out[byte_shift] = static_cast<uint8_t>((in[0] >> bit_shift) | (in[nbytes - 1] << inv_shift));

    // Span 2: i in [byte_shift + 1, nbytes) -> cur = in[1..tail-1], prev = in[0..tail-2]
    if (tail > 1) {
        shift_span_simd(in + 1, in, out + byte_shift + 1, tail - 1, bit_shift);
    }
}

void hdc_bundle3(
    const uint8_t* __restrict v0,
    const uint8_t* __restrict v1,
    const uint8_t* __restrict v2,
    uint8_t* __restrict out,
    size_t nbytes
) {
    size_t i = 0;
#if defined(HDC_USE_AVX512)
    for (; i + 64 <= nbytes; i += 64) {
        const __m512i a = _mm512_loadu_si512(v0 + i);
        const __m512i b = _mm512_loadu_si512(v1 + i);
        const __m512i c = _mm512_loadu_si512(v2 + i);
        // Majority(a, b, c) truth table = 0xE8 in a single VPTERNLOGD instruction
        _mm512_storeu_si512(out + i, _mm512_ternarylogic_epi32(a, b, c, 0xE8));
    }
#elif defined(HDC_USE_AVX2)
    for (; i + 32 <= nbytes; i += 32) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v0 + i));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v1 + i));
        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v2 + i));
        const __m256i maj = _mm256_or_si256(
            _mm256_and_si256(a, b),
            _mm256_and_si256(c, _mm256_or_si256(a, b))
        );
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), maj);
    }
#elif defined(HDC_USE_NEON)
    for (; i + 16 <= nbytes; i += 16) {
        const uint8x16_t a = vld1q_u8(v0 + i);
        const uint8x16_t b = vld1q_u8(v1 + i);
        const uint8x16_t c = vld1q_u8(v2 + i);
        const uint8x16_t maj = vorrq_u8(vandq_u8(a, b), vandq_u8(c, vorrq_u8(a, b)));
        vst1q_u8(out + i, maj);
    }
#endif
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t a, b, c;
        std::memcpy(&a, v0 + i, 8);
        std::memcpy(&b, v1 + i, 8);
        std::memcpy(&c, v2 + i, 8);
        const uint64_t maj = (a & b) | (c & (a | b));
        std::memcpy(out + i, &maj, 8);
    }
    for (; i < nbytes; ++i) {
        const uint8_t a = v0[i], b = v1[i], c = v2[i];
        out[i] = static_cast<uint8_t>((a & b) | (c & (a | b)));
    }
}

void hdc_bundle5(
    const uint8_t* __restrict v0,
    const uint8_t* __restrict v1,
    const uint8_t* __restrict v2,
    const uint8_t* __restrict v3,
    const uint8_t* __restrict v4,
    uint8_t* __restrict out,
    size_t nbytes
) {
    size_t i = 0;
#if defined(HDC_USE_AVX512)
    for (; i + 64 <= nbytes; i += 64) {
        const __m512i a0 = _mm512_loadu_si512(v0 + i);
        const __m512i a1 = _mm512_loadu_si512(v1 + i);
        const __m512i a2 = _mm512_loadu_si512(v2 + i);
        const __m512i a3 = _mm512_loadu_si512(v3 + i);
        const __m512i a4 = _mm512_loadu_si512(v4 + i);
        // Full adder on (a0, a1, a2) -> s1 (XOR3 = 0x96), c1 (MAJ3 = 0xE8)
        const __m512i s1 = _mm512_ternarylogic_epi32(a0, a1, a2, 0x96);
        const __m512i c1 = _mm512_ternarylogic_epi32(a0, a1, a2, 0xE8);
        // Half adder on (a3, a4) -> s2, c2
        const __m512i s2 = _mm512_xor_si512(a3, a4);
        const __m512i c2 = _mm512_and_si512(a3, a4);
        // Majority(>=3 of 5) = (c1 & c2) | ((c1 | c2) & (s1 | s2))
        const __m512i maj = _mm512_ternarylogic_epi32(c1, c2, _mm512_or_si512(s1, s2), 0xE8);
        _mm512_storeu_si512(out + i, maj);
    }
#elif defined(HDC_USE_AVX2)
    for (; i + 32 <= nbytes; i += 32) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v0 + i));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v1 + i));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v2 + i));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v3 + i));
        const __m256i a4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v4 + i));
        const __m256i x01 = _mm256_xor_si256(a0, a1);
        const __m256i s1 = _mm256_xor_si256(x01, a2);
        const __m256i c1 = _mm256_or_si256(_mm256_and_si256(a0, a1), _mm256_and_si256(a2, x01));
        const __m256i s2 = _mm256_xor_si256(a3, a4);
        const __m256i c2 = _mm256_and_si256(a3, a4);
        const __m256i maj = _mm256_or_si256(
            _mm256_and_si256(c1, c2),
            _mm256_and_si256(_mm256_or_si256(c1, c2), _mm256_or_si256(s1, s2))
        );
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), maj);
    }
#elif defined(HDC_USE_NEON)
    for (; i + 16 <= nbytes; i += 16) {
        const uint8x16_t a0 = vld1q_u8(v0 + i);
        const uint8x16_t a1 = vld1q_u8(v1 + i);
        const uint8x16_t a2 = vld1q_u8(v2 + i);
        const uint8x16_t a3 = vld1q_u8(v3 + i);
        const uint8x16_t a4 = vld1q_u8(v4 + i);
        const uint8x16_t x01 = veorq_u8(a0, a1);
        const uint8x16_t s1 = veorq_u8(x01, a2);
        const uint8x16_t c1 = vorrq_u8(vandq_u8(a0, a1), vandq_u8(a2, x01));
        const uint8x16_t s2 = veorq_u8(a3, a4);
        const uint8x16_t c2 = vandq_u8(a3, a4);
        const uint8x16_t maj = vorrq_u8(
            vandq_u8(c1, c2),
            vandq_u8(vorrq_u8(c1, c2), vorrq_u8(s1, s2))
        );
        vst1q_u8(out + i, maj);
    }
#endif
    for (; i + 8 <= nbytes; i += 8) {
        uint64_t a0, a1, a2, a3, a4;
        std::memcpy(&a0, v0 + i, 8);
        std::memcpy(&a1, v1 + i, 8);
        std::memcpy(&a2, v2 + i, 8);
        std::memcpy(&a3, v3 + i, 8);
        std::memcpy(&a4, v4 + i, 8);
        const uint64_t x01 = a0 ^ a1;
        const uint64_t s1 = x01 ^ a2;
        const uint64_t c1 = (a0 & a1) | (a2 & x01);
        const uint64_t s2 = a3 ^ a4;
        const uint64_t c2 = a3 & a4;
        const uint64_t maj = (c1 & c2) | ((c1 | c2) & (s1 | s2));
        std::memcpy(out + i, &maj, 8);
    }
    for (; i < nbytes; ++i) {
        const uint8_t a0 = v0[i], a1 = v1[i], a2 = v2[i], a3 = v3[i], a4 = v4[i];
        const uint8_t x01 = static_cast<uint8_t>(a0 ^ a1);
        const uint8_t s1 = static_cast<uint8_t>(x01 ^ a2);
        const uint8_t c1 = static_cast<uint8_t>((a0 & a1) | (a2 & x01));
        const uint8_t s2 = static_cast<uint8_t>(a3 ^ a4);
        const uint8_t c2 = static_cast<uint8_t>(a3 & a4);
        out[i] = static_cast<uint8_t>((c1 & c2) | ((c1 | c2) & (s1 | s2)));
    }
}

double hdc_hamming_distance(const uint8_t* __restrict a, const uint8_t* __restrict b, size_t nbytes) {
    if (nbytes == 0) {
        return 0.0;
    }
    uint64_t total_bits_set = 0;
    size_t i = 0;

#if defined(HDC_USE_AVX512) && defined(__AVX512VPOPCNTDQ__)
    __m512i acc = _mm512_setzero_si512();
    for (; i + 64 <= nbytes; i += 64) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(va, vb)));
    }
    alignas(64) uint64_t lanes[8];
    _mm512_store_si512(lanes, acc);
    for (int k = 0; k < 8; ++k) {
        total_bits_set += lanes[k];
    }
#elif defined(HDC_USE_NEON)
    // Accumulate 16-byte NEON vcntq_u8 chunks without uint8 overflow (max 31 chunks = 248 <= 255)
    while (i + 16 <= nbytes) {
        uint8x16_t local_acc = vdupq_n_u8(0);
        const size_t batch_end = std::min(nbytes & ~static_cast<size_t>(15), i + 16 * 30);
        for (; i < batch_end; i += 16) {
            const uint8x16_t diff = veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i));
            local_acc = vaddq_u8(local_acc, vcntq_u8(diff));
        }
        total_bits_set += static_cast<uint64_t>(vaddlvq_u8(local_acc));
    }
#endif

    for (; i + 8 <= nbytes; i += 8) {
        uint64_t wa, wb;
        std::memcpy(&wa, a + i, 8);
        std::memcpy(&wb, b + i, 8);
        total_bits_set += static_cast<uint64_t>(std::popcount(wa ^ wb));
    }
    for (; i < nbytes; ++i) {
        total_bits_set += static_cast<uint64_t>(std::popcount(static_cast<unsigned int>(a[i] ^ b[i])));
    }

    return static_cast<double>(total_bits_set) / static_cast<double>(nbytes * 8);
}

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
) {
    if (nbytes == 0 || (window_size != 3 && window_size != 5) || num_bins < 2) {
        return nullptr;
    }
    auto* h = new HDCSupervisorHandle();
    h->nbytes = nbytes;
    h->window_size = window_size;
    h->num_bins = num_bins;
    h->anomaly_threshold = anomaly_threshold;
    h->torque_min = torque_min;
    h->torque_max = torque_max;
    h->accel_min = accel_min;
    h->accel_max = accel_max;
    h->expected_torque_bin = expected_torque_bin;
    h->absence_torque_bin_max = absence_torque_bin_max;

    const size_t cb_bytes = static_cast<size_t>(num_bins) * nbytes;
    h->bound_torque.assign(bound_torque, bound_torque + cb_bytes);
    h->bound_accel.assign(bound_accel, bound_accel + cb_bytes);
    h->role_absence.assign(role_absence, role_absence + nbytes);
    h->nominal_sig.assign(nominal_sig, nominal_sig + nbytes);

    h->ring_buf.resize(window_size * nbytes, 0);
    h->perm_buf.resize(window_size * nbytes, 0);
    h->active_sig.resize(nbytes, 0);
    h->tmp_vec.resize(nbytes, 0);

    return h;
}

void hdc_supervisor_destroy(HDCSupervisorHandle* handle) {
    delete handle;
}

void hdc_supervisor_reset(HDCSupervisorHandle* handle) {
    if (!handle) {
        return;
    }
    handle->ring_head = 0;
    handle->ring_count = 0;
    handle->has_prev = false;
    handle->prev_velocity = 0.0;
    handle->prev_timestamp = 0.0;
}

void hdc_supervisor_set_nominal(
    HDCSupervisorHandle* handle,
    const uint8_t* nominal_sig,
    int32_t expected_torque_bin
) {
    if (!handle || !nominal_sig) {
        return;
    }
    std::memcpy(handle->nominal_sig.data(), nominal_sig, handle->nbytes);
    handle->expected_torque_bin = expected_torque_bin;
    hdc_supervisor_reset(handle);
}

void hdc_supervisor_set_absence_max(
    HDCSupervisorHandle* handle,
    int32_t absence_torque_bin_max
) {
    if (!handle) {
        return;
    }
    handle->absence_torque_bin_max = absence_torque_bin_max;
}

HDCStepResult hdc_supervisor_step(
    HDCSupervisorHandle* handle,
    double effort,
    double velocity,
    double timestamp,
    int32_t has_expected_effort,
    double expected_effort,
    uint8_t* out_absence_vec
) {
    const auto t0 = std::chrono::steady_clock::now();

    double current_accel = 0.0;
    if (handle->has_prev) {
        const double dt = timestamp - handle->prev_timestamp;
        if (dt > 0.0) {
            current_accel = (velocity - handle->prev_velocity) / dt;
        }
    }
    handle->has_prev = true;
    handle->prev_velocity = velocity;
    handle->prev_timestamp = timestamp;

    const int32_t t_bin = quantize_scalar(effort, handle->torque_min, handle->torque_max, handle->num_bins);
    const int32_t a_bin = quantize_scalar(current_accel, handle->accel_min, handle->accel_max, handle->num_bins);

    const size_t nb = handle->nbytes;
    const size_t ws = handle->window_size;

    // Write bound step vector directly into ring buffer slot
    const size_t write_slot = (handle->ring_count < ws)
        ? handle->ring_count
        : handle->ring_head;
    uint8_t* dst = handle->ring_buf.data() + write_slot * nb;
    hdc_bind(
        handle->bound_torque.data() + static_cast<size_t>(t_bin) * nb,
        handle->bound_accel.data() + static_cast<size_t>(a_bin) * nb,
        dst,
        nb
    );

    if (handle->ring_count < ws) {
        handle->ring_count++;
    } else {
        handle->ring_head = (handle->ring_head + 1) % ws;
    }

    if (handle->ring_count < ws) {
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        return HDCStepResult{0, 0, 0.0, t_bin, a_bin, us, 0, 0};
    }

    // Temporal permutation from oldest (shift=0) to newest (shift=ws-1)
    for (size_t k = 0; k < ws; ++k) {
        const size_t slot = (handle->ring_head + k) % ws;
        const uint8_t* src = handle->ring_buf.data() + slot * nb;
        uint8_t* pdst = handle->perm_buf.data() + k * nb;
        hdc_permute(src, pdst, nb, static_cast<int64_t>(k));
    }

    // Holographic bit-sliced majority bundle
    if (ws == 5) {
        hdc_bundle5(
            handle->perm_buf.data() + 0 * nb,
            handle->perm_buf.data() + 1 * nb,
            handle->perm_buf.data() + 2 * nb,
            handle->perm_buf.data() + 3 * nb,
            handle->perm_buf.data() + 4 * nb,
            handle->active_sig.data(),
            nb
        );
    } else {
        hdc_bundle3(
            handle->perm_buf.data() + 0 * nb,
            handle->perm_buf.data() + 1 * nb,
            handle->perm_buf.data() + 2 * nb,
            handle->active_sig.data(),
            nb
        );
    }

    // Hardware POPCNT Hamming distance
    const double dist = hdc_hamming_distance(
        handle->active_sig.data(),
        handle->nominal_sig.data(),
        nb
    );

    // Socratic absence gate & invertible AbsenceSignal materialization
    const int32_t exp_t_bin = has_expected_effort
        ? quantize_scalar(expected_effort, handle->torque_min, handle->torque_max, handle->num_bins)
        : handle->expected_torque_bin;
    const bool payload_drop = (dist > handle->anomaly_threshold) && (t_bin <= handle->absence_torque_bin_max);

    int32_t has_absence = 0;
    if (payload_drop && out_absence_vec != nullptr) {
        hdc_bind(
            handle->bound_torque.data() + static_cast<size_t>(exp_t_bin) * nb,
            handle->active_sig.data(),
            handle->tmp_vec.data(),
            nb
        );
        hdc_bind(handle->role_absence.data(), handle->tmp_vec.data(), out_absence_vec, nb);
        has_absence = 1;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    return HDCStepResult{
        1,
        payload_drop ? 1 : 0,
        dist,
        t_bin,
        a_bin,
        us,
        payload_drop ? exp_t_bin : 0,
        has_absence
    };
}

}  // extern "C"
