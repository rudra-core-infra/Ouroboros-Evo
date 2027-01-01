#include "v3_arrow_abi.h"

#include <cstring>
#include <limits>
#include <vector>

namespace {

inline bool validate_common(const struct ArrowSchema* schema,
                            const struct ArrowArray* array,
                            int64_t min_buffers) {
    if (!schema || !array) return false;
    if (!schema->format) return false;
    if (array->length < 0 || array->offset < 0) return false;
    if (array->null_count < -1) return false;
    if (array->null_count > array->length) return false;
    if (array->n_buffers < min_buffers) return false;
    if (!array->buffers) return false;
    return true;
}

inline bool arrow_bit_valid(const uint8_t* raw_bm, int64_t idx) {
    if (!raw_bm) return true;
    return ((raw_bm[idx >> 3] >> (idx & 7)) & 1u) != 0;
}

/* Shift Arrow validity bitmap (handles offset > 0 cleanly!) into 64-bit aligned words */
inline bool build_shifted_bitmap(const struct ArrowArray* array,
                                 std::vector<uint64_t>& out_bm,
                                 bool& has_null) {
    has_null = false;
    const auto* raw_bm = static_cast<const uint8_t*>(array->buffers[0]);
    if (!raw_bm) return true;
    if (array->null_count == 0) return true;

    const size_t len = static_cast<size_t>(array->length);
    if (len == 0) return true;

    const size_t nwords = (len + 63) / 64;
    out_bm.assign(nwords, 0ull);
    const int64_t off = array->offset;

    if ((off & 7) == 0 && (len & 63) == 0) {
        const uint8_t* src = raw_bm + (off >> 3);
        std::memcpy(out_bm.data(), src, len >> 3);
        for (size_t w = 0; w < nwords; ++w) {
            if (out_bm[w] != ~0ull) { has_null = true; break; }
        }
    } else {
        for (size_t i = 0; i < len; ++i) {
            if (arrow_bit_valid(raw_bm, off + static_cast<int64_t>(i))) {
                out_bm[i >> 6] |= (1ull << (i & 63));
            } else {
                has_null = true;
            }
        }
    }
    return true;
}

} // namespace

extern "C" int32_t ouro_v3_arrow_import_i32(const struct ArrowSchema* schema,
                                            const struct ArrowArray* array,
                                            V3Column* out_col,
                                            size_t* out_raw_bytes) {
    if (!out_col) return OURO_V3_ERR_INVALID_ARG;
    if (!validate_common(schema, array, 2)) return OURO_V3_ERR_INVALID_ARG;
    if (std::strcmp(schema->format, "i") != 0) return OURO_V3_ERR_ARROW_FORMAT;
    if (array->length > 0 && !array->buffers[1]) return OURO_V3_ERR_INVALID_ARG;

    const size_t len = static_cast<size_t>(array->length);
    const int32_t* data = array->buffers[1]
        ? (static_cast<const int32_t*>(array->buffers[1]) + array->offset)
        : nullptr;

    std::vector<uint64_t> shifted_bm;
    bool has_null = false;
    build_shifted_bitmap(array, shifted_bm, has_null);

    if (out_raw_bytes) *out_raw_bytes = len * sizeof(int32_t) + (has_null ? ((len + 7) / 8) : 0);
    return ouro_v3_pack_i32(data, has_null ? shifted_bm.data() : nullptr, len, out_col);
}

extern "C" int32_t ouro_v3_arrow_import_f64(const struct ArrowSchema* schema,
                                            const struct ArrowArray* array,
                                            V3Column* out_col,
                                            size_t* out_raw_bytes) {
    if (!out_col) return OURO_V3_ERR_INVALID_ARG;
    if (!validate_common(schema, array, 2)) return OURO_V3_ERR_INVALID_ARG;
    if (std::strcmp(schema->format, "g") != 0) return OURO_V3_ERR_ARROW_FORMAT;
    if (array->length > 0 && !array->buffers[1]) return OURO_V3_ERR_INVALID_ARG;

    const size_t len = static_cast<size_t>(array->length);
    const double* data = array->buffers[1]
        ? (static_cast<const double*>(array->buffers[1]) + array->offset)
        : nullptr;

    std::vector<uint64_t> shifted_bm;
    bool has_null = false;
    build_shifted_bitmap(array, shifted_bm, has_null);

    if (out_raw_bytes) *out_raw_bytes = len * sizeof(double) + (has_null ? ((len + 7) / 8) : 0);
    return ouro_v3_pack_f64_alp(data, has_null ? shifted_bm.data() : nullptr, len, out_col);
}

extern "C" int32_t ouro_v3_arrow_import_str(const struct ArrowSchema* schema,
                                            const struct ArrowArray* array,
                                            V3Column* out_col,
                                            size_t* out_raw_bytes) {
    if (!out_col) return OURO_V3_ERR_INVALID_ARG;
    if (!validate_common(schema, array, 3)) return OURO_V3_ERR_INVALID_ARG;
    const bool is_u32 = (std::strcmp(schema->format, "u") == 0);
    const bool is_u64 = (std::strcmp(schema->format, "U") == 0);
    if (!is_u32 && !is_u64) return OURO_V3_ERR_ARROW_FORMAT;
    if (!array->buffers[1]) return OURO_V3_ERR_INVALID_ARG;

    const size_t len = static_cast<size_t>(array->length);
    if (len == 0) {
        if (out_raw_bytes) *out_raw_bytes = 0;
        return ouro_v3_pack_str(nullptr, nullptr, nullptr, 0, out_col);
    }

    const auto* payload = static_cast<const uint8_t*>(array->buffers[2]);
    std::vector<uint64_t> shifted_bm;
    bool has_null = false;
    build_shifted_bitmap(array, shifted_bm, has_null);
    const uint64_t* bm_ptr = has_null ? shifted_bm.data() : nullptr;

    std::vector<const uint8_t*> ptrs(len, nullptr);
    std::vector<uint32_t> lens(len, 0);
    size_t raw_payload = 0;
    const int64_t base_off = array->offset;

    if (is_u32) {
        const auto* offs = static_cast<const int32_t*>(array->buffers[1]) + base_off;
        int32_t prev = offs[0];
        if (prev < 0) return OURO_V3_ERR_INVALID_ARG;
        for (size_t i = 0; i < len; ++i) {
            const int32_t cur = offs[i + 1];
            if (cur < prev) return OURO_V3_ERR_INVALID_ARG;
            const uint32_t sl = static_cast<uint32_t>(cur - prev);
            if (sl > 0 && !payload) return OURO_V3_ERR_INVALID_ARG;
            if (!bm_ptr || ((bm_ptr[i >> 6] >> (i & 63)) & 1ull)) {
                ptrs[i] = (sl > 0) ? (payload + prev) : nullptr;
                lens[i] = sl;
                raw_payload += sl;
            }
            prev = cur;
        }
    } else {
        const auto* offs = static_cast<const int64_t*>(array->buffers[1]) + base_off;
        int64_t prev = offs[0];
        if (prev < 0) return OURO_V3_ERR_INVALID_ARG;
        for (size_t i = 0; i < len; ++i) {
            const int64_t cur = offs[i + 1];
            if (cur < prev) return OURO_V3_ERR_INVALID_ARG;
            const int64_t sl64 = cur - prev;
            if (sl64 > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                return OURO_V3_ERR_INVALID_ARG;
            }
            const uint32_t sl = static_cast<uint32_t>(sl64);
            if (sl > 0 && !payload) return OURO_V3_ERR_INVALID_ARG;
            if (!bm_ptr || ((bm_ptr[i >> 6] >> (i & 63)) & 1ull)) {
                ptrs[i] = (sl > 0) ? (payload + prev) : nullptr;
                lens[i] = sl;
                raw_payload += sl;
            }
            prev = cur;
        }
    }

    if (out_raw_bytes) {
        *out_raw_bytes = raw_payload + (len + 1) * (is_u32 ? sizeof(int32_t) : sizeof(int64_t)) +
                         (has_null ? ((len + 7) / 8) : 0);
    }
    return ouro_v3_pack_str(ptrs.data(), lens.data(), bm_ptr, len, out_col);
}
