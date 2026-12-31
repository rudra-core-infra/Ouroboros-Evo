#ifndef OUROBOROS_EVO_ARROW_C_ABI_H
#define OUROBOROS_EVO_ARROW_C_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Official Zero-Dependency Apache Arrow C Data Interface
 * Specification: https://arrow.apache.org/docs/format/CDataInterface.html
 * ABI-compatible with PyArrow (_export_to_c), DuckDB, Polars, and arrow-rs.
 */
#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE 2
#define ARROW_FLAG_MAP_KEYS_SORTED 4

struct ArrowSchema {
    const char* format;
    const char* name;
    const char* metadata;
    int64_t     flags;
    int64_t     n_children;
    struct ArrowSchema** children;
    struct ArrowSchema*  dictionary;
    void (*release)(struct ArrowSchema*);
    void* private_data;
};

struct ArrowArray {
    int64_t     length;
    int64_t     null_count;
    int64_t     offset;
    int64_t     n_buffers;
    int64_t     n_children;
    const void** buffers;
    struct ArrowArray** children;
    struct ArrowArray*  dictionary;
    void (*release)(struct ArrowArray*);
    void* private_data;
};

#endif /* ARROW_C_DATA_INTERFACE */

/* Strict zero-copy validation helpers (implemented in src/arrow_bridge.cpp) */
int32_t ouro_arrow_validate_primitive(const struct ArrowArray*  array,
                                      const struct ArrowSchema* schema,
                                      const char*               expected_format,
                                      const void**              out_data,
                                      size_t*                   out_len);

int32_t ouro_arrow_validate_i32(const struct ArrowArray*  array,
                                const struct ArrowSchema* schema,
                                const int32_t**           out_data,
                                size_t*                   out_len);

int32_t ouro_arrow_validate_u8(const struct ArrowArray*  array,
                               const struct ArrowSchema* schema,
                               const uint8_t**           out_data,
                               size_t*                   out_len);

int32_t ouro_arrow_validate_i64(const struct ArrowArray*  array,
                                const struct ArrowSchema* schema,
                                const int64_t**           out_data,
                                size_t*                   out_len);

#ifdef __cplusplus
}
#endif

#endif /* OUROBOROS_EVO_ARROW_C_ABI_H */
