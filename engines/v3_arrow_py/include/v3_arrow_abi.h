#ifndef OUROBOROS_EVO_V3_3_ARROW_ABI_H
#define OUROBOROS_EVO_V3_3_ARROW_ABI_H

#include "v3_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Official zero-dependency Apache Arrow C Data Interface structs */
#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE           2
#define ARROW_FLAG_MAP_KEYS_SORTED    4

struct ArrowSchema {
    const char* format;
    const char* name;
    const char* metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema** children;
    struct ArrowSchema* dictionary;
    void (*release)(struct ArrowSchema*);
    void* private_data;
};

struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void** buffers;
    struct ArrowArray** children;
    struct ArrowArray* dictionary;
    void (*release)(struct ArrowArray*);
    void* private_data;
};

#endif /* ARROW_C_DATA_INTERFACE */

/* Import Arrow arrays into compressed V3Column (supports NULL bitmaps & offset != 0!) */
int32_t ouro_v3_arrow_import_i32(const struct ArrowSchema* schema,
                                 const struct ArrowArray* array,
                                 V3Column* out_col,
                                 size_t* out_raw_bytes);

int32_t ouro_v3_arrow_import_f64(const struct ArrowSchema* schema,
                                 const struct ArrowArray* array,
                                 V3Column* out_col,
                                 size_t* out_raw_bytes);

int32_t ouro_v3_arrow_import_str(const struct ArrowSchema* schema,
                                 const struct ArrowArray* array,
                                 V3Column* out_col,
                                 size_t* out_raw_bytes);

#ifdef __cplusplus
}
#endif

#endif /* OUROBOROS_EVO_V3_3_ARROW_ABI_H */
