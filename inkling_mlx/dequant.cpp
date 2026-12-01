#include "ggml.h"
#include <cstring>
#include <cstdint>

extern "C" {

void ggml_dequant_init(void) {
    struct ggml_init_params params = {
        /*.mem_size   =*/ 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx) {
        ggml_free(ctx);
    }
}

int32_t ggml_dequant_to_f32(int32_t ggml_type_id, const void * src, float * dst, int64_t n_elems) {
    enum ggml_type t = (enum ggml_type) ggml_type_id;
    if (t == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n_elems * sizeof(float));
        return 0;
    }
    const struct ggml_type_traits * traits = ggml_get_type_traits(t);
    if (!traits || !traits->to_float) {
        return -1;
    }
    traits->to_float(src, dst, n_elems);
    return 0;
}

int64_t ggml_dequant_row_bytes(int32_t ggml_type_id, int64_t ne0) {
    return (int64_t) ggml_row_size((enum ggml_type) ggml_type_id, ne0);
}

}
