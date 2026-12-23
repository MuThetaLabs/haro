#include "common.h"
#include "dequantize.h"
#include "fa_common.metal"

#define FA_TYPES \
    half,  \
    half,  \
    half,  \
    float, \
    float, \
    float

typedef decltype(kernel_flash_attn_ext<FA_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 128, 128>) flash_attn_ext_t;

template [[host_name("kernel_flash_attn_ext_tqt_kv4_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_tqt_kv4, 8, dequantize_tqt_kv4, block_tqt_kv4, 8, dequantize_tqt_kv4, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tqt_kv4_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_tqt_kv4, 8, dequantize_tqt_kv4, block_tqt_kv4, 8, dequantize_tqt_kv4, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tqt_kv4_dk512_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES, block_tqt_kv4, 8, dequantize_tqt_kv4, block_tqt_kv4, 8, dequantize_tqt_kv4, 512, 512>;

#undef FA_TYPES
