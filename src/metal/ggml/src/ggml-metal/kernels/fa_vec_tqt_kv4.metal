#include "common.h"
#include "dequantize.h"
#include "fa_vec_common.metal"

#define FA_TYPES \
    half, \
    half, \
    half, \
    float, \
    float, \
    float

typedef decltype(kernel_flash_attn_ext_vec<FA_TYPES, half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, 128, 128, 4>) flash_attn_ext_vec_t;

template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk128_dv128")]]        kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 128, 128, 1>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk128_dv128_q1_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 128, 128, 2, 1>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk128_dv128_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 128, 128, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk128_dv128_q2_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 128, 128, 1, 2>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk128_dv128_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 128, 128, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk128_dv128_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 128, 128, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk128_dv128_q4_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 128, 128, 1, 4>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk128_dv128_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 128, 128, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk128_dv128_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 128, 128, 4, 4>;

template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk256_dv256")]]        kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 256, 256, 1>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk256_dv256_q1_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 256, 256, 2, 1>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk256_dv256_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 256, 256, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk256_dv256_q2_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 256, 256, 1, 2>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk256_dv256_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 256, 256, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk256_dv256_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 256, 256, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk256_dv256_q4_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 256, 256, 1, 4>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk256_dv256_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 256, 256, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk256_dv256_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 256, 256, 4, 4>;

template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk512_dv512")]]        kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 512, 512, 1>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk512_dv512_q1_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 512, 512, 2, 1>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk512_dv512_q1_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 512, 512, 4, 1>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk512_dv512_q2_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 512, 512, 1, 2>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk512_dv512_q2_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 512, 512, 2, 2>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk512_dv512_q2_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 512, 512, 4, 2>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk512_dv512_q4_ne1")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 512, 512, 1, 4>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk512_dv512_q4_ne2")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 512, 512, 2, 4>;
template [[host_name("kernel_flash_attn_ext_vec_tqt_kv4_dk512_dv512_q4_ne4")]] kernel flash_attn_ext_vec_t kernel_flash_attn_ext_vec<FA_TYPES, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, block_tqt_kv4, 32, dequantize_tqt_kv4_t4, 512, 512, 4, 4>;

#undef FA_TYPES
