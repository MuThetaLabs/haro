// haro_flash_gdn2_test.cpp - r5: HARO_FLASH_GDN2 warp-resident decoupled GDN recurrence + atomic-tail norm/Q8_1
// parity and cold-state timing test against frozen r4 split recurrence.
//
//     haro-flash-gdn2-test [iters=200] [T min=1] [T max=8] [cold_layers=30] [json out]
//
// Mode 0 = frozen r4 HARO_GDN_SPLIT=2 (gdn_step_split_c_kernel<true,16> + gdn_out_norm_kernel).
// Mode 1 = Flash-GDN2 single-launch warp-resident recurrence + atomic-tail norm/Q8_1 (0 intra-loop barriers).
// Mode 2 = Flash-GDN2 warp-resident split recurrence + 128-thread PDL gdn_out_norm_fast.
// Tests both linear verify (gdn_step_norm_multi) and tree verify (gdn_step_norm_tree) across T=t_lo..t_hi,
// verifying exact parity on y and xq (GdnQ81) and measuring cold 30-layer latency.
#include <cstdio>
#include <cstdlib>

extern "C" int haro_flash_gdn2_selftest(int iters, int t_lo, int t_hi, int cold_layers, const char* json_path);

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    const int t_lo = argc > 2 ? std::atoi(argv[2]) : 1;
    const int t_hi = argc > 3 ? std::atoi(argv[3]) : 8;
    const int cold_layers = argc > 4 ? std::atoi(argv[4]) : 30;
    const char* json = argc > 5 ? argv[5] : "";
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("haro-flash-gdn2-test: iters=%d T=%d..%d cold_layers=%d\n", iters, t_lo, t_hi, cold_layers);
    return haro_flash_gdn2_selftest(iters, t_lo, t_hi, cold_layers, json);
}
