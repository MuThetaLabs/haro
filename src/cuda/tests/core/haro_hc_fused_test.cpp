// haro_hc_fused_test.cpp - r3: the HARO_HC_FUSED hc0/hc1 read against the r2c read, bit for bit, and timed.
//
//     haro-hc-fused-test [iters=200] [T min=1] [T max=8] [cold sets=48] [json out]
//
// Mode 0 is the r2c read (gr_down_q8_fast_kernel + gr_up_q8_tc_kernel). Mode 1 computes SiLU(lo) once per 32-row
// group in the down kernel's last block; mode 2 adds a programmatic dependent launch of the up kernel (sm_90+).
// Every output (R in place, rs, inject, mixed, the q8_1 image of mixed) of modes 1 and 2 must equal mode 0's bytes.
// Exit 0 and HARO_HC_FUSED_TEST_PASS only when every comparison is equal.
#include <cstdio>
#include <cstdlib>

extern "C" int haro_hc_fused_selftest(int iters, int t_lo, int t_hi, int cold_sets, const char* json_path);

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    const int t_lo = argc > 2 ? std::atoi(argv[2]) : 1;
    const int t_hi = argc > 3 ? std::atoi(argv[3]) : 8;
    const int cold = argc > 4 ? std::atoi(argv[4]) : 48;
    const char* json = argc > 5 ? argv[5] : "";
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("haro-hc-fused-test: iters=%d T=%d..%d cold_sets=%d\n", iters, t_lo, t_hi, cold);
    return haro_hc_fused_selftest(iters, t_lo, t_hi, cold, json);
}
