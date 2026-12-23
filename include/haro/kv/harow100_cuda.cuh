#pragma once
#if defined(__CUDACC__)
namespace haro::kv::w100 {
__global__ void gather_page_words(const unsigned*,const unsigned*,unsigned*,unsigned);
__global__ void scatter_recent_words(const unsigned*,unsigned*,unsigned,unsigned);
}
#endif
