// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/draft/salience_head.hpp"
#include <cuda_runtime_api.h>

namespace haro::v12::salience {
// Bind validated regions from one reserved workspace. The owner retains the
// lease through the last stream reader. No host transfer occurs here.
void enqueue(const Binding&, cudaStream_t stream);
}
