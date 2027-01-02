// SPDX-License-Identifier: Apache-2.0
// ergo_persistent_experts_front.cuh with the shared expert's exchange inside the producer (ergo_pe8_early.cuh).
#pragma once
#define ERGO_PE_EARLY 1
#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/push/port.cuh>
#include "ergo_persistent_experts_front.cuh"
