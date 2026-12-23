/**
 * Copyright 2023-2024, XGBoost Contributors
 */
#pragma once
#include <cstdint>  // for int32_t, int8_t

#include "comm.h"
#include "xgboost/collective/result.h"
#include "xgboost/span.h"

namespace xgboost::collective::cpu_impl {
Result Broadcast(Comm const& comm, common::Span<std::int8_t> data, std::int32_t root);
}
