// Sparse features: float32, compressed by column, row indices ascending.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "ngb/config.h"
#include "tree/hist/binning.h"

namespace ngb {

struct SparseMatrix {
  intp n = 0, p = 0;
  std::vector<std::int32_t> indptr;   // p + 1
  std::vector<std::int32_t> indices;  // row of each entry
  std::vector<float> data;

  // Quantile bins for the histogram tree builders, computed on first use.
  const BinnedMatrix& EnsureBinned(int max_bin, int n_threads, Communicator* comm = nullptr) const {
    if (!binned_ || binned_max_bin_ != max_bin || comm != nullptr) {
      binned_ = std::make_shared<BinnedMatrix>(BinnedMatrix::Build(*this, max_bin, n_threads, comm));
      binned_max_bin_ = max_bin;
    }
    return *binned_;
  }

  // X[rows, :][:, cols]; rows null: all of them.
  SparseMatrix Select(const intp* rows, intp n_rows, const intp* cols, intp n_cols) const {
    SparseMatrix out;
    out.n = rows == nullptr ? n : n_rows;
    out.p = n_cols;
    out.indptr.reserve(static_cast<size_t>(n_cols) + 1);
    out.indptr.push_back(0);
    std::vector<float> dense;
    std::vector<std::uint8_t> present;
    if (rows != nullptr) {
      dense.assign(static_cast<size_t>(n), 0.0f);
      present.assign(static_cast<size_t>(n), 0);
    }
    for (intp j = 0; j < n_cols; j++) {
      const std::int32_t b = indptr[static_cast<size_t>(cols[j])], e = indptr[static_cast<size_t>(cols[j]) + 1];
      if (rows == nullptr) {
        out.indices.insert(out.indices.end(), indices.begin() + b, indices.begin() + e);
        out.data.insert(out.data.end(), data.begin() + b, data.begin() + e);
      } else {
        for (std::int32_t q = b; q < e; q++) {
          dense[static_cast<size_t>(indices[static_cast<size_t>(q)])] = data[static_cast<size_t>(q)];
          present[static_cast<size_t>(indices[static_cast<size_t>(q)])] = 1;
        }
        for (intp i = 0; i < n_rows; i++) {
          const size_t r = static_cast<size_t>(rows[i]);
          if (!present[r]) continue;
          out.indices.push_back(static_cast<std::int32_t>(i));
          out.data.push_back(dense[r]);
        }
        for (std::int32_t q = b; q < e; q++) present[static_cast<size_t>(indices[static_cast<size_t>(q)])] = 0;
      }
      out.indptr.push_back(static_cast<std::int32_t>(out.indices.size()));
    }
    return out;
  }

 private:
  mutable std::shared_ptr<BinnedMatrix> binned_;
  mutable int binned_max_bin_ = 0;
};

}  // namespace ngb
