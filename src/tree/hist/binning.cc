#include "tree/hist/binning.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>

#include "collective/communicator.h"
#include "core/parallel.h"
#include "data/sparse.h"

namespace ngb {

namespace {

// Rows used to place the cuts of one feature: all of them up to this many,
// then an evenly spaced subset (the same rows for any thread count).
constexpr intp kSketchRows = 1 << 20;

// A cut between two different values a < b: their midpoint when a float32 lies
// strictly between them, else a itself, so that "x <= cut" separates them.
inline float CutBetween(float a, float b) {
  float mid = static_cast<float>((static_cast<double>(a) + static_cast<double>(b)) / 2.0);
  if (mid >= a && mid < b) return mid;
  return a;
}

// The values of a feature that take part in placing its cuts.
void SampleValues(const float* col, intp n, intp stride, std::vector<float>* v) {
  for (intp i = 0; i < n; i += stride) {
    float x = col[i];
    if (x == x) v->push_back(x);
  }
}

// Cuts from the sampled values (any order; sorted here).
std::vector<float> CutsFromValues(std::vector<float>& v, int n_value_bins) {
  std::vector<float> cuts;
  if (v.size() < 2) return cuts;
  std::sort(v.begin(), v.end());
  std::vector<float> uniq;
  uniq.reserve(std::min<size_t>(v.size(), 4096));
  for (float x : v)
    if (uniq.empty() || x != uniq.back()) uniq.push_back(x);
  if (static_cast<int>(uniq.size()) <= n_value_bins) {
    for (size_t i = 0; i + 1 < uniq.size(); i++) cuts.push_back(CutBetween(uniq[i], uniq[i + 1]));
    return cuts;
  }
  // Equal-count cuts over the sorted values, moved to the nearest value change.
  const size_t m = v.size();
  for (int b = 1; b < n_value_bins; b++) {
    size_t r = static_cast<size_t>((static_cast<double>(b) * static_cast<double>(m)) /
                                   static_cast<double>(n_value_bins));
    if (r == 0 || r >= m) continue;
    float lo = v[r - 1], hi = v[r];
    if (lo == hi) {
      // inside a run of equal values: cut at the end of the run
      size_t e = static_cast<size_t>(std::upper_bound(v.begin() + static_cast<std::ptrdiff_t>(r), v.end(), lo) - v.begin());
      if (e >= m) continue;
      hi = v[e];
    }
    float c = CutBetween(lo, hi);
    if (cuts.empty() || c > cuts.back()) cuts.push_back(c);
  }
  return cuts;
}

void ApplyCuts(const float* col, intp n, const std::vector<float>& cuts, std::uint8_t* dst) {
  const float* cb = cuts.data();
  const float* ce = cb + cuts.size();
  for (intp i = 0; i < n; i++) {
    float x = col[i];
    if (x != x) {
      dst[i] = static_cast<std::uint8_t>(kMissingBin);
    } else {
      // first cut c with x <= c; values above every cut fall in the last bin
      dst[i] = static_cast<std::uint8_t>(std::lower_bound(cb, ce, x) - cb);
    }
  }
}

}  // namespace

namespace {

// column(f, scratch): the n values of feature f, in `scratch` if they have to be made.
using ColumnSource = std::function<const float*(intp, std::vector<float>*)>;

BinnedMatrix BuildFrom(const ColumnSource& column, intp n, intp p, int max_bin, int n_threads, Communicator* comm) {
  BinnedMatrix b;
  b.n = n;
  b.p = p;
  b.data.resize(static_cast<size_t>(n * p));
  b.cols.resize(static_cast<size_t>(p));
  b.cuts.resize(static_cast<size_t>(p));
  const int n_value_bins = std::max(2, std::min(max_bin, 255));
  for (intp f = 0; f < p; f++) b.cols[static_cast<size_t>(f)] = b.data.data() + f * n;

  if (comm == nullptr) {
    const intp stride = n > kSketchRows ? (n + kSketchRows - 1) / kSketchRows : 1;
    ParallelTasks(p, n_threads, [&](intp f) {
      std::vector<float> v, scratch;
      v.reserve(static_cast<size_t>(n / stride + 1));
      SampleValues(column(f, &scratch), n, stride, &v);
      b.cuts[static_cast<size_t>(f)] = CutsFromValues(v, n_value_bins);
      ApplyCuts(column(f, &scratch), n, b.cuts[static_cast<size_t>(f)], b.data.data() + f * n);
    });
    return b;
  }

  // Distributed: every worker samples its rows with the stride the whole data
  // set would use; rank 0 merges the samples, places the cuts and broadcasts.
  std::int64_t n_global = n;
  comm->SumI64(&n_global, 1);
  const intp stride = n_global > kSketchRows ? (n_global + kSketchRows - 1) / kSketchRows : 1;
  std::vector<std::vector<float>> samples(static_cast<size_t>(p));
  ParallelTasks(p, n_threads, [&](intp f) {
    std::vector<float> scratch;
    SampleValues(column(f, &scratch), n, stride, &samples[static_cast<size_t>(f)]);
  });
  std::vector<std::uint8_t> packed;
  for (intp f = 0; f < p; f++) {
    const std::uint64_t count = samples[static_cast<size_t>(f)].size();
    const auto* cp = reinterpret_cast<const std::uint8_t*>(&count);
    packed.insert(packed.end(), cp, cp + 8);
    const auto* vp = reinterpret_cast<const std::uint8_t*>(samples[static_cast<size_t>(f)].data());
    packed.insert(packed.end(), vp, vp + count * sizeof(float));
  }
  std::vector<std::vector<std::uint8_t>> all = comm->Gather(packed.data(), packed.size());
  std::vector<float> flat;                                   // all cuts, feature after feature
  std::vector<std::int64_t> sizes(static_cast<size_t>(p), 0);  // cuts per feature
  if (comm->rank() == 0) {
    std::vector<std::vector<float>> merged(static_cast<size_t>(p));
    for (const auto& buf : all) {
      size_t pos = 0;
      for (intp f = 0; f < p; f++) {
        std::uint64_t count;
        std::memcpy(&count, buf.data() + pos, 8);
        pos += 8;
        auto& m = merged[static_cast<size_t>(f)];
        const size_t before = m.size();
        m.resize(before + count);
        if (count > 0) std::memcpy(m.data() + before, buf.data() + pos, count * sizeof(float));
        pos += count * sizeof(float);
      }
    }
    std::vector<std::vector<float>> cuts(static_cast<size_t>(p));
    ParallelTasks(p, n_threads, [&](intp f) {
      cuts[static_cast<size_t>(f)] = CutsFromValues(merged[static_cast<size_t>(f)], n_value_bins);
    });
    for (intp f = 0; f < p; f++) {
      sizes[static_cast<size_t>(f)] = static_cast<std::int64_t>(cuts[static_cast<size_t>(f)].size());
      flat.insert(flat.end(), cuts[static_cast<size_t>(f)].begin(), cuts[static_cast<size_t>(f)].end());
    }
  }
  comm->Broadcast(sizes.data(), sizes.size() * sizeof(std::int64_t));
  size_t total = 0;
  for (std::int64_t sz : sizes) total += static_cast<size_t>(sz);
  flat.resize(total);
  comm->Broadcast(flat.data(), total * sizeof(float));
  size_t pos = 0;
  for (intp f = 0; f < p; f++) {
    b.cuts[static_cast<size_t>(f)].assign(flat.begin() + static_cast<std::ptrdiff_t>(pos),
                                          flat.begin() + static_cast<std::ptrdiff_t>(pos + static_cast<size_t>(sizes[static_cast<size_t>(f)])));
    pos += static_cast<size_t>(sizes[static_cast<size_t>(f)]);
  }
  ParallelTasks(p, n_threads, [&](intp f) {
    std::vector<float> scratch;
    ApplyCuts(column(f, &scratch), n, b.cuts[static_cast<size_t>(f)], b.data.data() + f * n);
  });
  return b;
}

}  // namespace

BinnedMatrix BinnedMatrix::Build(const float* const* cols, intp n, intp p, int max_bin, int n_threads,
                                 Communicator* comm) {
  return BuildFrom([cols](intp f, std::vector<float>*) { return cols[f]; }, n, p, max_bin, n_threads, comm);
}

BinnedMatrix BinnedMatrix::Build(const SparseMatrix& x, int max_bin, int n_threads, Communicator* comm) {
  auto column = [&x](intp f, std::vector<float>* scratch) {
    scratch->assign(static_cast<size_t>(x.n), 0.0f);
    for (std::int32_t q = x.indptr[static_cast<size_t>(f)]; q < x.indptr[static_cast<size_t>(f) + 1]; q++)
      (*scratch)[static_cast<size_t>(x.indices[static_cast<size_t>(q)])] = x.data[static_cast<size_t>(q)];
    return static_cast<const float*>(scratch->data());
  };
  return BuildFrom(column, x.n, x.p, max_bin, n_threads, comm);
}

}  // namespace ngb
