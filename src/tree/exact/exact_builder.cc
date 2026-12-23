// See exact_builder.h. Every numerical routine keeps the operation order of the
// scikit-learn 1.10.0 source it is ported from; comments name the original.
//
// What differs from scikit-learn is only *when* work is done, never its result.
// scikit-learn visits the features of a node one after another, and for each one
// copies its values, sorts them (carrying the row order from the previous
// feature into an unstable sort) and scans the candidate splits. Here:
//
//  - The order in which features are drawn depends only on which of them are
//    constant in the node, so it is replayed first (SimulateDraws).
//  - A feature whose values are all different has exactly one sorted order,
//    whatever order the sort starts from. Its sorted rows are kept per node
//    (starting from ExactIndex) and it is scanned without sorting.
//  - A feature with repeated or missing values depends on the order left by the
//    feature drawn before it. Such features are evaluated with scikit-learn's
//    own sort, in sequence, starting from the last order that is known for
//    certain: that of the preceding "all different" feature, or of the node.
//  - These sequences are independent of each other and run in parallel, and
//    the sort itself recurses on both sides of a partition at the same time.
//
// The winner is then picked in draw order with scikit-learn's strict ">" rule.
#include "tree/exact/exact_builder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "core/parallel.h"
#include "rng/mt19937.h"

namespace ngb {
namespace {

const double kInf = std::numeric_limits<double>::infinity();
// _tree.pyx: EPSILON = np.finfo('double').eps
const double kEpsilon = std::numeric_limits<double>::epsilon();
// _partitioner.pxd: cdef const float32_t FEATURE_THRESHOLD = 1e-7
const float kFeatureThreshold = static_cast<float>(1e-7);

// Below these sizes the bookkeeping of a parallel region costs more than it saves.
constexpr intp kParallelSortMin = 1 << 13;
constexpr intp kParallelNodeWork = 1 << 15;

// ---- sklearn/utils/_sorting.pyx -------------------------------------------

inline void SortSwap(float* values, intp* indices, intp i, intp j) {
  float tv = values[i];
  values[i] = values[j];
  values[j] = tv;
  intp ti = indices[i];
  indices[i] = indices[j];
  indices[j] = ti;
}

inline float Median3(const float* v, intp n) {
  float a = v[0], b = v[n / 2], c = v[n - 1];
  if (a < b) {
    if (b < c) return b;
    if (a < c) return c;
    return a;
  } else if (b < c) {
    if (a < c) return a;
    return c;
  }
  return b;
}

inline void InsertionSort(float* values, intp* indices, intp n) {
  for (intp i = 1; i < n; i++) {
    float temp_val = values[i];
    intp temp_idx = indices[i];
    intp j = i;
    while (j > 0 && values[j - 1] > temp_val) {
      values[j] = values[j - 1];
      indices[j] = indices[j - 1];
      j--;
    }
    values[j] = temp_val;
    indices[j] = temp_idx;
  }
}

inline void SiftDown(float* values, intp* indices, intp start, intp end) {
  intp root = start;
  while (true) {
    intp child = root * 2 + 1;
    intp maxind = root;
    if (child < end && values[maxind] < values[child]) maxind = child;
    if (child + 1 < end && values[maxind] < values[child + 1]) maxind = child + 1;
    if (maxind == root) break;
    SortSwap(values, indices, root, maxind);
    root = maxind;
  }
}

void HeapSort(float* values, intp* indices, intp n) {
  intp start = (n - 2) / 2;
  intp end = n;
  while (true) {
    SiftDown(values, indices, start, end);
    if (start == 0) break;
    start--;
  }
  end = n - 1;
  while (end > 0) {
    SortSwap(values, indices, 0, end);
    SiftDown(values, indices, 0, end);
    end = end - 1;
  }
}

// introsort_3way. After a partition the two sides do not interact, so for large
// ranges they are sorted at the same time; each side runs the same code it
// would run sequentially, so the result is the sequential one.
void Introsort3Way(float* values, intp* indices, intp n, intp maxd, int n_threads) {
  while (n > 15) {
    if (maxd <= 0) {
      HeapSort(values, indices, n);
      return;
    }
    maxd--;
    float pivot = Median3(values, n);
    intp i = 0, l = 0, r = n;
    while (i < r) {
      if (values[i] < pivot) {
        SortSwap(values, indices, i, l);
        i++;
        l++;
      } else if (values[i] > pivot) {
        r--;
        SortSwap(values, indices, i, r);
      } else {
        i++;
      }
    }
    if (n_threads > 1 && n >= kParallelSortMin) {
      // Captured by value: a by-reference capture would force the loop
      // counters above into memory and slow the partition down.
      float* const lv = values;
      intp* const li = indices;
      float* const rv = values + r;
      intp* const ri = indices + r;
      const intp ln = l, rn = n - r, depth_left = maxd;
      ParallelTasks(2, n_threads, [lv, li, rv, ri, ln, rn, depth_left, n_threads](intp side) {
        if (side == 0) {
          Introsort3Way(lv, li, ln, depth_left, n_threads);
        } else {
          Introsort3Way(rv, ri, rn, depth_left, n_threads);
        }
      });
      return;
    }
    Introsort3Way(values, indices, l, maxd, n_threads);
    values += r;
    indices += r;
    n -= r;
  }
  InsertionSort(values, indices, n);
}

inline void SimultaneousSort(float* values, intp* indices, intp n, int n_threads) {
  if (n == 0) return;
  intp maxd = 2 * static_cast<intp>(std::log2(static_cast<double>(n)));
  Introsort3Way(values, indices, n, maxd, n_threads);
}

// ---- the same sort on packed elements ---------------------------------------
//
// simultaneous_sort moves a float32 value and its row index together. Packing
// the two into one 64-bit word (an order-preserving 32-bit key above the row
// index) lets every swap move one word, and lets the three-way partition be
// written without data-dependent branches. The comparisons made, and so the
// sequence of swaps and the final order of equal values, are exactly those of
// the routines above: only how a swap is carried out differs.

// Maps a non-NaN float32 to an unsigned key with the same ordering; -0.0 and
// +0.0, which compare equal, get the same key.
inline std::uint32_t SortKey(float v) {
  std::uint32_t bits;
  if (v == 0.0f) v = 0.0f;
  std::memcpy(&bits, &v, sizeof(bits));
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}
inline float SortKeyValue(std::uint32_t key) {
  std::uint32_t bits = (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
  float v;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}
inline std::uint32_t KeyOf(std::uint64_t e) { return static_cast<std::uint32_t>(e >> 32); }

inline std::uint32_t PackedMedian3(const std::uint64_t* a, intp n) {
  std::uint32_t x = KeyOf(a[0]), y = KeyOf(a[n / 2]), z = KeyOf(a[n - 1]);
  if (x < y) {
    if (y < z) return y;
    if (x < z) return z;
    return x;
  } else if (y < z) {
    if (x < z) return x;
    return z;
  }
  return y;
}

inline void PackedInsertionSort(std::uint64_t* a, intp n) {
  for (intp i = 1; i < n; i++) {
    std::uint64_t temp = a[i];
    std::uint32_t temp_key = KeyOf(temp);
    intp j = i;
    while (j > 0 && KeyOf(a[j - 1]) > temp_key) {
      a[j] = a[j - 1];
      j--;
    }
    a[j] = temp;
  }
}

inline void PackedSiftDown(std::uint64_t* a, intp start, intp end) {
  intp root = start;
  while (true) {
    intp child = root * 2 + 1;
    intp maxind = root;
    if (child < end && KeyOf(a[maxind]) < KeyOf(a[child])) maxind = child;
    if (child + 1 < end && KeyOf(a[maxind]) < KeyOf(a[child + 1])) maxind = child + 1;
    if (maxind == root) break;
    std::swap(a[root], a[maxind]);
    root = maxind;
  }
}

void PackedHeapSort(std::uint64_t* a, intp n) {
  intp start = (n - 2) / 2;
  intp end = n;
  while (true) {
    PackedSiftDown(a, start, end);
    if (start == 0) break;
    start--;
  }
  end = n - 1;
  while (end > 0) {
    std::swap(a[0], a[end]);
    PackedSiftDown(a, 0, end);
    end = end - 1;
  }
}

void PackedIntrosort3Way(std::uint64_t* a, intp n, intp maxd, int n_threads) {
  while (n > 15) {
    if (maxd <= 0) {
      PackedHeapSort(a, n);
      return;
    }
    maxd--;
    const std::uint32_t pivot = PackedMedian3(a, n);
    intp i = 0, l = 0, r = n;
    // value < pivot: swap(i, l), i++, l++;  value > pivot: r--, swap(i, r);
    // otherwise i++. Each step is written as one exchange with a computed
    // partner (the element itself when nothing moves). The element under
    // examination is carried in `e`: after a "greater" step it is the one just
    // swapped in, otherwise the next one, so nothing is re-read from a slot
    // that was just written.
    std::uint64_t e = a[0];
    while (i < r) {
      const std::uint32_t k = KeyOf(e);
      const intp lt = k < pivot, gt = k > pivot;
      const std::uint64_t at_l = a[l];
      const std::uint64_t at_back = a[r - 1];
      const std::uint64_t at_next = a[i + 1 < n ? i + 1 : i];
      const intp partner = lt ? l : (gt ? r - 1 : i);
      const std::uint64_t other = lt ? at_l : (gt ? at_back : e);
      a[partner] = e;
      a[i] = other;
      e = gt ? at_back : at_next;
      i += 1 - gt;
      l += lt;
      r -= gt;
    }
    if (n_threads > 1 && n >= kParallelSortMin) {
      // Captured by value: a by-reference capture would force the loop
      // counters above into memory and slow the partition down.
      std::uint64_t* const left = a;
      std::uint64_t* const right = a + r;
      const intp ln = l, rn = n - r, depth_left = maxd;
      ParallelTasks(2, n_threads, [left, right, ln, rn, depth_left, n_threads](intp side) {
        if (side == 0) {
          PackedIntrosort3Way(left, ln, depth_left, n_threads);
        } else {
          PackedIntrosort3Way(right, rn, depth_left, n_threads);
        }
      });
      return;
    }
    PackedIntrosort3Way(a, l, maxd, n_threads);
    a += r;
    n -= r;
  }
  PackedInsertionSort(a, n);
}

inline void PackedSort(std::uint64_t* a, intp n, int n_threads) {
  if (n == 0) return;
  intp maxd = 2 * static_cast<intp>(std::log2(static_cast<double>(n)));
  PackedIntrosort3Way(a, n, maxd, n_threads);
}

// ---- records ---------------------------------------------------------------

struct SplitRecord {
  intp feature = 0;
  intp pos = 0;
  double threshold = 0.0;
  double improvement = -kInf;
  double impurity_left = kInf;
  double impurity_right = kInf;
  bool missing_go_to_left = false;
};

struct StackRecord {
  intp start;
  intp end;
  intp depth;
  intp parent;
  bool is_left;
  double impurity;
  intp n_constant_features;
};

// The best candidate of one feature. Positions are relative to the node start.
struct FeatureBest {
  bool valid = false;
  double proxy = -kInf;
  intp pos = 0;
  double threshold = 0.0;
  bool missing_go_to_left = false;
};

// One feature that the splitter draws and sorts at a node.
struct Draw {
  intp feature;
  bool is_constant;
  bool distinct;
};

// Running left/right statistics of the criterion while one feature is scanned
// (RegressionCriterion's pos / sum_left / sum_right / weighted_n_*).
struct ScanState {
  intp pos;
  double sum_left, sum_right, wl, wr;
};

thread_local std::vector<intp> tl_samples;
thread_local std::vector<float> tl_values;
thread_local std::vector<std::uint32_t> tl_rights;
thread_local std::vector<std::uint64_t> tl_packed;

class Builder {
 public:
  Builder(const float* const* cols, intp n_rows, intp n_features, const double* y,
          const double* sample_weight, const std::uint8_t* missing_mask,
          const std::uint32_t* const* sorted, const ExactTreeParams& params,
          std::uint32_t rand_r_state, int n_threads)
      : cols_(cols),
        n_rows_(n_rows),
        n_features_(n_features),
        y_(y),
        w_(sample_weight),
        missing_mask_(missing_mask),
        sorted_(sorted),
        params_(params),
        rand_r_state_(rand_r_state),
        n_threads_(std::max(1, n_threads)) {}

  Tree Build();

 private:
  intp m() const { return end_ - start_; }

  // --- RegressionCriterion / MSE (_criterion.pyx) ---------------------------

  // criterion.init: totals of the node, in the order its samples currently have.
  void NodeInit(intp start, intp end) {
    start_ = start;
    end_ = end;
    weighted_n_node_samples_ = 0.0;
    sq_sum_total_ = 0.0;
    sum_total_ = 0.0;
    double w = 1.0;
    const intp* samples = samples_.data();
    for (intp p = start; p < end; p++) {
      intp i = samples[p];
      if (w_ != nullptr) w = w_[i];
      double y_ik = y_[i];
      double w_y_ik = w * y_ik;
      sum_total_ += w_y_ik;
      sq_sum_total_ = madd(w_y_ik, y_ik, sq_sum_total_);
      weighted_n_node_samples_ += w;
    }
  }
  // criterion.reset
  void Reset(ScanState* s) const {
    s->pos = 0;
    s->sum_left = 0.0;
    s->sum_right = sum_total_;
    s->wl = 0.0;
    s->wr = weighted_n_node_samples_;
  }
  // criterion.update; samp[q] is the sample at node-relative position q.
  template <class Idx>
  void Update(ScanState* s, const Idx* samp, intp new_pos) const {
    const intp pos = s->pos, end = m();
    double w = 1.0;
    if ((new_pos - pos) <= (end - new_pos)) {
      for (intp p = pos; p < new_pos; p++) {
        intp i = static_cast<intp>(samp[p]);
        if (w_ != nullptr) w = w_[i];
        s->sum_left = madd(w, y_[i], s->sum_left);
        s->wl += w;
      }
    } else {
      // reverse_reset
      s->sum_right = 0.0;
      s->sum_left = sum_total_;
      s->wr = 0.0;
      s->wl = weighted_n_node_samples_;
      for (intp p = end - 1; p > new_pos - 1; p--) {
        intp i = static_cast<intp>(samp[p]);
        if (w_ != nullptr) w = w_[i];
        s->sum_left = madd(-w, y_[i], s->sum_left);
        s->wl -= w;
      }
    }
    s->wr = weighted_n_node_samples_ - s->wl;
    s->sum_right = sum_total_ - s->sum_left;
    s->pos = new_pos;
  }
  double NodeImpurity() const {
    double impurity = sq_sum_total_ / weighted_n_node_samples_;
    double mean = sum_total_ / weighted_n_node_samples_;
    impurity -= mean * mean;
    return impurity / 1.0;
  }
  static double Proxy(const ScanState& s) {
    double proxy_left = 0.0 + s.sum_left * s.sum_left;
    double proxy_right = 0.0 + s.sum_right * s.sum_right;
    return proxy_left / s.wl + proxy_right / s.wr;
  }
  // children_impurity for the split at s.pos, on the node's current sample order.
  void ChildrenImpurity(const ScanState& s, double* impurity_left, double* impurity_right) const {
    double sq_sum_left = 0.0;
    double w = 1.0;
    const intp* samples = samples_.data() + start_;
    for (intp p = 0; p < s.pos; p++) {
      intp i = samples[p];
      if (w_ != nullptr) w = w_[i];
      double y_ik = y_[i];
      sq_sum_left = madd(w * y_ik, y_ik, sq_sum_left);
    }
    double sq_sum_right = sq_sum_total_ - sq_sum_left;
    *impurity_left = sq_sum_left / s.wl;
    *impurity_right = sq_sum_right / s.wr;
    double ml = s.sum_left / s.wl;
    *impurity_left -= ml * ml;
    double mr = s.sum_right / s.wr;
    *impurity_right -= mr * mr;
    *impurity_left /= 1.0;
    *impurity_right /= 1.0;
  }
  double ImpurityImprovement(const ScanState& s, double impurity_parent, double impurity_left,
                             double impurity_right) const {
    double t = madd(-(s.wr / weighted_n_node_samples_), impurity_right, impurity_parent);
    t = madd(-(s.wl / weighted_n_node_samples_), impurity_left, t);
    return (weighted_n_node_samples_ / weighted_n_samples_) * t;
  }

  // --- candidate bookkeeping shared by both scans ---------------------------

  // The body of node_split_best's inner loop for a candidate at position p.
  template <class Idx>
  void Consider(ScanState* s, const Idx* samp, intp p, double threshold, intp n_missing,
                bool missing_go_to_left, FeatureBest* best) const {
    const intp n_left = p, n_right = m() - p;
    if (n_left < params_.min_samples_leaf || n_right < params_.min_samples_leaf) return;
    Update(s, samp, p);
    if (s->wl < params_.min_weight_leaf || s->wr < params_.min_weight_leaf) return;
    double proxy = Proxy(*s);
    if (proxy > best->proxy) {
      best->valid = true;
      best->proxy = proxy;
      best->pos = p;
      best->threshold = threshold;
      best->missing_go_to_left = (n_missing == 0) ? (n_left > n_right) : missing_go_to_left;
    }
  }

  // --- a feature whose values are all different ------------------------------

  // Sorted samples of the current node for such a feature.
  const std::uint32_t* Segment(intp feature) const {
    const auto& own = own_[static_cast<size_t>(feature)];
    if (!node_uses_shared_order_) return own.data() + start_;
    return sorted_[feature];
  }

  // The search of node_split_best over samples that are already sorted.
  FeatureBest ScanDistinct(intp feature) const {
    FeatureBest best;
    ScanState s;
    Reset(&s);
    const std::uint32_t* samp = Segment(feature);
    const float* col = cols_[feature];
    const intp end = m();
    intp p = 0;
    float v_at_p = col[samp[0]];
    while (p < end) {
      // next_p: step, then skip values within FEATURE_THRESHOLD of their predecessor
      float v_prev = v_at_p;
      p += 1;
      while (p < end) {
        float v = col[samp[p]];
        if (v <= v_prev + kFeatureThreshold) {
          v_prev = v;
          p += 1;
        } else {
          v_at_p = v;
          break;
        }
      }
      if (p == end) continue;
      double threshold = static_cast<double>(v_prev) / 2.0 + static_cast<double>(v_at_p) / 2.0;
      Consider(&s, samp, p, threshold, 0, false, &best);
    }
    return best;
  }

  // --- a feature with repeated or missing values: scikit-learn's own steps ----

  // DensePartitioner.sort_samples_and_feature_values followed by the search of
  // node_split_best, on node-relative arrays ps (samples) and pf (values) that
  // hold the order left by the previous feature and receive the order this one
  // leaves.
  FeatureBest TiedStep(intp feature, intp* ps, float* pf, bool* is_constant) const {
    const intp end = m();
    const float* col = cols_[feature];
    intp n_missing = 0;
    const bool has_missing_values = missing_mask_ != nullptr && missing_mask_[feature];
    // Row positions fit the packed elements whenever there are < 2**32 rows.
    const bool packed = n_rows_ <= static_cast<intp>(std::numeric_limits<std::uint32_t>::max());
    std::uint64_t* pk = nullptr;
    if (packed) {
      tl_packed.resize(static_cast<size_t>(end));
      pk = tl_packed.data();
    }
    if (has_missing_values) {
      intp i = 0, current_end = end - 1;
      while (i <= current_end) {
        if (std::isnan(col[ps[current_end]])) {
          n_missing++;
          current_end--;
          continue;
        }
        if (std::isnan(col[ps[i]])) {
          std::swap(ps[i], ps[current_end]);
          n_missing++;
          current_end--;
        }
        pf[i] = col[ps[i]];
        i++;
      }
      if (packed) {
        for (intp q = 0; q < end - n_missing; q++)
          pk[q] = (static_cast<std::uint64_t>(SortKey(pf[q])) << 32) | static_cast<std::uint32_t>(ps[q]);
      }
    } else {
      auto gather = [&](intp b, intp e) {
        if (packed) {
          for (intp i = b; i < e; i++)
            pk[i] = (static_cast<std::uint64_t>(SortKey(col[ps[i]])) << 32) | static_cast<std::uint32_t>(ps[i]);
        } else {
          for (intp i = b; i < e; i++) pf[i] = col[ps[i]];
        }
      };
      if (n_threads_ > 1 && end >= kParallelSortMin) {
        ParallelFor(end, n_threads_, 1 << 13, gather);
      } else {
        gather(0, end);
      }
    }
    const intp end_non_missing = end - n_missing;
    FeatureBest best;
    if (n_missing == end) {
      *is_constant = true;
      return best;
    }
    if (packed) {
      PackedSort(pk, end_non_missing, n_threads_);
      auto unpack = [&](intp b, intp e) {
        for (intp i = b; i < e; i++) {
          ps[i] = static_cast<intp>(static_cast<std::uint32_t>(pk[i]));
          pf[i] = SortKeyValue(KeyOf(pk[i]));
        }
      };
      if (n_threads_ > 1 && end_non_missing >= kParallelSortMin) {
        ParallelFor(end_non_missing, n_threads_, 1 << 13, unpack);
      } else {
        unpack(0, end_non_missing);
      }
    } else {
      SimultaneousSort(pf, ps, end_non_missing, n_threads_);
    }
    if (n_missing == 0 && pf[end_non_missing - 1] <= pf[0] + kFeatureThreshold) {
      *is_constant = true;
      return best;
    }
    *is_constant = false;

    const int n_searches = n_missing != 0 ? 2 : 1;
    for (int pass = 0; pass < n_searches; pass++) {
      const bool missing_go_to_left = pass == 1;
      if (missing_go_to_left) {
        // shift_missing_to_the_left: [non-missing | missing] -> [missing | non-missing]
        std::rotate(ps, ps + end_non_missing, ps + end);
        std::rotate(pf, pf + end_non_missing, pf + end);
      }
      ScanState s;
      Reset(&s);
      intp p = 0, p_prev = 0;
      while (p < end) {
        // next_p
        const intp pass_end = missing_go_to_left ? end : end - n_missing;
        if (p == pass_end && !missing_go_to_left) {
          p = end;
          p_prev = end;
        } else {
          if (missing_go_to_left && p == 0) p = n_missing;
          p += 1;
          while (p < pass_end && pf[p] <= pf[p - 1] + kFeatureThreshold) p += 1;
          p_prev = p - 1;
        }
        if (p == end) continue;
        // position_to_split_threshold
        double threshold;
        if (p == end - n_missing && !missing_go_to_left) {
          threshold = kInf;
        } else {
          threshold = static_cast<double>(pf[p_prev]) / 2.0 + static_cast<double>(pf[p]) / 2.0;
        }
        Consider(&s, ps, p, threshold, n_missing, missing_go_to_left, &best);
      }
    }
    return best;
  }

  // Whether a feature is constant in the current node, as
  // sort_samples_and_feature_values reports it; it does not depend on any order.
  bool IsConstant(intp feature) const {
    const float* col = cols_[feature];
    const intp count = m();
    if (IsDistinct(feature)) {
      const std::uint32_t* samp = Segment(feature);
      return col[samp[count - 1]] <= col[samp[0]] + kFeatureThreshold;
    }
    const intp* samples = samples_.data() + start_;
    float lo = std::numeric_limits<float>::infinity();
    float hi = -std::numeric_limits<float>::infinity();
    if (missing_mask_ != nullptr && missing_mask_[feature]) {
      intp n_missing = 0;
      for (intp i = 0; i < count; i++) {
        float v = col[samples[i]];
        if (v != v) {
          n_missing++;
        } else {
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
      if (n_missing == count) return true;
      if (n_missing > 0) return false;
    } else {
      for (intp i = 0; i < count; i++) {
        float v = col[samples[i]];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
    return hi <= lo + kFeatureThreshold;
  }

  bool IsDistinct(intp feature) const {
    return use_index_ && sorted_[feature] != nullptr;
  }

  // The feature-drawing loop of node_split_best, with what each draw would find.
  void SimulateDraws(intp* n_constant_features, std::vector<Draw>* drawn) {
    intp* features = features_.data();
    intp* constant_features = constant_features_.data();
    const intp max_features = n_features_;
    const intp n_known_constants = *n_constant_features;

    // Constancy of every feature the loop may draw.
    const intp n_candidates = n_features_ - n_known_constants;
    auto classify = [&](intp b, intp e) {
      for (intp c = b; c < e; c++) {
        intp f = features[n_known_constants + c];
        const_flag_[static_cast<size_t>(f)] = IsConstant(f) ? 1 : 0;
      }
    };
    if (n_threads_ > 1 && m() * n_candidates >= kParallelNodeWork) {
      ParallelFor(n_candidates, n_threads_, 1, classify);
    } else {
      classify(0, n_candidates);
    }

    intp f_i = n_features_;
    intp f_j;
    intp n_visited_features = 0;
    intp n_found_constants = 0;
    intp n_drawn_constants = 0;
    intp n_total_constants = n_known_constants;
    while (f_i > n_total_constants &&
           (n_visited_features < max_features ||
            n_visited_features <= n_found_constants + n_drawn_constants)) {
      n_visited_features++;
      f_j = SkRandInt(n_drawn_constants, f_i - n_found_constants, &rand_r_state_);
      if (f_j < n_known_constants) {
        std::swap(features[n_drawn_constants], features[f_j]);
        n_drawn_constants++;
        continue;
      }
      f_j += n_found_constants;
      const intp feature = features[f_j];
      const bool is_constant = const_flag_[static_cast<size_t>(feature)] != 0;
      drawn->push_back({feature, is_constant, IsDistinct(feature)});
      if (is_constant) {
        std::swap(features[f_j], features[n_total_constants]);
        n_found_constants++;
        n_total_constants++;
        continue;
      }
      f_i--;
      std::swap(features[f_i], features[f_j]);
    }
    std::memcpy(features, constant_features, sizeof(intp) * static_cast<size_t>(n_known_constants));
    std::memcpy(constant_features + n_known_constants, features + n_known_constants,
                sizeof(intp) * static_cast<size_t>(n_found_constants));
    *n_constant_features = n_total_constants;
  }

  void PartitionSamplesFinal(const SplitRecord& best) {
    intp partition_start = start_;
    intp partition_end = end_;
    intp* samples = samples_.data();
    const float* col = cols_[best.feature];
    while (partition_start < partition_end) {
      float v = col[samples[partition_start]];
      bool go_left = (v != v) ? best.missing_go_to_left : (static_cast<double>(v) <= best.threshold);
      if (go_left) {
        partition_start++;
      } else {
        partition_end--;
        std::swap(samples[partition_start], samples[partition_end]);
      }
    }
  }

  // node_split_best
  void NodeSplit(double impurity, intp* n_constant_features, SplitRecord* split) {
    const intp start = start_, end = end_, count = end - start;
    drawn_.clear();
    SimulateDraws(n_constant_features, &drawn_);
    const intp n_drawn = static_cast<intp>(drawn_.size());
    results_.assign(static_cast<size_t>(n_drawn), FeatureBest());

    // Sequences that can be evaluated independently: each starts at a feature
    // whose sorted order is unique (or at the node's own order) and continues
    // through the order-dependent features drawn right after it.
    groups_.clear();
    for (intp i = 0; i < n_drawn; i++) {
      if (i == 0 || drawn_[static_cast<size_t>(i)].distinct) groups_.push_back(i);
    }
    const intp n_groups = static_cast<intp>(groups_.size());
    bool final_in_scratch = false;

    auto run_group = [&](intp g) {
      const intp first = groups_[static_cast<size_t>(g)];
      const intp last = (g + 1 < n_groups) ? groups_[static_cast<size_t>(g + 1)] : n_drawn;
      const bool is_last_group = g + 1 == n_groups;
      const Draw& head = drawn_[static_cast<size_t>(first)];
      intp next = first;
      intp* ps = nullptr;
      float* pf = nullptr;
      if (head.distinct) {
        if (!head.is_constant) results_[static_cast<size_t>(first)] = ScanDistinct(head.feature);
        next = first + 1;
        if (next == last && !is_last_group) return;
        // The order this feature leaves is its sorted order.
        if (is_last_group) {
          ps = final_order_.data() + start;
          pf = feature_values_.data() + start;
        } else {
          tl_samples.resize(static_cast<size_t>(count));
          tl_values.resize(static_cast<size_t>(count));
          ps = tl_samples.data();
          pf = tl_values.data();
        }
        const std::uint32_t* samp = Segment(head.feature);
        for (intp i = 0; i < count; i++) ps[i] = static_cast<intp>(samp[i]);
      } else {
        // Leading order-dependent features start from the node's own order.
        if (is_last_group) {
          ps = samples_.data() + start;  // nothing else reads it: work in place
          pf = feature_values_.data() + start;
        } else {
          tl_samples.resize(static_cast<size_t>(count));
          tl_values.resize(static_cast<size_t>(count));
          ps = tl_samples.data();
          pf = tl_values.data();
          std::memcpy(ps, samples_.data() + start, sizeof(intp) * static_cast<size_t>(count));
        }
      }
      for (intp i = next; i < last; i++) {
        bool is_constant = false;
        FeatureBest fb = TiedStep(drawn_[static_cast<size_t>(i)].feature, ps, pf, &is_constant);
        if (!is_constant) results_[static_cast<size_t>(i)] = fb;
      }
    };

    if (n_groups > 0) {
      const Draw& last_head = drawn_[static_cast<size_t>(groups_.back())];
      final_in_scratch = last_head.distinct;
      if (final_in_scratch && final_order_.empty()) final_order_.resize(static_cast<size_t>(n_rows_));
      if (n_threads_ > 1 && n_groups > 1 && count * n_drawn >= kParallelNodeWork) {
        ParallelTasks(n_groups, n_threads_, run_group);
      } else {
        for (intp g = 0; g < n_groups; g++) run_group(g);
      }
      // The node's samples are now in the order the last drawn feature left.
      if (final_in_scratch) {
        std::memcpy(samples_.data() + start, final_order_.data() + start,
                    sizeof(intp) * static_cast<size_t>(count));
      }
    }

    // Pick the winner in draw order: a later candidate must be strictly better.
    SplitRecord best_split;
    best_split.pos = end;
    double best_proxy = -kInf;
    for (intp i = 0; i < n_drawn; i++) {
      const FeatureBest& fb = results_[static_cast<size_t>(i)];
      if (fb.valid && fb.proxy > best_proxy) {
        best_proxy = fb.proxy;
        best_split.feature = drawn_[static_cast<size_t>(i)].feature;
        best_split.pos = start + fb.pos;
        best_split.threshold = fb.threshold;
        best_split.missing_go_to_left = fb.missing_go_to_left;
      }
    }

    if (best_split.pos < end) {
      PartitionSamplesFinal(best_split);
      ScanState s;
      Reset(&s);
      Update(&s, samples_.data() + start, best_split.pos - start);
      ChildrenImpurity(s, &best_split.impurity_left, &best_split.impurity_right);
      best_split.improvement =
          ImpurityImprovement(s, impurity, best_split.impurity_left, best_split.impurity_right);
    }
    *split = best_split;
  }

  bool MaySplit(intp n_node_samples) const {
    return n_node_samples >= params_.min_samples_split &&
           n_node_samples >= 2 * params_.min_samples_leaf;
  }

  // Give each child its sorted samples for the "all different" features.
  void PartitionSegments(intp pos) {
    const intp start = start_, end = end_, count = end - start, n_left = pos - start;
    const intp* samples = samples_.data();
    for (intp p = start; p < pos; p++) side_[static_cast<size_t>(samples[p])] = 1;
    for (intp p = pos; p < end; p++) side_[static_cast<size_t>(samples[p])] = 0;
    const bool from_shared = node_uses_shared_order_;
    auto partition = [&](intp f) {
      if (!IsDistinct(f)) return;
      auto& own = own_[static_cast<size_t>(f)];
      if (own.empty()) own.resize(static_cast<size_t>(n_samples_));
      std::uint32_t* dst = own.data() + start;
      if (from_shared) {
        const std::uint32_t* src = sorted_[f];
        intp li = 0, ri = n_left;
        for (intp q = 0; q < count; q++) {
          std::uint32_t s = src[q];
          if (side_[s]) {
            dst[li++] = s;
          } else {
            dst[ri++] = s;
          }
        }
      } else {
        tl_rights.resize(static_cast<size_t>(count - n_left));
        std::uint32_t* rights = tl_rights.data();
        intp li = 0, ri = 0;
        for (intp q = 0; q < count; q++) {
          std::uint32_t s = dst[q];
          if (side_[s]) {
            dst[li++] = s;
          } else {
            rights[ri++] = s;
          }
        }
        std::memcpy(dst + li, rights, sizeof(std::uint32_t) * static_cast<size_t>(ri));
      }
    };
    if (n_threads_ > 1 && count * n_features_ >= kParallelNodeWork) {
      ParallelTasks(n_features_, n_threads_, partition);
    } else {
      for (intp f = 0; f < n_features_; f++) partition(f);
    }
  }

  const float* const* cols_;
  intp n_rows_;
  intp n_features_;
  const double* y_;
  const double* w_;
  const std::uint8_t* missing_mask_;
  const std::uint32_t* const* sorted_;
  ExactTreeParams params_;
  std::uint32_t rand_r_state_;
  int n_threads_;

  std::vector<intp> samples_;
  std::vector<intp> features_;
  std::vector<intp> constant_features_;
  std::vector<float> feature_values_;
  std::vector<intp> final_order_;
  std::vector<std::uint8_t> const_flag_;
  std::vector<std::uint8_t> side_;
  std::vector<std::vector<std::uint32_t>> own_;
  std::vector<Draw> drawn_;
  std::vector<FeatureBest> results_;
  std::vector<intp> groups_;
  intp n_samples_ = 0;
  double weighted_n_samples_ = 0.0;
  bool use_index_ = false;
  bool node_uses_shared_order_ = false;

  // current node
  intp start_ = 0, end_ = 0;
  double sq_sum_total_ = 0.0, sum_total_ = 0.0, weighted_n_node_samples_ = 0.0;
};

Tree Builder::Build() {
  // Splitter.init
  samples_.resize(static_cast<size_t>(n_rows_));
  intp j = 0;
  weighted_n_samples_ = 0.0;
  for (intp i = 0; i < n_rows_; i++) {
    if (w_ == nullptr || w_[i] != 0.0) {
      samples_[static_cast<size_t>(j)] = i;
      j++;
    }
    if (w_ != nullptr) {
      weighted_n_samples_ += w_[i];
    } else {
      weighted_n_samples_ += 1.0;
    }
  }
  n_samples_ = j;
  features_.resize(static_cast<size_t>(n_features_));
  for (intp f = 0; f < n_features_; f++) features_[static_cast<size_t>(f)] = f;
  constant_features_.assign(static_cast<size_t>(n_features_), 0);
  feature_values_.assign(static_cast<size_t>(n_rows_), 0.0f);
  const_flag_.assign(static_cast<size_t>(n_features_), 0);

  // The presorted orders can be used when there is at least one of them.
  use_index_ = false;
  if (sorted_ != nullptr && n_samples_ >= 2) {
    for (intp f = 0; f < n_features_; f++) {
      if (sorted_[f] != nullptr) {
        use_index_ = true;
        break;
      }
    }
  }
  bool root_shared = use_index_;
  if (use_index_) {
    own_.resize(static_cast<size_t>(n_features_));
    side_.assign(static_cast<size_t>(n_rows_), 0);
    if (n_samples_ != n_rows_) {
      // Rows with zero weight are not samples of the tree: drop them from the orders.
      root_shared = false;
      ParallelTasks(n_features_, n_threads_, [&](intp f) {
        if (sorted_[f] == nullptr) return;
        auto& own = own_[static_cast<size_t>(f)];
        own.resize(static_cast<size_t>(n_samples_));
        intp k = 0;
        for (intp q = 0; q < n_rows_; q++) {
          std::uint32_t s = sorted_[f][q];
          if (w_[s] != 0.0) own[static_cast<size_t>(k++)] = s;
        }
      });
    }
  }

  Tree tree;
  tree.n_features = n_features_;

  const intp max_depth = params_.max_depth;
  const intp min_samples_leaf = params_.min_samples_leaf;
  const double min_weight_leaf = params_.min_weight_leaf;
  const intp min_samples_split = params_.min_samples_split;
  const double min_impurity_decrease = params_.min_impurity_decrease;

  std::vector<StackRecord> stack;
  stack.push_back({0, n_samples_, 0, kTreeUndefined, false, kInf, 0});
  bool first = true;
  intp max_depth_seen = -1;
  SplitRecord split;

  while (!stack.empty()) {
    StackRecord rec = stack.back();
    stack.pop_back();
    intp start = rec.start, end = rec.end, depth = rec.depth, parent = rec.parent;
    bool is_left = rec.is_left;
    double parent_impurity = rec.impurity;
    intp n_constant_features = rec.n_constant_features;
    intp n_node_samples = end - start;

    // splitter.node_reset
    NodeInit(start, end);
    node_uses_shared_order_ = root_shared && depth == 0;
    double weighted_n_node_samples = weighted_n_node_samples_;

    bool is_leaf = (depth >= max_depth || n_node_samples < min_samples_split ||
                    n_node_samples < 2 * min_samples_leaf ||
                    weighted_n_node_samples < 2 * min_weight_leaf);
    if (first) {
      parent_impurity = NodeImpurity();
      first = false;
    }
    is_leaf = is_leaf || parent_impurity <= kEpsilon;

    if (!is_leaf) {
      NodeSplit(parent_impurity, &n_constant_features, &split);
      is_leaf = (is_leaf || split.pos >= end ||
                 (split.improvement + kEpsilon < min_impurity_decrease));
    }

    // tree._add_node
    intp node_id = tree.node_count();
    TreeNode node;
    std::memset(&node, 0, sizeof(node));
    node.impurity = parent_impurity;
    node.n_node_samples = n_node_samples;
    node.weighted_n_node_samples = weighted_n_node_samples;
    if (is_leaf) {
      node.left_child = kTreeLeaf;
      node.right_child = kTreeLeaf;
      node.feature = kTreeUndefined;
      node.threshold = static_cast<double>(kTreeUndefined);
      node.missing_go_to_left = 0;
      node.split_kind = kSplitLeaf;
    } else {
      node.feature = split.feature;
      node.threshold = split.threshold;
      node.missing_go_to_left = split.missing_go_to_left ? 1 : 0;
      node.split_kind = kSplitNumeric;
    }
    tree.nodes.push_back(node);
    if (parent != kTreeUndefined) {
      if (is_left) {
        tree.nodes[static_cast<size_t>(parent)].left_child = node_id;
      } else {
        tree.nodes[static_cast<size_t>(parent)].right_child = node_id;
      }
    }
    // splitter.node_value
    tree.value.push_back(sum_total_ / weighted_n_node_samples_);

    if (!is_leaf) {
      if (use_index_ && depth + 1 < max_depth &&
          (MaySplit(split.pos - start) || MaySplit(end - split.pos))) {
        PartitionSegments(split.pos);
      }
      stack.push_back({split.pos, end, depth + 1, node_id, false, split.impurity_right,
                       n_constant_features});
      stack.push_back({start, split.pos, depth + 1, node_id, true, split.impurity_left,
                       n_constant_features});
    }
    if (depth > max_depth_seen) max_depth_seen = depth;
  }
  tree.max_depth = max_depth_seen;
  return tree;
}

}  // namespace

Tree BuildExactTree(const float* const* cols, intp n_rows, intp n_features, const double* y,
                    const double* sample_weight, const std::uint8_t* missing_mask,
                    const std::uint32_t* const* sorted, const ExactTreeParams& params,
                    std::uint32_t rand_r_state, int n_threads) {
  Builder builder(cols, n_rows, n_features, y, sample_weight, missing_mask, sorted, params,
                  rand_r_state, n_threads);
  return builder.Build();
}

}  // namespace ngb
