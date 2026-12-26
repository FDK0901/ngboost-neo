// See general_builder.h. Names and structure are scikit-learn's.
#include "tree/exact/general_builder.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#include "numerics/special.h"
#include "rng/mt19937.h"

namespace ngb {
namespace {

const double kInf = std::numeric_limits<double>::infinity();
const double kEpsilon = std::numeric_limits<double>::epsilon();            // _tree.pyx
const double kCriterionEpsilon = 10 * std::numeric_limits<double>::epsilon();  // _criterion.pyx
const float kFeatureThreshold = static_cast<float>(1e-7);

// ---- sklearn/utils/_sorting.pyx: simultaneous_sort(use_three_way_partition) ----

template <class T>
struct Sort3 {
  static void Swap(T* v, intp* idx, intp i, intp j) {
    std::swap(v[i], v[j]);
    std::swap(idx[i], idx[j]);
  }
  static T Median(const T* v, intp n) {
    T a = v[0], b = v[n / 2], c = v[n - 1];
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
  static void Insertion(T* v, intp* idx, intp n) {
    for (intp i = 1; i < n; i++) {
      T tv = v[i];
      intp ti = idx[i], j = i;
      while (j > 0 && v[j - 1] > tv) {
        v[j] = v[j - 1];
        idx[j] = idx[j - 1];
        j--;
      }
      v[j] = tv;
      idx[j] = ti;
    }
  }
  static void SiftDown(T* v, intp* idx, intp start, intp end) {
    intp root = start;
    while (true) {
      intp child = root * 2 + 1, maxind = root;
      if (child < end && v[maxind] < v[child]) maxind = child;
      if (child + 1 < end && v[maxind] < v[child + 1]) maxind = child + 1;
      if (maxind == root) break;
      Swap(v, idx, root, maxind);
      root = maxind;
    }
  }
  static void Heap(T* v, intp* idx, intp n) {
    intp start = (n - 2) / 2, end = n;
    while (true) {
      SiftDown(v, idx, start, end);
      if (start == 0) break;
      start--;
    }
    end = n - 1;
    while (end > 0) {
      Swap(v, idx, 0, end);
      SiftDown(v, idx, 0, end);
      end--;
    }
  }
  static void Intro(T* v, intp* idx, intp n, intp maxd) {
    while (n > 15) {
      if (maxd <= 0) return Heap(v, idx, n);
      maxd--;
      T pivot = Median(v, n);
      intp i = 0, l = 0, r = n;
      while (i < r) {
        if (v[i] < pivot) {
          Swap(v, idx, i, l);
          i++;
          l++;
        } else if (v[i] > pivot) {
          r--;
          Swap(v, idx, i, r);
        } else {
          i++;
        }
      }
      Intro(v, idx, l, maxd);
      v += r;
      idx += r;
      n -= r;
    }
    Insertion(v, idx, n);
  }
};

template <class T>
void SimultaneousSort(T* v, intp* idx, intp n) {
  if (n == 0) return;
  Sort3<T>::Intro(v, idx, n, 2 * static_cast<intp>(std::log2(static_cast<double>(n))));
}

struct SplitRecord {
  intp feature = 0;
  intp pos = 0;
  double threshold = 0.0;
  double improvement = -kInf;
  double impurity_left = kInf, impurity_right = kInf;
  bool missing_go_to_left = false;
  std::uint32_t left_cat_bitset[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  std::int8_t split_kind = kSplitNumeric;
};

// _utils.pxd: goes_left, for the value the splitter sees (a number or a code)
bool GoesLeft(const SplitRecord& s, float v) {
  if (std::isnan(v)) return s.missing_go_to_left;
  if (s.split_kind == kSplitNumeric) return static_cast<double>(v) <= s.threshold;
  if (s.split_kind == kSplitCategoricalBitset) {
    const std::uint8_t c = static_cast<std::uint8_t>(v);
    return ((s.left_cat_bitset[c / 32] >> (c % 32)) & 1U) != 0;
  }
  return (MixU32(s.left_cat_bitset[0] ^ static_cast<std::uint32_t>(v)) & 1U) != 0;
}

struct ParentInfo {
  double lower_bound = -kInf, upper_bound = kInf;
  double impurity = kInf;
  intp n_constant_features = 0;
};

// ---- _criterion.pyx ------------------------------------------------------------

class Criterion {
 public:
  virtual ~Criterion() = default;
  virtual void Init(const double* y, const double* w, double weighted_n_samples, const intp* samples, intp start,
                    intp end) = 0;
  virtual void Reset() = 0;
  virtual void Update(intp new_pos) = 0;
  virtual double NodeImpurity() const = 0;
  virtual void ChildrenImpurity(double* left, double* right) const = 0;
  virtual double NodeValue() const = 0;
  virtual double MiddleValue() const = 0;
  virtual void ChildValues(double* left, double* right) const = 0;
  virtual double ProxyImprovement() const {
    double il, ir;
    ChildrenImpurity(&il, &ir);
    return madd(-wr, ir, -(wl * il));
  }
  double ImpurityImprovement(double parent, double left, double right) const {
    double t = madd(-(wr / wn), right, parent);
    t = madd(-(wl / wn), left, t);
    return (wn / wtotal) * t;
  }
  bool CheckMonotonicity(int cst, double lower, double upper) const {
    double vl, vr;
    ChildValues(&vl, &vr);
    const bool low = (vl >= lower) && (vr >= lower), high = (vl <= upper) && (vr <= upper);
    return low && high && (vl - vr) * cst <= 0;
  }

  double wl = 0.0, wr = 0.0, wn = 0.0, wtotal = 0.0;

 protected:
  double Weight(intp i) const { return w_ == nullptr ? 1.0 : w_[i]; }
  const double* y_ = nullptr;
  const double* w_ = nullptr;
  const intp* samples_ = nullptr;
  intp start_ = 0, end_ = 0, pos_ = 0;
};

class RegressionCriterion : public Criterion {
 public:
  void Init(const double* y, const double* w, double weighted_n_samples, const intp* samples, intp start,
            intp end) override {
    y_ = y;
    w_ = w;
    samples_ = samples;
    start_ = start;
    end_ = end;
    wtotal = weighted_n_samples;
    wn = 0.0;
    sq_ = 0.0;
    sum_ = 0.0;
    for (intp p = start; p < end; p++) {
      const intp i = samples[p];
      const double wi = Weight(i), yi = y_[i];
      const double wy = wi * yi;
      sum_ += wy;
      sq_ = madd(wy, yi, sq_);
      wn += wi;
    }
    Reset();
  }
  void Reset() override {
    pos_ = start_;
    left_ = 0.0;
    right_ = sum_;
    wl = 0.0;
    wr = wn;
  }
  void Update(intp new_pos) override {
    if ((new_pos - pos_) <= (end_ - new_pos)) {
      for (intp p = pos_; p < new_pos; p++) {
        const intp i = samples_[p];
        const double wi = Weight(i);
        left_ = madd(wi, y_[i], left_);
        wl += wi;
      }
    } else {
      right_ = 0.0;  // reverse_reset
      left_ = sum_;
      wr = 0.0;
      wl = wn;
      for (intp p = end_ - 1; p > new_pos - 1; p--) {
        const intp i = samples_[p];
        const double wi = Weight(i);
        left_ = madd(-wi, y_[i], left_);
        wl -= wi;
      }
    }
    wr = wn - wl;
    right_ = sum_ - left_;
    pos_ = new_pos;
  }
  double NodeValue() const override { return sum_ / wn; }
  double MiddleValue() const override { return (left_ / (2 * wl)) + (right_ / (2 * wr)); }
  void ChildValues(double* l, double* r) const override {
    *l = left_ / wl;
    *r = right_ / wr;
  }

 protected:
  double sq_ = 0.0, sum_ = 0.0, left_ = 0.0, right_ = 0.0;
};

class Mse final : public RegressionCriterion {
 public:
  double NodeImpurity() const override {
    double impurity = sq_ / wn;
    const double mean = sum_ / wn;
    impurity -= mean * mean;
    return impurity / 1.0;
  }
  double ProxyImprovement() const override {
    const double l = 0.0 + left_ * left_, r = 0.0 + right_ * right_;
    return l / wl + r / wr;
  }
  void ChildrenImpurity(double* il, double* ir) const override {
    double sq_left = 0.0;
    for (intp p = start_; p < pos_; p++) {
      const intp i = samples_[p];
      sq_left = madd(Weight(i) * y_[i], y_[i], sq_left);
    }
    const double sq_right = sq_ - sq_left;
    *il = sq_left / wl;
    *ir = sq_right / wr;
    const double ml = left_ / wl, mr = right_ / wr;
    *il -= ml * ml;
    *ir -= mr * mr;
  }
};

class PoissonCriterion final : public RegressionCriterion {
 public:
  double NodeImpurity() const override { return Loss(start_, end_, sum_, wn); }
  double ProxyImprovement() const override {
    if (left_ <= kCriterionEpsilon || right_ <= kCriterionEpsilon) return -kInf;
    const double l = madd(-left_, Log2(left_ / wl), 0.0), r = madd(-right_, Log2(right_ / wr), 0.0);
    return -l - r;
  }
  void ChildrenImpurity(double* il, double* ir) const override {
    *il = Loss(start_, pos_, left_, wl);
    *ir = Loss(pos_, end_, right_, wr);
  }

 private:
  static double Log2(double x) { return std::log(x) / std::log(2.0); }  // _utils.pxd: log
  double Loss(intp b, intp e, double y_sum, double weight_sum) const {
    if (y_sum <= kCriterionEpsilon) return kInf;
    const double mean = y_sum / weight_sum;
    double loss = 0.0;
    for (intp p = b; p < e; p++) {
      const intp i = samples_[p];
      loss = madd(Weight(i), special::xlogy(y_[i], y_[i] / mean), loss);
    }
    return loss / (weight_sum * 1);
  }
};

// _utils.pyx
class WeightedFenwickTree {
 public:
  explicit WeightedFenwickTree(intp capacity)
      : w_(static_cast<size_t>(capacity) + 1), wy_(static_cast<size_t>(capacity) + 1) {}
  void Reset(intp size) {
    size_ = size;
    std::fill(w_.begin(), w_.begin() + size + 1, 0.0);
    std::fill(wy_.begin(), wy_.begin() + size + 1, 0.0);
    total_w = total_wy = 0.0;
    intp p = 1;
    while (p <= size) p <<= 1;
    max_pow2_ = p >> 1;
  }
  void Add(intp idx, double y, double weight) {
    const double wy = weight * y;
    for (intp f = idx + 1; f <= size_; f += f & -f) {
      w_[static_cast<size_t>(f)] += weight;
      wy_[static_cast<size_t>(f)] += wy;
    }
    total_w += weight;
    total_wy += wy;
  }
  intp Search(double target, double* cw_out, double* cwy_out, intp* prev_out) const {
    intp current = 0, equal_bit = 0, bit = max_pow2_;
    double cw = 0.0, cwy = 0.0, equal_target = 0.0;
    while (bit != 0) {
      const intp next = current + bit;
      if (next <= size_) {
        const double nw = w_[static_cast<size_t>(next)];
        if (target == nw) {
          equal_target = target;
          equal_bit = bit;
          break;
        } else if (target > nw) {
          target -= nw;
          current = next;
          cw += nw;
          cwy += wy_[static_cast<size_t>(next)];
        }
      }
      bit >>= 1;
    }
    if (bit == 0) {
      *cw_out = cw;
      *cwy_out = cwy;
      *prev_out = current;
      return current;
    }
    intp prev = current;
    while (bit != 0) {
      const intp next = prev + bit;
      if (next <= size_) {
        const double nw = w_[static_cast<size_t>(next)];
        if (target > nw) {
          target -= nw;
          prev = next;
        }
      }
      bit >>= 1;
    }
    bit = equal_bit;
    target = equal_target;
    while (bit != 0) {
      const intp next = current + bit;
      if (next <= size_) {
        const double nw = w_[static_cast<size_t>(next)];
        if (target >= nw) {
          target -= nw;
          current = next;
          cw += nw;
          cwy += wy_[static_cast<size_t>(next)];
        }
      }
      bit >>= 1;
    }
    *cw_out = cw;
    *cwy_out = cwy;
    *prev_out = prev;
    return current;
  }
  double total_w = 0.0, total_wy = 0.0;

 private:
  std::vector<double> w_, wy_;
  intp size_ = 0, max_pow2_ = 0;
};

class Mae final : public Criterion {
 public:
  explicit Mae(intp n)
      : left_err_(static_cast<size_t>(n)), right_err_(static_cast<size_t>(n)), left_med_(static_cast<size_t>(n)),
        right_med_(static_cast<size_t>(n)), sorted_y_(static_cast<size_t>(n)), order_(static_cast<size_t>(n)),
        ranks_(static_cast<size_t>(n)), tree_(n) {}
  void Init(const double* y, const double* w, double weighted_n_samples, const intp* samples, intp start,
            intp end) override {
    y_ = y;
    w_ = w;
    samples_ = samples;
    start_ = start;
    end_ = end;
    wtotal = weighted_n_samples;
    wn = 0.0;
    for (intp p = start; p < end; p++) wn += Weight(samples[p]);
    Reset();
  }
  void Reset() override {
    wl = 0.0;
    wr = wn;
    pos_ = start_;
    const intp n = end_ - start_;
    std::fill(left_err_.begin() + start_, left_err_.begin() + end_, 0.0);
    std::fill(right_err_.begin() + start_, right_err_.begin() + end_, 0.0);
    for (intp p = 0; p < n; p++) {
      sorted_y_[static_cast<size_t>(p)] = y_[samples_[start_ + p]];
      order_[static_cast<size_t>(p)] = p;
    }
    SimultaneousSort(sorted_y_.data(), order_.data(), n);
    for (intp i = 0; i < n; i++) ranks_[static_cast<size_t>(start_ + order_[static_cast<size_t>(i)])] = i;
    Precompute(start_, 1, n, left_err_.data(), left_med_.data());
    Precompute(end_ - 1, -1, n, right_err_.data(), right_med_.data());
    node_median_ = right_med_[static_cast<size_t>(start_)];
  }
  void Update(intp new_pos) override {
    for (intp p = pos_; p < new_pos; p++) wl += Weight(samples_[p]);
    wr = wn - wl;
    pos_ = new_pos;
  }
  double NodeValue() const override { return node_median_; }
  double MiddleValue() const override {
    return (left_med_[static_cast<size_t>(pos_ - 1)] + right_med_[static_cast<size_t>(pos_)]) / 2;
  }
  void ChildValues(double* l, double* r) const override {
    *l = left_med_[static_cast<size_t>(pos_ - 1)];
    *r = right_med_[static_cast<size_t>(pos_)];
  }
  double NodeImpurity() const override { return right_err_[0] / (wn * 1); }
  void ChildrenImpurity(double* il, double* ir) const override {
    double l = 0.0, r = 0.0;
    if (pos_ > start_) l += left_err_[static_cast<size_t>(pos_ - 1)];
    *il = l / (wl * 1);
    if (pos_ < end_) r += right_err_[static_cast<size_t>(pos_)];
    *ir = r / (wr * 1);
  }

 private:
  void Precompute(intp p, intp step, intp n, double* err, double* med) {
    tree_.Reset(n);
    for (intp q = 0; q < n; q++, p += step) {
      const intp rank = ranks_[static_cast<size_t>(p)];
      tree_.Add(rank, sorted_y_[static_cast<size_t>(rank)], Weight(samples_[p]));
      double w_left, wy_left;
      intp prev;
      const intp at = tree_.Search(0.5 * tree_.total_w, &w_left, &wy_left, &prev);
      const double median = at != prev ? (sorted_y_[static_cast<size_t>(prev)] + sorted_y_[static_cast<size_t>(at)]) / 2
                                       : sorted_y_[static_cast<size_t>(at)];
      const double w_right = tree_.total_w - w_left, wy_right = tree_.total_wy - wy_left;
      med[p] = median;
      err[p] += madd(-median, w_right, wy_right) + madd(median, w_left, -wy_left);
    }
  }
  std::vector<double> left_err_, right_err_, left_med_, right_med_, sorted_y_;
  std::vector<intp> order_, ranks_;
  WeightedFenwickTree tree_;
  double node_median_ = 0.0;
};

// ---- _partitioner.pyx ----------------------------------------------------------

class DensePartitioner {
 public:
  DensePartitioner(const float* const* cols, const std::uint8_t* missing, std::vector<intp>* samples,
                   std::vector<float>* values, const double* y, const double* w, const intp* n_categories)
      : cols_(cols), missing_(missing), samples_(samples->data()), values_(values->data()), y_(y), w_(w),
        n_categories_(n_categories) {}
  void InitNodeSplit(intp start, intp end) {
    start_ = start;
    end_ = end;
    n_missing = 0;
  }
  bool SortSamples(intp feature) {
    const float* x = cols_[feature];
    intp miss = 0;
    if (missing_ != nullptr && missing_[feature]) {
      intp i = start_, last = end_ - 1;
      while (i <= last) {
        if (std::isnan(x[samples_[last]])) {
          miss++;
          last--;
          continue;
        }
        if (std::isnan(x[samples_[i]])) {
          std::swap(samples_[i], samples_[last]);
          miss++;
          last--;
        }
        values_[i] = x[samples_[i]];
        i++;
      }
    } else {
      for (intp i = start_; i < end_; i++) values_[i] = x[samples_[i]];
    }
    n_missing = miss;
    n_categories_current = n_categories_ == nullptr ? 0 : n_categories_[feature];
    const intp end_non_missing = end_ - miss;
    if (miss == end_ - start_) return true;
    if (n_categories_current > 0) {
      SortCategories(n_categories_current);
      if (miss > 0) return false;
      return values_[start_] == values_[end_non_missing - 1];
    }
    SimultaneousSort(values_ + start_, samples_ + start_, end_non_missing - start_);
    if (miss > 0) return false;
    return values_[end_non_missing - 1] <= values_[start_] + kFeatureThreshold;
  }
  void ShiftMissingToTheLeft() {
    const intp n = end_ - start_ - n_missing;
    std::rotate(samples_ + start_, samples_ + start_ + n, samples_ + end_);
    std::rotate(values_ + start_, values_ + start_ + n, values_ + end_);
  }
  void FindMinMax(intp feature, float* lo, float* hi) {
    const float* x = cols_[feature];
    float mn = std::numeric_limits<float>::infinity(), mx = -mn;
    intp miss = 0;
    bool seen = false;
    for (intp p = start_; p < end_; p++) {
      const float v = x[samples_[p]];
      values_[p] = v;
      if (std::isnan(v)) {
        miss++;
      } else if (!seen) {
        mn = mx = v;
        seen = true;
      } else if (v < mn) {
        mn = v;
      } else if (v > mx) {
        mx = v;
      }
    }
    *lo = mn;
    *hi = mx;
    n_missing = miss;
  }
  void NextP(intp* p_prev, intp* p, bool missing_left) const {
    const intp end_non_missing = missing_left ? end_ : end_ - n_missing;
    if (*p == end_non_missing && !missing_left) {
      *p = end_;
      *p_prev = end_;
      return;
    }
    if (missing_left && *p == start_) *p = start_ + n_missing;
    *p += 1;
    if (n_categories_current > 0) {
      while (*p < end_non_missing && values_[*p] == values_[*p - 1]) *p += 1;
    } else {
      while (*p < end_non_missing && values_[*p] <= values_[*p - 1] + kFeatureThreshold) *p += 1;
    }
    *p_prev = *p - 1;
  }
  // The categories on the left of position p, as a bitset.
  void CatPositionToBitset(intp position, bool missing_left, std::uint32_t* bitset) const {
    intp n_left_non_missing = position - start_;
    if (missing_left) n_left_non_missing -= n_missing;
    std::fill(bitset, bitset + 8, 0U);
    if (n_left_non_missing <= 0) return;
    intp offset = 0;
    for (intp r = 0; r < n_categories_current; r++) {
      const intp c = sorted_cat_[r];
      const std::uint8_t bit = static_cast<std::uint8_t>(c);
      bitset[bit / 32] |= (1U << (bit % 32));
      offset += counts_[c];
      if (offset >= n_left_non_missing) break;
    }
  }
  intp PartitionSamples(const SplitRecord& s) {
    intp b = start_, e = end_;
    while (b < e) {
      if (GoesLeft(s, values_[b])) {
        b++;
      } else {
        e--;
        std::swap(values_[b], values_[e]);
        std::swap(samples_[b], samples_[e]);
      }
    }
    return e;
  }
  void PartitionSamplesFinal(const SplitRecord& s) {
    const float* x = cols_[s.feature];
    intp b = start_, e = end_;
    while (b < e) {
      if (GoesLeft(s, x[samples_[b]])) {
        b++;
      } else {
        e--;
        std::swap(samples_[b], samples_[e]);
      }
    }
  }
  intp n_missing = 0;
  intp n_categories_current = 0;

 private:
  // sort_categories: orders the samples by the mean target of their category
  // (Breiman's shortcut), keeping the samples of one category together.
  void SortCategories(intp nc) {
    const intp end_non_missing = end_ - n_missing;
    std::fill(means_, means_ + nc, 0.0);
    std::fill(counts_, counts_ + nc, intp{0});
    std::fill(weighted_, weighted_ + nc, 0.0);
    for (intp p = start_; p < end_non_missing; p++) {
      const int c = static_cast<int>(values_[p]);
      counts_[c] += 1;
      const double w = w_ == nullptr ? 1.0 : w_[samples_[p]];
      means_[c] = madd(w, y_[samples_[p]], means_[c]);
      weighted_[c] += w;
    }
    for (intp c = 0; c < nc; c++) {
      if (weighted_[c] > 0) means_[c] /= weighted_[c];
      sorted_cat_[c] = c;
    }
    SimultaneousSort(means_, sorted_cat_, nc);
    intp offset = 0;
    for (intp r = 0; r < nc; r++) {
      const intp c = sorted_cat_[r];
      offset += counts_[c];
      offsets_[c] = start_ + offset - 1;
    }
    intp p = start_;
    while (p < end_non_missing) {
      const int c = static_cast<int>(values_[p]);
      const intp new_p = offsets_[c];
      if (new_p > p) {
        std::swap(values_[p], values_[new_p]);
        std::swap(samples_[p], samples_[new_p]);
        offsets_[c] -= 1;
      } else {
        p += 1;
      }
    }
  }
  const float* const* cols_;
  const std::uint8_t* missing_;
  intp* samples_;
  float* values_;
  const double* y_;
  const double* w_;
  const intp* n_categories_;
  intp start_ = 0, end_ = 0;
  intp counts_[kMaxCategories], sorted_cat_[kMaxCategories], offsets_[kMaxCategories];
  double weighted_[kMaxCategories], means_[kMaxCategories];
};

class SparsePartitioner {
 public:
  SparsePartitioner(const SparseMatrix& x, intp n_samples, std::vector<intp>* samples, std::vector<float>* values)
      : x_(x), samples_(samples->data()), values_(values->data()), where_(static_cast<size_t>(x.n), -1),
        sorted_(static_cast<size_t>(n_samples)) {
    for (intp p = 0; p < n_samples; p++) where_[static_cast<size_t>(samples_[p])] = p;
  }
  void InitNodeSplit(intp start, intp end) {
    start_ = start;
    end_ = end;
    is_sorted_ = false;
  }
  bool SortSamples(intp feature) {
    ExtractNnz(feature);
    SimultaneousSort(values_ + start_, samples_ + start_, end_negative_ - start_);
    if (start_positive_ < end_)
      SimultaneousSort(values_ + start_positive_, samples_ + start_positive_, end_ - start_positive_);
    for (intp p = start_; p < end_negative_; p++) where_[static_cast<size_t>(samples_[p])] = p;
    for (intp p = start_positive_; p < end_; p++) where_[static_cast<size_t>(samples_[p])] = p;
    if (end_negative_ < start_positive_) {
      start_positive_--;
      values_[start_positive_] = 0.0f;
      if (end_negative_ != start_positive_) {
        values_[end_negative_] = 0.0f;
        end_negative_++;
      }
    }
    return values_[end_ - 1] <= values_[start_] + kFeatureThreshold;
  }
  void ShiftMissingToTheLeft() {}
  void FindMinMax(intp feature, float* lo, float* hi) {
    ExtractNnz(feature);
    float mn = 0.0f, mx = 0.0f;
    if (end_negative_ == start_positive_) mn = mx = values_[start_];
    auto scan = [&](intp b, intp e) {
      for (intp p = b; p < e; p++) {
        if (values_[p] < mn) {
          mn = values_[p];
        } else if (values_[p] > mx) {
          mx = values_[p];
        }
      }
    };
    scan(start_, end_negative_);
    scan(start_positive_, end_);
    *lo = mn;
    *hi = mx;
  }
  void NextP(intp* p_prev, intp* p, bool) const {
    auto step = [&](intp q) { return q + 1 != end_negative_ ? q + 1 : start_positive_; };
    intp next = step(*p);
    while (next < end_ && values_[next] <= values_[*p] + kFeatureThreshold) {
      *p = next;
      next = step(*p);
    }
    *p_prev = *p;
    *p = next;
  }
  intp PartitionSamples(const SplitRecord& s) { return Partition(s.threshold); }
  void PartitionSamplesFinal(const SplitRecord& s) {
    ExtractNnz(s.feature);
    Partition(s.threshold);
  }
  void CatPositionToBitset(intp, bool, std::uint32_t*) const {}  // sparse features are never categorical
  intp n_missing = 0;
  intp n_categories_current = 0;

 private:
  void SparseSwap(intp a, intp b) {
    std::swap(samples_[a], samples_[b]);
    where_[static_cast<size_t>(samples_[a])] = a;
    where_[static_cast<size_t>(samples_[b])] = b;
  }
  intp Partition(double threshold) {
    intp p, e;
    if (threshold < 0.0) {
      p = start_;
      e = end_negative_;
    } else if (threshold > 0.0) {
      p = start_positive_;
      e = end_;
    } else {
      return start_positive_;
    }
    while (p < e) {
      if (static_cast<double>(values_[p]) <= threshold) {
        p++;
      } else {
        e--;
        std::swap(values_[p], values_[e]);
        SparseSwap(p, e);
      }
    }
    return e;
  }
  void Place(std::int32_t k) {
    const float v = x_.data[static_cast<size_t>(k)];
    const size_t row = static_cast<size_t>(x_.indices[static_cast<size_t>(k)]);
    if (v > 0) {
      start_positive_--;
      values_[start_positive_] = v;
      SparseSwap(where_[row], start_positive_);
    } else if (v < 0) {
      values_[end_negative_] = v;
      SparseSwap(where_[row], end_negative_);
      end_negative_++;
    }
  }
  void ExtractNnz(intp feature) {
    std::int32_t b = x_.indptr[static_cast<size_t>(feature)], e = x_.indptr[static_cast<size_t>(feature) + 1];
    const intp n_indices = e - b, n_samples = end_ - start_;
    end_negative_ = start_;
    start_positive_ = end_;
    const double cost = static_cast<double>((is_sorted_ ? 0 : 1) * n_samples) * std::log2(static_cast<double>(n_samples)) +
                        static_cast<double>(n_samples) * std::log2(static_cast<double>(n_indices));
    if (cost < static_cast<double>(static_cast<float>(0.1) * static_cast<float>(n_indices))) {
      if (!is_sorted_) {
        std::copy(samples_ + start_, samples_ + end_, sorted_.begin() + start_);
        std::sort(sorted_.begin() + start_, sorted_.begin() + end_);
        is_sorted_ = true;
      }
      auto index = [&](std::int32_t k) { return static_cast<intp>(x_.indices[static_cast<size_t>(k)]); };
      while (b < e && sorted_[static_cast<size_t>(start_)] > index(b)) b++;
      while (b < e && sorted_[static_cast<size_t>(end_ - 1)] < index(e - 1)) e--;
      for (intp p = start_; p < end_ && b < e; p++) {
        const intp value = sorted_[static_cast<size_t>(p)];
        std::int32_t lo = b, hi = e, found = -1;
        while (lo < hi) {
          const std::int32_t pivot = lo + (hi - lo) / 2;
          if (index(pivot) == value) {
            found = pivot;
            lo = pivot + 1;
            break;
          }
          if (index(pivot) < value) {
            lo = pivot + 1;
          } else {
            hi = pivot;
          }
        }
        b = lo;
        if (found != -1) Place(found);
      }
    } else {
      for (std::int32_t k = b; k < e; k++) {
        const intp at = where_[static_cast<size_t>(x_.indices[static_cast<size_t>(k)])];
        if (start_ <= at && at < end_) Place(k);
      }
    }
  }
  const SparseMatrix& x_;
  intp* samples_;
  float* values_;
  std::vector<intp> where_, sorted_;
  intp start_ = 0, end_ = 0, end_negative_ = 0, start_positive_ = 0;
  bool is_sorted_ = false;
};

// ---- _splitter.pyx and _tree.pyx ---------------------------------------------------

template <class Partitioner>
class Grower {
 public:
  Grower(Criterion* criterion, Partitioner* partitioner, std::vector<intp>* samples, std::vector<float>* values,
         intp n_samples, double weighted_n_samples, intp n_features, const double* y, const double* w,
         const GeneralTreeParams& params, std::uint32_t rand_r_state)
      : c_(*criterion), part_(*partitioner), samples_(samples->data()), values_(values->data()),
        n_samples_(n_samples), weighted_n_samples_(weighted_n_samples), n_features_(n_features), y_(y), w_(w),
        params_(params), rand_(rand_r_state), features_(static_cast<size_t>(n_features)),
        constants_(static_cast<size_t>(n_features), 0) {
    for (intp f = 0; f < n_features; f++) features_[static_cast<size_t>(f)] = f;
    tree_.n_features = n_features;
  }

  Tree Build() {
    if (params_.max_leaf_nodes < 0) {
      DepthFirst();
    } else {
      BestFirst();
    }
    return std::move(tree_);
  }

 private:
  int Cst(intp feature) const { return params_.monotonic == nullptr ? 0 : params_.monotonic[feature]; }
  intp Categories(intp feature) const { return params_.n_categories == nullptr ? 0 : params_.n_categories[feature]; }

  // Draws the next feature as both splitters do. False: a known constant one.
  struct Draw {
    intp f_i, visited = 0, found = 0, drawn = 0, known, total;
  };
  bool More(const Draw& d) const {
    return d.f_i > d.total && (d.visited < params_.max_features || d.visited <= d.found + d.drawn);
  }
  bool Next(Draw* d, intp* f_j) {
    d->visited++;
    *f_j = SkRandInt(d->drawn, d->f_i - d->found, &rand_);
    if (*f_j < d->known) {
      std::swap(features_[static_cast<size_t>(d->drawn)], features_[static_cast<size_t>(*f_j)]);
      d->drawn++;
      return false;
    }
    *f_j += d->found;
    return true;
  }
  void Constant(Draw* d, intp f_j) {
    std::swap(features_[static_cast<size_t>(f_j)], features_[static_cast<size_t>(d->total)]);
    d->found++;
    d->total++;
  }
  void Take(Draw* d, intp f_j) {
    d->f_i--;
    std::swap(features_[static_cast<size_t>(d->f_i)], features_[static_cast<size_t>(f_j)]);
  }

  void SplitBest(ParentInfo* parent, SplitRecord* out) {
    const intp start = start_, end = end_;
    const ExactTreeParams& b = params_.base;
    SplitRecord best, cur;
    best.pos = end;
    double best_proxy = -kInf;
    part_.InitNodeSplit(start, end);
    Draw d;
    d.f_i = n_features_;
    d.known = d.total = parent->n_constant_features;
    while (More(d)) {
      intp f_j;
      if (!Next(&d, &f_j)) continue;
      cur.feature = features_[static_cast<size_t>(f_j)];
      const bool constant = part_.SortSamples(cur.feature);
      const intp n_missing = part_.n_missing;
      if (constant) {
        Constant(&d, f_j);
        continue;
      }
      Take(&d, f_j);
      const int cst = Cst(cur.feature);
      for (int s = 0; s < (n_missing != 0 ? 2 : 1); s++) {
        const bool missing_left = s == 1;
        if (missing_left) part_.ShiftMissingToTheLeft();
        c_.Reset();
        intp p = start, p_prev = start;
        while (p < end) {
          part_.NextP(&p_prev, &p, missing_left);
          if (p == end) continue;
          const intp n_left = p - start, n_right = end - p;
          if (n_left < b.min_samples_leaf || n_right < b.min_samples_leaf) continue;
          cur.pos = p;
          c_.Update(p);
          if (cst != 0 && !c_.CheckMonotonicity(cst, parent->lower_bound, parent->upper_bound)) continue;
          if (c_.wl < b.min_weight_leaf || c_.wr < b.min_weight_leaf) continue;
          const double proxy = c_.ProxyImprovement();
          if (proxy > best_proxy) {
            best_proxy = proxy;
            if (part_.n_categories_current > 0) {
              cur.split_kind = kSplitCategoricalBitset;
              part_.CatPositionToBitset(p, missing_left, cur.left_cat_bitset);
            } else {
              cur.split_kind = kSplitNumeric;
              cur.threshold = (p == end - n_missing && !missing_left)
                                  ? kInf
                                  : static_cast<double>(values_[p_prev]) / 2.0 + static_cast<double>(values_[p]) / 2.0;
            }
            cur.missing_go_to_left = n_missing == 0 ? n_left > n_right : missing_left;
            best = cur;
          }
        }
      }
    }
    if (best.pos < end) {
      part_.PartitionSamplesFinal(best);
      Finish(parent->impurity, &best);
    }
    Leave(parent, d);
    *out = best;
  }

  void SplitRandom(ParentInfo* parent, SplitRecord* out) {
    const intp start = start_, end = end_;
    const ExactTreeParams& b = params_.base;
    SplitRecord best, cur;
    best.pos = end;
    double best_proxy = -kInf;
    part_.InitNodeSplit(start, end);
    Draw d;
    d.f_i = n_features_;
    d.known = d.total = parent->n_constant_features;
    while (More(d)) {
      intp f_j;
      if (!Next(&d, &f_j)) continue;
      cur.feature = features_[static_cast<size_t>(f_j)];
      float lo, hi;
      part_.FindMinMax(cur.feature, &lo, &hi);
      const intp n_missing = part_.n_missing;
      if (end - start == n_missing || (hi <= lo + kFeatureThreshold && n_missing == 0)) {
        Constant(&d, f_j);
        continue;
      }
      Take(&d, f_j);
      const bool missing_left = n_missing != 0 ? SkRandInt(0, 2, &rand_) != 0 : false;
      cur.missing_go_to_left = missing_left;
      intp n_left = 0, n_right = 0;
      if (Categories(cur.feature) > 0) {
        // seeds are drawn until neither side is empty
        cur.split_kind = kSplitCategoricalHash;
        std::fill(cur.left_cat_bitset, cur.left_cat_bitset + 8, 0U);
        bool found = false;
        for (int attempt = 0; attempt < 100 && !found; attempt++) {
          cur.left_cat_bitset[0] = static_cast<std::uint32_t>(SkRandInt(1, kSkRandRMax, &rand_));
          cur.pos = part_.PartitionSamples(cur);
          n_left = cur.pos - start;
          n_right = end - cur.pos;
          found = n_left != 0 && n_right != 0;
        }
        if (!found) continue;
      } else {
        cur.split_kind = kSplitNumeric;
        const double low = lo, high = hi;
        cur.threshold = ((high - low) * static_cast<double>(SkRandR(&rand_)) / static_cast<double>(kSkRandRMax)) + low;
        if (cur.threshold == high) cur.threshold = low;
        cur.pos = part_.PartitionSamples(cur);
        n_left = cur.pos - start;
        n_right = end - cur.pos;
      }
      if (n_left < b.min_samples_leaf || n_right < b.min_samples_leaf) continue;
      c_.Reset();
      c_.Update(cur.pos);
      if (c_.wl < b.min_weight_leaf || c_.wr < b.min_weight_leaf) continue;
      const int cst = Cst(cur.feature);
      if (cst != 0 && !c_.CheckMonotonicity(cst, parent->lower_bound, parent->upper_bound)) continue;
      const double proxy = c_.ProxyImprovement();
      if (proxy > best_proxy) {
        cur.missing_go_to_left = n_missing != 0 ? missing_left : n_left > n_right;
        best_proxy = proxy;
        best = cur;
      }
    }
    if (best.pos < end) {
      if (cur.feature != best.feature) part_.PartitionSamplesFinal(best);
      Finish(parent->impurity, &best);
    }
    Leave(parent, d);
    *out = best;
  }

  void Finish(double impurity, SplitRecord* best) {
    c_.Reset();
    c_.Update(best->pos);
    c_.ChildrenImpurity(&best->impurity_left, &best->impurity_right);
    best->improvement = c_.ImpurityImprovement(impurity, best->impurity_left, best->impurity_right);
  }
  void Leave(ParentInfo* parent, const Draw& d) {
    std::copy(constants_.begin(), constants_.begin() + d.known, features_.begin());
    std::copy(features_.begin() + d.known, features_.begin() + d.known + d.found, constants_.begin() + d.known);
    parent->n_constant_features = d.total;
  }

  // Splits the samples [start, end) if they may be split. Returns is_leaf.
  bool Split(intp start, intp end, intp depth, bool first, ParentInfo* parent, SplitRecord* split) {
    const ExactTreeParams& b = params_.base;
    start_ = start;
    end_ = end;
    c_.Init(y_, w_, weighted_n_samples_, samples_, start, end);
    const intp n = end - start;
    bool leaf = depth >= b.max_depth || n < b.min_samples_split || n < 2 * b.min_samples_leaf ||
                c_.wn < 2 * b.min_weight_leaf;
    if (first) parent->impurity = c_.NodeImpurity();
    leaf = leaf || parent->impurity <= kEpsilon;
    if (!leaf) {
      if (params_.random_splitter) {
        SplitRandom(parent, split);
      } else {
        SplitBest(parent, split);
      }
      leaf = split->pos >= end || split->improvement + kEpsilon < b.min_impurity_decrease;
    }
    return leaf;
  }

  intp AddNode(intp parent, bool is_left, bool is_leaf, const SplitRecord& split, const ParentInfo& info, intp n) {
    const intp id = tree_.node_count();
    TreeNode node;
    std::memset(&node, 0, sizeof(node));
    node.impurity = info.impurity;
    node.n_node_samples = n;
    node.weighted_n_node_samples = c_.wn;
    if (is_leaf) {
      node.left_child = kTreeLeaf;
      node.right_child = kTreeLeaf;
      node.feature = kTreeUndefined;
      node.threshold = static_cast<double>(kTreeUndefined);
      node.split_kind = kSplitLeaf;
    } else {
      node.feature = split.feature;
      if (Categories(split.feature) > 0) {
        node.threshold = -kInf;
        std::memcpy(node.left_cat_bitset, split.left_cat_bitset, sizeof(node.left_cat_bitset));
      } else {
        node.threshold = split.threshold;
      }
      node.missing_go_to_left = split.missing_go_to_left ? 1 : 0;
      node.split_kind = split.split_kind;
    }
    tree_.nodes.push_back(node);
    if (parent != kTreeUndefined) {
      TreeNode& up = tree_.nodes[static_cast<size_t>(parent)];
      (is_left ? up.left_child : up.right_child) = id;
    }
    double value = c_.NodeValue();
    if (params_.monotonic != nullptr) {
      if (value < info.lower_bound) {
        value = info.lower_bound;
      } else if (value > info.upper_bound) {
        value = info.upper_bound;
      }
    }
    tree_.value.push_back(value);
    return id;
  }

  // Bounds of the children for monotonic constraints.
  static void ChildBounds(int cst, double lower, double upper, double middle, double* ll, double* lu, double* rl,
                          double* ru) {
    *ll = *rl = lower;
    *lu = *ru = upper;
    if (cst == 1) {
      *rl = middle;
      *lu = middle;
    } else if (cst == -1) {
      *ll = middle;
      *ru = middle;
    }
  }

  struct StackRecord {
    intp start, end, depth, parent;
    bool is_left;
    double impurity;
    intp n_constant_features;
    double lower, upper;
  };
  void DepthFirst() {
    std::vector<StackRecord> stack{{0, n_samples_, 0, kTreeUndefined, false, kInf, 0, -kInf, kInf}};
    bool first = true;
    intp max_depth_seen = -1;
    while (!stack.empty()) {
      const StackRecord r = stack.back();
      stack.pop_back();
      ParentInfo info;
      info.impurity = r.impurity;
      info.n_constant_features = r.n_constant_features;
      info.lower_bound = r.lower;
      info.upper_bound = r.upper;
      SplitRecord split;
      const bool leaf = Split(r.start, r.end, r.depth, first, &info, &split);
      first = false;
      const intp id = AddNode(r.parent, r.is_left, leaf, split, info, r.end - r.start);
      if (!leaf) {
        const int cst = Cst(split.feature);
        double ll, lu, rl, ru;
        ChildBounds(cst, info.lower_bound, info.upper_bound, cst != 0 ? c_.MiddleValue() : 0.0, &ll, &lu, &rl, &ru);
        stack.push_back({split.pos, r.end, r.depth + 1, id, false, split.impurity_right, info.n_constant_features, rl, ru});
        stack.push_back({r.start, split.pos, r.depth + 1, id, true, split.impurity_left, info.n_constant_features, ll, lu});
      }
      if (r.depth > max_depth_seen) max_depth_seen = r.depth;
    }
    tree_.max_depth = max_depth_seen;
  }

  struct FrontierRecord {
    intp node_id, start, end, pos, depth;
    bool is_leaf;
    double impurity, impurity_left, impurity_right, improvement, lower, upper, middle;
  };
  static bool Less(const FrontierRecord& a, const FrontierRecord& b) { return a.improvement < b.improvement; }
  FrontierRecord AddSplitNode(intp start, intp end, bool first, bool is_left, intp parent, intp depth, ParentInfo* info) {
    info->n_constant_features = 0;
    SplitRecord split;
    const bool leaf = Split(start, end, depth, first, info, &split);
    FrontierRecord r;
    r.node_id = AddNode(parent, is_left, leaf, split, *info, end - start);
    r.start = start;
    r.end = end;
    r.depth = depth;
    r.impurity = info->impurity;
    r.lower = info->lower_bound;
    r.upper = info->upper_bound;
    r.is_leaf = leaf;
    r.middle = !leaf && params_.monotonic != nullptr ? c_.MiddleValue() : 0.0;
    r.pos = leaf ? end : split.pos;
    r.improvement = leaf ? 0.0 : split.improvement;
    r.impurity_left = leaf ? info->impurity : split.impurity_left;
    r.impurity_right = leaf ? info->impurity : split.impurity_right;
    return r;
  }
  void BestFirst() {
    std::vector<FrontierRecord> frontier;
    auto push = [&](const FrontierRecord& r) {
      frontier.push_back(r);
      std::push_heap(frontier.begin(), frontier.end(), &Less);
    };
    intp left_splits = params_.max_leaf_nodes - 1, max_depth_seen = -1;
    ParentInfo info;
    push(AddSplitNode(0, n_samples_, true, true, kTreeUndefined, 0, &info));
    while (!frontier.empty()) {
      std::pop_heap(frontier.begin(), frontier.end(), &Less);
      const FrontierRecord r = frontier.back();
      frontier.pop_back();
      if (r.is_leaf || left_splits <= 0) {
        TreeNode& node = tree_.nodes[static_cast<size_t>(r.node_id)];
        node.left_child = kTreeLeaf;
        node.right_child = kTreeLeaf;
        node.feature = kTreeUndefined;
        node.threshold = static_cast<double>(kTreeUndefined);
      } else {
        double ll, lu, rl, ru;
        ChildBounds(Cst(tree_.nodes[static_cast<size_t>(r.node_id)].feature), r.lower, r.upper, r.middle, &ll, &lu, &rl, &ru);
        left_splits--;
        info.lower_bound = ll;
        info.upper_bound = lu;
        info.impurity = r.impurity_left;
        const FrontierRecord left = AddSplitNode(r.start, r.pos, false, true, r.node_id, r.depth + 1, &info);
        info.lower_bound = rl;
        info.upper_bound = ru;
        info.impurity = r.impurity_right;
        const FrontierRecord right = AddSplitNode(r.pos, r.end, false, false, r.node_id, r.depth + 1, &info);
        push(left);
        push(right);
      }
      if (r.depth > max_depth_seen) max_depth_seen = r.depth;
    }
    tree_.max_depth = max_depth_seen;
  }

  Criterion& c_;
  Partitioner& part_;
  intp* samples_;
  float* values_;
  intp n_samples_;
  double weighted_n_samples_;
  intp n_features_;
  const double* y_;
  const double* w_;
  const GeneralTreeParams& params_;
  std::uint32_t rand_;
  std::vector<intp> features_, constants_;
  intp start_ = 0, end_ = 0;
  Tree tree_;
};

// _cost_complexity_prune: the nodes that are leaves after pruning with ccp_alpha
std::vector<std::uint8_t> PrunedLeaves(const Tree& t, double ccp_alpha) {
  const size_t n = t.nodes.size();
  const double total = t.nodes[0].weighted_n_node_samples;
  std::vector<double> r_node(n), r_branch(n, 0.0);
  std::vector<intp> parent(n, 0), n_leaves(n, 0);
  std::vector<std::uint8_t> leaves(n, 0), candidate(n), in_subtree(n, 1);
  for (size_t i = 0; i < n; i++) r_node[i] = t.nodes[i].weighted_n_node_samples * t.nodes[i].impurity / total;
  std::vector<std::pair<intp, intp>> stack{{0, kTreeUndefined}};
  while (!stack.empty()) {
    const auto [id, up] = stack.back();
    stack.pop_back();
    const size_t i = static_cast<size_t>(id);
    parent[i] = up;
    if (t.nodes[i].left_child == kTreeLeaf) {
      leaves[i] = 1;
    } else {
      stack.push_back({t.nodes[i].left_child, id});
      stack.push_back({t.nodes[i].right_child, id});
    }
  }
  for (size_t l = 0; l < n; l++) {
    if (!leaves[l]) continue;
    r_branch[l] = r_node[l];
    const double current = r_node[l];
    for (size_t at = l; at != 0;) {
      const size_t up = static_cast<size_t>(parent[at]);
      r_branch[up] += current;
      n_leaves[up] += 1;
      at = up;
    }
  }
  for (size_t i = 0; i < n; i++) candidate[i] = !leaves[i];
  while (candidate[0]) {
    double effective = std::numeric_limits<double>::max();
    size_t pruned = 0;
    for (size_t i = 0; i < n; i++) {
      if (!candidate[i]) continue;
      const double alpha = (r_node[i] - r_branch[i]) / static_cast<double>(n_leaves[i] - 1);
      if (alpha < effective) {
        effective = alpha;
        pruned = i;
      }
    }
    if (ccp_alpha < effective) break;
    std::vector<intp> todo{static_cast<intp>(pruned)};
    while (!todo.empty()) {
      const size_t i = static_cast<size_t>(todo.back());
      todo.pop_back();
      if (!in_subtree[i]) continue;
      candidate[i] = leaves[i] = in_subtree[i] = 0;
      if (t.nodes[i].left_child != kTreeLeaf) {
        todo.push_back(t.nodes[i].left_child);
        todo.push_back(t.nodes[i].right_child);
      }
    }
    leaves[pruned] = in_subtree[pruned] = 1;
    const intp gone = n_leaves[pruned] - 1;
    n_leaves[pruned] = 0;
    const double diff = r_node[pruned] - r_branch[pruned];
    r_branch[pruned] = r_node[pruned];
    for (intp up = parent[pruned]; up != kTreeUndefined; up = parent[static_cast<size_t>(up)]) {
      n_leaves[static_cast<size_t>(up)] -= gone;
      r_branch[static_cast<size_t>(up)] += diff;
    }
  }
  return leaves;
}

}  // namespace

Tree CollapseTree(const Tree& t, const std::vector<std::uint8_t>& make_leaf, std::vector<intp>* new_id) {
  Tree out;
  out.n_features = t.n_features;
  out.categories = t.categories;
  out.category_has_nan = t.category_has_nan;
  if (new_id != nullptr) new_id->assign(t.nodes.size(), -1);
  struct Rec {
    intp from, depth, parent;
    bool is_left;
  };
  std::vector<Rec> todo{{0, 0, kTreeUndefined, false}};
  std::vector<intp> below;
  intp deepest = -1;
  while (!todo.empty()) {
    const Rec r = todo.back();
    todo.pop_back();
    const TreeNode& from = t.nodes[static_cast<size_t>(r.from)];
    const bool leaf = from.left_child == kTreeLeaf || make_leaf[static_cast<size_t>(r.from)] != 0;
    TreeNode node = from;
    if (leaf) {
      node.left_child = kTreeLeaf;
      node.right_child = kTreeLeaf;
      node.feature = kTreeUndefined;
      node.threshold = static_cast<double>(kTreeUndefined);
      node.missing_go_to_left = 0;
      node.split_kind = kSplitLeaf;
      std::memset(node.left_cat_bitset, 0, sizeof(node.left_cat_bitset));
    }
    const intp id = out.node_count();
    out.nodes.push_back(node);
    out.value.push_back(t.value[static_cast<size_t>(r.from)]);
    if (!t.hist_bin.empty()) out.hist_bin.push_back(leaf ? -1 : t.hist_bin[static_cast<size_t>(r.from)]);
    if (r.parent != kTreeUndefined) {
      TreeNode& up = out.nodes[static_cast<size_t>(r.parent)];
      (r.is_left ? up.left_child : up.right_child) = id;
    }
    if (new_id != nullptr) {
      // this node, and with it everything that was below a node made a leaf
      below.assign(1, r.from);
      while (!below.empty()) {
        const size_t at = static_cast<size_t>(below.back());
        below.pop_back();
        (*new_id)[at] = id;
        if (leaf && t.nodes[at].left_child != kTreeLeaf) {
          below.push_back(t.nodes[at].left_child);
          below.push_back(t.nodes[at].right_child);
        }
      }
    }
    if (!leaf) {
      todo.push_back({from.right_child, r.depth + 1, id, false});
      todo.push_back({from.left_child, r.depth + 1, id, true});
    }
    if (r.depth > deepest) deepest = r.depth;
  }
  out.max_depth = deepest;
  return out;
}

Tree PruneTree(const Tree& tree, double ccp_alpha, std::vector<intp>* new_id) {
  return CollapseTree(tree, PrunedLeaves(tree, ccp_alpha), new_id);
}

Tree BuildGeneralTree(const float* const* cols, const SparseMatrix* sparse, intp n_rows, intp n_features,
                      const double* y, const double* sample_weight, const std::uint8_t* missing_mask,
                      const GeneralTreeParams& params, std::uint32_t rand_r_state) {
  if (params.criterion == TreeCriterion::kPoisson) {
    double sum = 0.0;
    for (intp i = 0; i < n_rows; i++) {
      if (y[i] < 0)
        throw std::invalid_argument("Some value(s) of y are negative which is not allowed for Poisson regression.");
      sum += y[i];
    }
    if (sum <= 0)
      throw std::invalid_argument("Sum of y is not positive which is necessary for Poisson regression.");
  }
  // Splitter.init
  std::vector<intp> samples(static_cast<size_t>(n_rows));
  std::vector<float> values(static_cast<size_t>(n_rows));
  intp n_samples = 0;
  double weighted = 0.0;
  for (intp i = 0; i < n_rows; i++) {
    if (sample_weight == nullptr || sample_weight[i] != 0.0) samples[static_cast<size_t>(n_samples++)] = i;
    weighted += sample_weight == nullptr ? 1.0 : sample_weight[i];
  }
  std::unique_ptr<Criterion> criterion;
  switch (params.criterion) {
    case TreeCriterion::kAbsoluteError: criterion = std::make_unique<Mae>(n_rows); break;
    case TreeCriterion::kPoisson: criterion = std::make_unique<PoissonCriterion>(); break;
    default: criterion = std::make_unique<Mse>();
  }
  Tree tree;
  if (sparse != nullptr) {
    SparsePartitioner part(*sparse, n_samples, &samples, &values);
    tree = Grower<SparsePartitioner>(criterion.get(), &part, &samples, &values, n_samples, weighted, n_features, y,
                                     sample_weight, params, rand_r_state)
               .Build();
  } else {
    DensePartitioner part(cols, missing_mask, &samples, &values, y, sample_weight, params.n_categories);
    tree = Grower<DensePartitioner>(criterion.get(), &part, &samples, &values, n_samples, weighted, n_features, y,
                                    sample_weight, params, rand_r_state)
               .Build();
  }
  return params.ccp_alpha == 0.0 ? tree : PruneTree(tree, params.ccp_alpha);
}

}  // namespace ngb
