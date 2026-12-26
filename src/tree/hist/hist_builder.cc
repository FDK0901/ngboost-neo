#include "tree/hist/hist_builder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>

#include "collective/communicator.h"
#include "core/parallel.h"
#include "tree/exact/general_builder.h"

namespace ngb {
namespace {

const double kInf = std::numeric_limits<double>::infinity();
const double kEpsilon = std::numeric_limits<double>::epsilon();

// Floating-point sums over rows (only the sum of squares, used for a node's
// impurity) are taken in fixed blocks combined in order, so they do not depend
// on how many threads did the work.
constexpr intp kSumBlock = 1 << 14;

// ---- fixed-point targets and weights ------------------------------------------

// The power of two by which values of magnitude <= max_abs are scaled so that
// the sum of n of them fits a signed 64-bit integer with room to spare.
int QuantExponent(double max_abs, intp n) {
  if (!(max_abs > 0.0) || !std::isfinite(max_abs)) return 0;
  int bits_n = 1;
  while ((static_cast<std::uint64_t>(1) << bits_n) <= static_cast<std::uint64_t>(n)) bits_n++;
  int e = 62 - bits_n - (std::ilogb(max_abs) + 1);
  return std::max(-1000, std::min(1000, e));
}

// ---- host-side tree growth -------------------------------------------------------

struct NodeStats {
  std::int64_t qg = 0;   // sum of quantised w * g
  std::int64_t qw = 0;   // sum of quantised w (unused when unweighted)
  std::int64_t cnt = 0;  // rows with non-zero weight
  double sum_g2 = 0.0;   // sum of w * g * g
};

struct LevelNode {
  intp tree_id = 0;
  NodeStats s;
  int slot = -1;
  bool active = false;
  bool split = false;
  intp col = 0;
  int bin = 0;
  bool missing_left = false;
  double threshold = 0.0;
  double lower = -kInf, upper = kInf;  // bounds on the values below, from monotonic constraints
  bool wanted = false;                 // has a split that passes every rule
  double gain = 0.0;                   // its impurity improvement
};

// The choices that have to come out alike on every worker and device (which
// features a node tries, where a random cut falls): a stream per tree and node.
struct NodeRng {
  std::uint64_t s;
  NodeRng(std::uint64_t seed, std::uint64_t node)
      : s(seed * 0x9E3779B97F4A7C15ULL + node * 0xBF58476D1CE4E5B9ULL + 0x94D049BB133111EBULL) {}
  std::uint64_t Next() {  // splitmix64
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double Uniform() { return static_cast<double>(Next() >> 11) * (1.0 / 9007199254740992.0); }
};

// Plain 64-bit fields only, so that it can be sent between workers as bytes.
struct Candidate {
  double proxy = -kInf;
  std::int64_t col = -1;
  std::int64_t bin = 0;
  std::int64_t missing_left = 0;
  double threshold = 0.0;
  std::int64_t qgl = 0, qwl = 0, cl = 0;
};

class HistBuilder {
 public:
  HistBuilder(const BinnedMatrix& binned, HistDevice* device, intp n_rows, const intp* cols,
              intp n_cols, const double* g, const double* w, const HistTreeParams& params,
              int n_threads, Communicator* comm)
      : binned_(binned),
        device_(device),
        n_(n_rows),
        cols_(cols),
        n_cols_(n_cols),
        g_(g),
        w_(w),
        params_(params),
        n_threads_(std::max(1, n_threads)),
        comm_(comm),
        weighted_(w != nullptr) {}

  // Targets on the device: `session` does all per-row work.
  HistBuilder(const BinnedMatrix& binned, HistSession* session, intp n_rows, const intp* cols, intp n_cols,
              const HistTreeParams& params, int n_threads, Communicator* comm)
      : binned_(binned),
        device_(nullptr),
        n_(n_rows),
        cols_(cols),
        n_cols_(n_cols),
        g_(nullptr),
        w_(nullptr),
        params_(params),
        n_threads_(std::max(1, n_threads)),
        comm_(comm),
        weighted_(session->device_weighted()),
        external_(session) {}

  Tree Build(const intp* rows, std::vector<std::int32_t>* leaf_of, Tree* session_tree = nullptr);

 private:
  double Wd(intp i) const { return w_ == nullptr ? 1.0 : w_[i]; }
  double G(const NodeStats& s) const { return static_cast<double>(s.qg) * inv_scale_g_; }
  double Wt(const NodeStats& s) const {
    return weighted_ ? static_cast<double>(s.qw) * inv_scale_w_ : static_cast<double>(s.cnt);
  }
  double Impurity(const NodeStats& s) const {
    const double wt = Wt(s);
    const double mean = G(s) / wt;
    return s.sum_g2 / wt - mean * mean;
  }

  bool CanSplit(const NodeStats& s, intp depth) const {
    if (depth >= params_.max_depth) return false;
    if (s.cnt < params_.min_samples_split) return false;
    if (s.cnt < 2 * params_.min_samples_leaf) return false;
    const double wt = Wt(s);
    if (wt < 2.0 * params_.min_weight_leaf) return false;
    if (!(wt > 0.0)) return false;
    return Impurity(s) > kEpsilon;
  }

  intp AddNode(Tree* tree, const NodeStats& s, double lower = -kInf, double upper = kInf) const {
    TreeNode node;
    std::memset(&node, 0, sizeof(node));
    node.left_child = kTreeLeaf;
    node.right_child = kTreeLeaf;
    node.feature = kTreeUndefined;
    node.threshold = static_cast<double>(kTreeUndefined);
    node.split_kind = kSplitLeaf;
    const double wt = Wt(s);
    node.impurity = wt > 0.0 ? Impurity(s) : 0.0;
    node.n_node_samples = static_cast<intp>(s.cnt);
    node.weighted_n_node_samples = wt;
    tree->nodes.push_back(node);
    double value = wt > 0.0 ? G(s) / wt : 0.0;
    if (params_.monotonic != nullptr) value = value < lower ? lower : (value > upper ? upper : value);
    tree->value.push_back(value);
    tree->hist_bin.push_back(-1);
    return tree->node_count() - 1;
  }

  Candidate BestSplit(const LevelNode& node, const HistInts& hist, size_t base) const {
    const bool weighted = weighted_;
    const double Gt = G(node.s), Wtot = Wt(node.s);
    const std::int64_t C = node.s.cnt;
    const std::int64_t msl = params_.min_samples_leaf;
    const double mwl = params_.min_weight_leaf;
    // max_features: the features in a random order, until that many have been tried
    const bool limited = params_.max_features > 0 && params_.max_features < n_cols_;
    NodeRng rng(params_.seed, static_cast<std::uint64_t>(node.tree_id));
    std::vector<intp> order;
    if (limited) {
      order.resize(static_cast<size_t>(n_cols_));
      for (intp q = 0; q < n_cols_; q++) order[static_cast<size_t>(q)] = q;
      for (intp q = n_cols_ - 1; q > 0; q--)
        std::swap(order[static_cast<size_t>(q)], order[static_cast<size_t>(rng.Next() % static_cast<std::uint64_t>(q + 1))]);
    }
    intp tried = 0;
    Candidate best;
    for (intp at = 0; at < n_cols_; at++) {
      if (limited && tried >= params_.max_features) break;
      const intp j = limited ? order[static_cast<size_t>(at)] : at;
      const int cst = params_.monotonic == nullptr ? 0 : params_.monotonic[j];
      const intp f = cols_[j];
      const int nv = binned_.n_value_bins(f);
      const size_t o = base + static_cast<size_t>(j) * kBinSlots;
      const std::int64_t* hg = hist.g.data() + o;
      const std::int64_t* hc = hist.c.data() + o;
      const std::int64_t* hw = weighted ? hist.w.data() + o : nullptr;
      const std::int64_t mc = hc[kMissingBin];
      const bool has_missing = mc > 0;
      if (nv < 2 && !has_missing) continue;
      const float* cuts = binned_.cuts[static_cast<size_t>(f)].data();
      std::int64_t qg = 0, qw = 0, c = 0;
      auto consider = [&](std::int64_t qgl, std::int64_t qwl, std::int64_t cl, int bin, bool missing_left,
                          double threshold) {
        const std::int64_t cr = C - cl;
        if (cl < msl || cr < msl) return;
        const double gl = static_cast<double>(qgl) * inv_scale_g_;
        const double wl = weighted ? static_cast<double>(qwl) * inv_scale_w_ : static_cast<double>(cl);
        const double gr = Gt - gl, wr = Wtot - wl;
        if (wl < mwl || wr < mwl) return;
        if (!(wl > 0.0) || !(wr > 0.0)) return;
        if (cst != 0) {
          // the two means in the order asked for, and inside the bounds of the node
          const double vl = gl / wl, vr = gr / wr;
          if (!(vl >= node.lower && vr >= node.lower && vl <= node.upper && vr <= node.upper && (vl - vr) * cst <= 0))
            return;
        }
        const double proxy = gl * gl / wl + gr * gr / wr;
        // A split has to beat the best one by more than rounding: features that
        // separate the same rows (often as mirror images) tie exactly, and which
        // one wins must not hang on the last bit of a device's exp or log.
        if (best.col < 0 ? proxy > best.proxy : proxy > best.proxy * (1.0 + 1e-10)) {
          best.proxy = proxy;
          best.col = j;
          best.bin = bin;
          // with no missing value in the node, missing values later follow the larger side
          best.missing_left = (has_missing ? missing_left : (cl > cr)) ? 1 : 0;
          best.threshold = threshold;
          best.qgl = qgl;
          best.qwl = qwl;
          best.cl = cl;
        }
      };
      if (limited || params_.random_splitter) {
        // the value bins that hold rows of this node
        int lo = -1, hi = -1;
        for (int b = 0; b < nv; b++) {
          if (hc[b] == 0) continue;
          if (lo < 0) lo = b;
          hi = b;
        }
        if (lo < 0 || (lo == hi && !has_missing)) continue;  // one value here: nothing to try
        tried++;
        if (params_.random_splitter) {
          // one cut, drawn evenly between the smallest and the largest cut that
          // separates values of the node; missing values to a random side
          const bool missing_left = has_missing && (rng.Next() & 1) != 0;
          int cut = hi;  // every value on the left
          if (lo < hi) {
            const double a = static_cast<double>(cuts[lo]), z = static_cast<double>(cuts[hi - 1]);
            const double u = a + (z - a) * rng.Uniform();
            cut = lo;
            while (cut < hi - 1 && static_cast<double>(cuts[cut]) < u) cut++;
          } else if (missing_left) {
            continue;
          }
          for (int b = 0; b <= cut; b++) {
            qg += hg[b];
            c += hc[b];
            if (weighted) qw += hw[b];
          }
          const double threshold = cut == nv - 1 ? kInf : static_cast<double>(cuts[cut]);
          if (missing_left) {
            consider(qg + hg[kMissingBin], weighted ? qw + hw[kMissingBin] : 0, c + mc, cut, true, threshold);
          } else {
            consider(qg, qw, c, cut, false, threshold);
          }
          continue;
        }
      }
      for (int b = 0; b < nv; b++) {
        qg += hg[b];
        c += hc[b];
        if (weighted) qw += hw[b];
        if (b == nv - 1) {
          // every value on the left, missing values on the right
          if (has_missing) consider(qg, qw, c, b, false, kInf);
          break;
        }
        const double threshold = static_cast<double>(cuts[b]);
        consider(qg, qw, c, b, false, threshold);
        if (has_missing)
          consider(qg + hg[kMissingBin], weighted ? qw + hw[kMissingBin] : 0, c + mc, b, true, threshold);
      }
    }
    return best;
  }

  const BinnedMatrix& binned_;
  HistDevice* device_;
  intp n_;
  const intp* cols_;
  intp n_cols_;
  const double* g_;
  const double* w_;
  HistTreeParams params_;
  int n_threads_;
  Communicator* comm_;
  bool weighted_;
  HistSession* external_ = nullptr;
  double inv_scale_g_ = 1.0, inv_scale_w_ = 1.0, inv_scale_2_ = 1.0;
  std::vector<double> gain_;  // per node of the tree: the gain of its split, -inf if it has none

  std::vector<std::uint8_t> BestFirst(const Tree& tree) const;
};

Tree HistBuilder::Build(const intp* rows, std::vector<std::int32_t>* leaf_of, Tree* session_tree) {
  Tree tree;
  tree.n_features = n_cols_;
  const bool weighted = weighted_;
  const bool on_device = external_ != nullptr;

  NodeStats root;
  std::vector<std::int32_t> node_of;
  std::unique_ptr<HistSession> owned;
  HistSession* session = external_;
  std::vector<std::int64_t> qg, qw;
  if (on_device) {
    // ---- the device quantises its own targets and reports the totals ----
    double max_wg = 0.0, max_w = 0.0, max_2 = 0.0;
    session->MaxAbs(&max_wg, &max_w, &max_2);
    // One scale for all workers: the largest magnitudes and the row count overall.
    std::int64_t n_all = n_;
    if (comm_ != nullptr) {
      double mx[3] = {max_wg, max_w, max_2};
      comm_->MaxF64(mx, 3);
      max_wg = mx[0];
      max_w = mx[1];
      max_2 = mx[2];
      comm_->SumI64(&n_all, 1);
    }
    const int eg = QuantExponent(max_wg, n_all), ew = QuantExponent(max_w, n_all), e2 = QuantExponent(max_2, n_all);
    inv_scale_g_ = std::ldexp(1.0, -eg);
    inv_scale_w_ = std::ldexp(1.0, -ew);
    inv_scale_2_ = std::ldexp(1.0, -e2);
    HistSession::Totals t = session->Quantise(eg, ew, e2);
    if (comm_ != nullptr) {
      std::int64_t r[4] = {t.qg, t.qw, t.cnt, t.q2};
      comm_->SumI64(r, 4);
      t.qg = r[0];
      t.qw = r[1];
      t.cnt = r[2];
      t.q2 = r[3];
    }
    root.qg = t.qg;
    root.qw = t.qw;
    root.cnt = t.cnt;
    root.sum_g2 = static_cast<double>(t.q2) * inv_scale_2_;
  } else {
    // ---- quantise the targets (and weights) and total the root ----
    double max_wg = 0.0, max_w = 0.0;
    for (intp i = 0; i < n_; i++) {
      const double w = Wd(i);
      const double a = std::fabs(w * g_[i]);
      if (a > max_wg) max_wg = a;
      if (std::fabs(w) > max_w) max_w = std::fabs(w);
    }
    // One scale for all workers: the largest magnitude and the row count overall.
    std::int64_t n_all = n_;
    if (comm_ != nullptr) {
      double mx[2] = {max_wg, max_w};
      comm_->MaxF64(mx, 2);
      max_wg = mx[0];
      max_w = mx[1];
      comm_->SumI64(&n_all, 1);
    }
    const int eg = QuantExponent(max_wg, n_all);
    const int ew = QuantExponent(max_w, n_all);
    inv_scale_g_ = std::ldexp(1.0, -eg);
    inv_scale_w_ = std::ldexp(1.0, -ew);
    qg.resize(static_cast<size_t>(n_));
    if (weighted) qw.resize(static_cast<size_t>(n_));
    const intp n_blocks = (n_ + kSumBlock - 1) / kSumBlock;
    std::vector<NodeStats> part(static_cast<size_t>(std::max<intp>(n_blocks, 1)));
    ParallelFor(n_blocks, n_threads_, 1, [&](intp bb, intp be) {
      for (intp blk = bb; blk < be; blk++) {
        NodeStats s;
        const intp e = std::min(n_, (blk + 1) * kSumBlock);
        for (intp i = blk * kSumBlock; i < e; i++) {
          const double w = Wd(i);
          const double wg = w * g_[i];
          const std::int64_t q = std::llround(std::ldexp(wg, eg));
          qg[static_cast<size_t>(i)] = q;
          if (weighted) qw[static_cast<size_t>(i)] = std::llround(std::ldexp(w, ew));
          if (w == 0.0) {
            if (weighted) qw[static_cast<size_t>(i)] = 0;
            continue;
          }
          s.qg += q;
          if (weighted) s.qw += qw[static_cast<size_t>(i)];
          s.cnt += 1;
          s.sum_g2 += wg * g_[i];
        }
        part[static_cast<size_t>(blk)] = s;
      }
    });
    for (const NodeStats& s : part) {
      root.qg += s.qg;
      root.qw += s.qw;
      root.cnt += s.cnt;
      root.sum_g2 += s.sum_g2;
    }
    if (comm_ != nullptr) {
      std::int64_t r[3] = {root.qg, root.qw, root.cnt};
      comm_->SumI64(r, 3);
      root.qg = r[0];
      root.qw = r[1];
      root.cnt = r[2];
      comm_->SumF64(&root.sum_g2, 1);
    }
    node_of.assign(static_cast<size_t>(n_), 0);
    owned = device_->NewSession(n_threads_);
    session = owned.get();
    session->Begin(qg.data(), weighted ? qw.data() : nullptr, node_of.data());
  }

  std::vector<LevelNode> level(1);
  level[0].tree_id = AddNode(&tree, root);
  level[0].s = root;

  HistInts hist, prev_hist;
  std::vector<int> prev_slot_of_parent;  // per node of the current level: slot of its parent in prev_hist
  std::vector<intp> sibling;             // per node of the current level: index of its sibling
  intp max_depth_seen = 0;
  const double root_w = Wt(root);
  const size_t slot_size = static_cast<size_t>(n_cols_) * kBinSlots;

  for (intp depth = 0; depth < params_.max_depth; depth++) {
    const intp n_level = static_cast<intp>(level.size());
    bool any_active = false;
    for (LevelNode& nd : level) {
      nd.active = CanSplit(nd.s, depth);
      any_active = any_active || nd.active;
    }
    if (!any_active || n_cols_ == 0) break;

    // One histogram slot per node that needs one at this level: the smaller
    // child of each split parent is built, the other derived by subtraction.
    int n_slots = 0;
    std::vector<std::int32_t> slot_of_node(static_cast<size_t>(tree.node_count()), -1);
    std::vector<char> build(static_cast<size_t>(n_level), 0), derive(static_cast<size_t>(n_level), 0);
    if (depth == 0) {
      build[0] = 1;
    } else {
      for (intp a = 0; a < n_level; a += 2) {
        const intp b = a + 1;
        if (!level[static_cast<size_t>(a)].active && !level[static_cast<size_t>(b)].active) continue;
        const intp small = level[static_cast<size_t>(a)].s.cnt <= level[static_cast<size_t>(b)].s.cnt ? a : b;
        const intp large = small == a ? b : a;
        build[static_cast<size_t>(small)] = 1;
        if (level[static_cast<size_t>(large)].active) derive[static_cast<size_t>(large)] = 1;
      }
    }
    for (intp a = 0; a < n_level; a++) {
      if (build[static_cast<size_t>(a)] || derive[static_cast<size_t>(a)]) level[static_cast<size_t>(a)].slot = n_slots++;
    }
    for (intp a = 0; a < n_level; a++) {
      if (build[static_cast<size_t>(a)])
        slot_of_node[static_cast<size_t>(level[static_cast<size_t>(a)].tree_id)] = level[static_cast<size_t>(a)].slot;
    }
    const size_t total = static_cast<size_t>(n_slots) * slot_size;
    hist.g.assign(total, 0);
    hist.c.assign(total, 0);
    if (weighted) {
      hist.w.assign(total, 0);
    } else {
      hist.w.clear();
    }
    session->BuildHistograms(slot_of_node.data(), tree.node_count(), n_slots, &hist);
    if (comm_ != nullptr) {
      comm_->SumI64(hist.g.data(), total);
      comm_->SumI64(hist.c.data(), total);
      if (weighted) comm_->SumI64(hist.w.data(), total);
    }
    if (depth > 0) {
      ParallelTasks(n_level, n_threads_, [&](intp a) {
        if (!derive[static_cast<size_t>(a)]) return;
        const intp sib = sibling[static_cast<size_t>(a)];
        const size_t po = static_cast<size_t>(prev_slot_of_parent[static_cast<size_t>(a)]) * slot_size;
        const size_t so = static_cast<size_t>(level[static_cast<size_t>(sib)].slot) * slot_size;
        const size_t oo = static_cast<size_t>(level[static_cast<size_t>(a)].slot) * slot_size;
        for (size_t q = 0; q < slot_size; q++) {
          hist.g[oo + q] = prev_hist.g[po + q] - hist.g[so + q];
          hist.c[oo + q] = prev_hist.c[po + q] - hist.c[so + q];
          if (weighted) hist.w[oo + q] = prev_hist.w[po + q] - hist.w[so + q];
        }
      });
    }

    // Best split of every active node.
    std::vector<Candidate> best(static_cast<size_t>(n_level));
    ParallelTasks(n_level, n_threads_, [&](intp a) {
      const LevelNode& nd = level[static_cast<size_t>(a)];
      if (!nd.active) return;
      best[static_cast<size_t>(a)] = BestSplit(nd, hist, static_cast<size_t>(nd.slot) * slot_size);
    });

    // Rank 0 decides: its candidates are the ones every worker uses.
    if (comm_ != nullptr) comm_->Broadcast(best.data(), best.size() * sizeof(Candidate));

    // Create the children.
    std::vector<LevelNode> next;
    std::vector<int> next_parent_slot;
    std::vector<intp> next_sibling;
    std::vector<intp> left_child_of(static_cast<size_t>(n_level), -1);  // index in `next`
    for (intp a = 0; a < n_level; a++) {
      LevelNode& nd = level[static_cast<size_t>(a)];
      const Candidate& c = best[static_cast<size_t>(a)];
      if (!nd.active || c.col < 0) continue;
      const double gt = G(nd.s), wt = Wt(nd.s);
      nd.gain = (c.proxy - gt * gt / wt) / root_w;
      nd.wanted = !(nd.gain + kEpsilon < params_.min_impurity_decrease);
      if (nd.wanted) {
        gain_.resize(static_cast<size_t>(tree.node_count()), -kInf);
        gain_[static_cast<size_t>(nd.tree_id)] = nd.gain;
      }
    }
    // max_leaf_nodes: only the nodes that best-first growth could still reach are
    // split (what it would do is settled at the end, when all gains are known)
    std::vector<std::uint8_t> reachable;
    if (params_.max_leaf_nodes >= 0) reachable = BestFirst(tree);
    for (intp a = 0; a < n_level; a++) {
      LevelNode& nd = level[static_cast<size_t>(a)];
      const Candidate& c = best[static_cast<size_t>(a)];
      if (!nd.wanted) continue;
      if (params_.max_leaf_nodes >= 0 && !reachable[static_cast<size_t>(nd.tree_id)]) continue;
      const double gt = G(nd.s), wt = Wt(nd.s);
      nd.split = true;
      nd.col = static_cast<intp>(c.col);
      nd.bin = static_cast<int>(c.bin);
      nd.missing_left = c.missing_left != 0;
      nd.threshold = c.threshold;
      LevelNode l, r;
      l.s.qg = c.qgl;
      l.s.qw = c.qwl;
      l.s.cnt = c.cl;
      r.s.qg = nd.s.qg - c.qgl;
      r.s.qw = nd.s.qw - c.qwl;
      r.s.cnt = nd.s.cnt - c.cl;
      l.lower = r.lower = nd.lower;
      l.upper = r.upper = nd.upper;
      const int cst = params_.monotonic == nullptr ? 0 : params_.monotonic[c.col];
      if (cst != 0) {
        // the children's values stay on their side of the middle of the two means
        const double gl = static_cast<double>(c.qgl) * inv_scale_g_;
        const double wl = weighted ? static_cast<double>(c.qwl) * inv_scale_w_ : static_cast<double>(c.cl);
        const double middle = gl / (2 * wl) + (gt - gl) / (2 * (wt - wl));
        if (cst > 0) {
          l.upper = middle;
          r.lower = middle;
        } else {
          l.lower = middle;
          r.upper = middle;
        }
      }
      left_child_of[static_cast<size_t>(a)] = static_cast<intp>(next.size());
      next.push_back(l);
      next.push_back(r);
      next_parent_slot.push_back(nd.slot);
      next_parent_slot.push_back(nd.slot);
      next_sibling.push_back(static_cast<intp>(next.size()) - 1);
      next_sibling.push_back(static_cast<intp>(next.size()) - 2);
    }
    if (next.empty()) break;

    // Route the rows of split nodes to their children (here and on the device)
    // and total w * g^2 in each child.
    const intp n_next = static_cast<intp>(next.size());
    std::vector<intp> level_index_of_node(static_cast<size_t>(tree.node_count()), -1);
    for (intp a = 0; a < n_level; a++)
      level_index_of_node[static_cast<size_t>(level[static_cast<size_t>(a)].tree_id)] = a;
    const intp first_child_id = tree.node_count();
    std::vector<HistSplit> splits;
    for (intp a = 0; a < n_level; a++) {
      const LevelNode& nd = level[static_cast<size_t>(a)];
      if (!nd.split) continue;
      HistSplit sp;
      sp.node = static_cast<std::int32_t>(nd.tree_id);
      sp.left_child = static_cast<std::int32_t>(first_child_id + left_child_of[static_cast<size_t>(a)]);
      sp.col = static_cast<std::int32_t>(nd.col);
      sp.bin = static_cast<std::int32_t>(nd.bin);
      sp.missing_left = nd.missing_left ? 1 : 0;
      splits.push_back(sp);
    }
    if (on_device) {
      std::vector<std::int64_t> q2(static_cast<size_t>(n_next), 0);
      session->ApplySplitsSumSquares(splits.data(), static_cast<intp>(splits.size()),
                                     static_cast<std::int32_t>(first_child_id), n_next, q2.data());
      if (comm_ != nullptr) comm_->SumI64(q2.data(), q2.size());
      for (intp cidx = 0; cidx < n_next; cidx++)
        next[static_cast<size_t>(cidx)].s.sum_g2 = static_cast<double>(q2[static_cast<size_t>(cidx)]) * inv_scale_2_;
    } else {
      const intp n_blocks = (n_ + kSumBlock - 1) / kSumBlock;
      std::vector<double> part(static_cast<size_t>(n_blocks * n_next), 0.0);
      ParallelFor(n_blocks, n_threads_, 1, [&](intp bb, intp be) {
        for (intp blk = bb; blk < be; blk++) {
          double* acc = part.data() + blk * n_next;
          const intp e = std::min(n_, (blk + 1) * kSumBlock);
          for (intp i = blk * kSumBlock; i < e; i++) {
            const intp a = level_index_of_node[static_cast<size_t>(node_of[static_cast<size_t>(i)])];
            if (a < 0) continue;
            const LevelNode& nd = level[static_cast<size_t>(a)];
            if (!nd.split) continue;
            const intp row = rows == nullptr ? i : rows[i];
            const std::uint8_t bin = binned_.cols[static_cast<size_t>(cols_[nd.col])][row];
            const bool go_left = bin == kMissingBin ? nd.missing_left : (bin <= nd.bin);
            const intp child = left_child_of[static_cast<size_t>(a)] + (go_left ? 0 : 1);
            node_of[static_cast<size_t>(i)] = static_cast<std::int32_t>(first_child_id + child);
            const double w = Wd(i);
            if (w != 0.0) acc[child] += w * g_[i] * g_[i];
          }
        }
      });
      for (intp blk = 0; blk < n_blocks; blk++)
        for (intp cidx = 0; cidx < n_next; cidx++)
          next[static_cast<size_t>(cidx)].s.sum_g2 += part[static_cast<size_t>(blk * n_next + cidx)];
      if (comm_ != nullptr) {
        std::vector<double> g2(static_cast<size_t>(n_next));
        for (intp cidx = 0; cidx < n_next; cidx++) g2[static_cast<size_t>(cidx)] = next[static_cast<size_t>(cidx)].s.sum_g2;
        comm_->SumF64(g2.data(), g2.size());
        for (intp cidx = 0; cidx < n_next; cidx++) next[static_cast<size_t>(cidx)].s.sum_g2 = g2[static_cast<size_t>(cidx)];
      }
      session->ApplySplits(splits.data(), static_cast<intp>(splits.size()));
    }

    // Add the children to the tree (in the order of `next`) and link them.
    for (intp cidx = 0; cidx < n_next; cidx++) {
      LevelNode& child = next[static_cast<size_t>(cidx)];
      child.tree_id = AddNode(&tree, child.s, child.lower, child.upper);
    }
    for (intp a = 0; a < n_level; a++) {
      const LevelNode& nd = level[static_cast<size_t>(a)];
      if (!nd.split) continue;
      TreeNode& tn = tree.nodes[static_cast<size_t>(nd.tree_id)];
      const intp lc = left_child_of[static_cast<size_t>(a)];
      tn.left_child = next[static_cast<size_t>(lc)].tree_id;
      tn.right_child = next[static_cast<size_t>(lc + 1)].tree_id;
      tn.feature = nd.col;
      tn.threshold = nd.threshold;
      tn.missing_go_to_left = nd.missing_left ? 1 : 0;
      tn.split_kind = kSplitNumeric;
      tree.hist_bin[static_cast<size_t>(nd.tree_id)] = static_cast<std::int32_t>(nd.bin);
    }
    max_depth_seen = depth + 1;

    std::swap(prev_hist, hist);
    prev_slot_of_parent = next_parent_slot;
    sibling = next_sibling;
    level.swap(next);
  }

  tree.max_depth = max_depth_seen;
  if (leaf_of != nullptr && !on_device) leaf_of->swap(node_of);
  if (params_.max_leaf_nodes < 0 && params_.ccp_alpha == 0.0) return tree;

  // ---- nodes that best-first growth would not have made, and pruning ----
  // The session (and so the device) keeps its numbering of the nodes; the tree
  // that is returned has only the nodes that are left.
  std::vector<intp> new_id(static_cast<size_t>(tree.node_count()));
  for (size_t i = 0; i < new_id.size(); i++) new_id[i] = static_cast<intp>(i);
  Tree kept = tree;
  bool changed = false;
  if (params_.max_leaf_nodes >= 0) {
    const std::vector<std::uint8_t> chosen = BestFirst(tree);
    std::vector<std::uint8_t> make_leaf(chosen.size(), 0);
    for (size_t i = 0; i < chosen.size(); i++)
      if (tree.nodes[i].left_child != kTreeLeaf && !chosen[i]) make_leaf[i] = changed = true;
    if (changed) kept = CollapseTree(tree, make_leaf, &new_id);
  }
  if (params_.ccp_alpha != 0.0) {
    std::vector<intp> then;
    Tree pruned = PruneTree(kept, params_.ccp_alpha, &then);
    if (pruned.node_count() != kept.node_count()) {
      changed = true;
      for (intp& id : new_id) id = then[static_cast<size_t>(id)];
      kept = std::move(pruned);
    }
  }
  if (!changed) return tree;
  if (leaf_of != nullptr && !on_device)
    for (std::int32_t& leaf : *leaf_of) leaf = static_cast<std::int32_t>(new_id[static_cast<size_t>(leaf)]);
  if (session_tree != nullptr) {
    *session_tree = std::move(tree);
    for (size_t i = 0; i < new_id.size(); i++) {
      const size_t to = static_cast<size_t>(new_id[i]);
      if (kept.nodes[to].left_child != kTreeLeaf) continue;
      TreeNode& node = session_tree->nodes[i];
      node.left_child = node.right_child = kTreeLeaf;
      node.split_kind = kSplitLeaf;
      session_tree->hist_bin[i] = -1;
      session_tree->value[i] = kept.value[to];
    }
  }
  return kept;
}

// The nodes that best-first growth with max_leaf_nodes splits, among those whose
// gain is known: always the node with the largest gain among the children of the
// nodes split so far. Nodes that were not grown yet (the deepest ones) end their
// branch, which can only leave more of the budget to the others: during growth
// this marks every node that may still be needed, and at the end exactly the
// nodes best-first growth splits.
std::vector<std::uint8_t> HistBuilder::BestFirst(const Tree& tree) const {
  const size_t n = static_cast<size_t>(tree.node_count());
  std::vector<std::uint8_t> chosen(n, 0);
  auto gain = [&](intp id) { return static_cast<size_t>(id) < gain_.size() ? gain_[static_cast<size_t>(id)] : -kInf; };
  // the largest gain first; of equal gains the node made first
  using Entry = std::pair<double, intp>;
  auto later = [](const Entry& a, const Entry& b) { return a.first < b.first || (a.first == b.first && a.second > b.second); };
  std::priority_queue<Entry, std::vector<Entry>, decltype(later)> frontier(later);
  if (gain(0) > -kInf) frontier.push({gain(0), 0});
  intp budget = params_.max_leaf_nodes - 1;
  while (!frontier.empty() && budget > 0) {
    const intp id = frontier.top().second;
    frontier.pop();
    chosen[static_cast<size_t>(id)] = 1;
    budget--;
    const TreeNode& node = tree.nodes[static_cast<size_t>(id)];
    if (node.left_child == kTreeLeaf) continue;
    for (intp child : {node.left_child, node.right_child})
      if (gain(child) > -kInf) frontier.push({gain(child), child});
  }
  return chosen;
}

// ---- the CPU device -----------------------------------------------------------------

class CpuHistDevice;

class CpuHistSession final : public HistSession {
 public:
  CpuHistSession(const CpuHistDevice* device, int n_threads) : device_(device), n_threads_(n_threads) {}
  void Begin(const std::int64_t* qg, const std::int64_t* qw, const std::int32_t* node_of) override {
    qg_ = qg;
    qw_ = qw;
    node_of_ = node_of;
  }
  void BuildHistograms(const std::int32_t* slot_of_node, intp n_nodes, int n_slots, HistInts* out) override;
  void ApplySplits(const HistSplit*, intp) override {}  // the host's node array is shared

 private:
  const CpuHistDevice* device_;
  int n_threads_;
  const std::int64_t* qg_ = nullptr;
  const std::int64_t* qw_ = nullptr;
  const std::int32_t* node_of_ = nullptr;
  std::vector<std::uint32_t> rows_q_;
  std::vector<std::uint16_t> slot_q_;
  std::vector<std::int64_t> qg_q_, qw_q_;
};

class CpuHistDevice final : public HistDevice {
 public:
  explicit CpuHistDevice(const BinnedMatrix* binned) : binned_(binned) {}
  std::string name() const override { return "cpu"; }
  bool concurrent_sessions() const override { return true; }
  void SetBatch(std::uint64_t, const intp* rows, intp n_rows, const intp* cols, intp n_cols) override {
    rows_ = rows;
    n_rows_ = n_rows;
    cols_ = cols;
    n_cols_ = n_cols;
  }
  std::unique_ptr<HistSession> NewSession(int n_threads) override {
    return std::make_unique<CpuHistSession>(this, n_threads);
  }

  const BinnedMatrix* binned_;
  const intp* rows_ = nullptr;
  intp n_rows_ = 0;
  const intp* cols_ = nullptr;
  intp n_cols_ = 0;
};

void CpuHistSession::BuildHistograms(const std::int32_t* slot_of_node, intp, int, HistInts* out) {
  const CpuHistDevice& d = *device_;
  const intp n = d.n_rows_, n_cols = d.n_cols_;
  const bool weighted = qw_ != nullptr;
  // Compact the rows that take part, once for all features.
  rows_q_.clear();
  slot_q_.clear();
  qg_q_.clear();
  qw_q_.clear();
  for (intp i = 0; i < n; i++) {
    const std::int32_t slot = slot_of_node[node_of_[i]];
    if (slot < 0) continue;
    if (weighted && qw_[i] == 0) continue;
    rows_q_.push_back(static_cast<std::uint32_t>(d.rows_ == nullptr ? i : d.rows_[i]));
    slot_q_.push_back(static_cast<std::uint16_t>(slot));
    qg_q_.push_back(qg_[i]);
    if (weighted) qw_q_.push_back(qw_[i]);
  }
  const intp nq = static_cast<intp>(rows_q_.size());
  std::int64_t* hg = out->g.data();
  std::int64_t* hc = out->c.data();
  std::int64_t* hw = weighted ? out->w.data() : nullptr;
  ParallelTasks(n_cols, n_threads_, [&](intp j) {
    const std::uint8_t* col = d.binned_->cols[static_cast<size_t>(d.cols_[j])];
    const std::uint32_t* rq = rows_q_.data();
    const std::uint16_t* sq = slot_q_.data();
    const std::int64_t* g = qg_q_.data();
    const std::int64_t* w = qw_q_.data();
    for (intp q = 0; q < nq; q++) {
      const size_t o = (static_cast<size_t>(sq[q]) * static_cast<size_t>(n_cols) + static_cast<size_t>(j)) * kBinSlots + col[rq[q]];
      hg[o] += g[q];
      hc[o] += 1;
      if (weighted) hw[o] += w[q];
    }
  });
}

}  // namespace

std::unique_ptr<HistDevice> MakeCpuHistDevice(const BinnedMatrix* binned) {
  return std::make_unique<CpuHistDevice>(binned);
}

Tree BuildHistTree(const BinnedMatrix& binned, HistDevice* device, const intp* rows, intp n_rows,
                   const intp* cols, intp n_cols, const double* g, const double* w,
                   const HistTreeParams& params, int n_threads, std::vector<std::int32_t>* leaf_of,
                   Communicator* comm) {
  HistBuilder builder(binned, device, n_rows, cols, n_cols, g, w, params, n_threads, comm);
  return builder.Build(rows, leaf_of);
}

Tree BuildHistTreeOnDevice(const BinnedMatrix& binned, HistSession* session, intp n_rows, const intp* cols,
                           intp n_cols, const HistTreeParams& params, int n_threads, Communicator* comm,
                           Tree* session_tree) {
  HistBuilder builder(binned, session, n_rows, cols, n_cols, params, n_threads, comm);
  return builder.Build(nullptr, nullptr, session_tree);
}

}  // namespace ngb
