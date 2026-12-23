// Fork-join parallelism for the CPU backend.
//
// A PoolScope installs a thread pool for the calling thread; ParallelFor and
// ParallelTasks then share its workers, and may be nested (a task can start its
// own parallel loop: the caller always works on its own loop, so nothing
// deadlocks). Without a pool, or with n_threads <= 1, everything runs inline.
//
// Callers must make sure results do not depend on how work is split: element-
// wise loops, or one task per independent object. Reductions go through
// fixed-shape pairwise sums (numerics/reduce.h), so a fit never depends on the
// thread count.
#pragma once

#include <algorithm>
#include <functional>
#include <thread>

#include "ngb/config.h"

namespace ngb {

inline int HardwareThreads() {
  unsigned n = std::thread::hardware_concurrency();
  return n == 0 ? 1 : static_cast<int>(n);
}

class ThreadPool;

// The pool installed for this thread, or null.
ThreadPool* CurrentPool();
// Number of threads of the current pool (1 when there is none).
int CurrentThreads();

// Installs a pool with n_threads threads (the caller counts as one) for the
// lifetime of the scope. Nested scopes reuse the outer pool.
class PoolScope {
 public:
  explicit PoolScope(int n_threads);
  ~PoolScope();
  PoolScope(const PoolScope&) = delete;
  PoolScope& operator=(const PoolScope&) = delete;

 private:
  ThreadPool* owned_ = nullptr;
};

namespace detail {
// Runs fn(i) for i in [0, n) on the current pool; blocks until all are done and
// rethrows the first exception a task raised.
void RunTasks(intp n, const std::function<void(intp)>& fn);
}  // namespace detail

// Runs fn(begin, end) over contiguous chunks of [0, n). `min_chunk` keeps small
// loops serial; `n_threads` caps the number of chunks.
template <typename Fn>
void ParallelFor(intp n, int n_threads, intp min_chunk, Fn&& fn) {
  if (n <= 0) return;
  intp max_tasks = std::max<intp>(1, n / std::max<intp>(1, min_chunk));
  int limit = std::min(std::max(1, n_threads), CurrentThreads());
  intp tasks = std::min<intp>(limit, max_tasks);
  if (tasks <= 1) {
    fn(static_cast<intp>(0), n);
    return;
  }
  const intp chunk = n / tasks, rem = n % tasks;
  detail::RunTasks(tasks, [&](intp t) {
    intp begin = t * chunk + std::min<intp>(t, rem);
    intp end = begin + chunk + (t < rem ? 1 : 0);
    fn(begin, end);
  });
}

// Runs fn(i) for i in [0, n_tasks), each task possibly on its own thread.
template <typename Fn>
void ParallelTasks(intp n_tasks, int n_threads, Fn&& fn) {
  if (n_tasks <= 0) return;
  if (n_tasks == 1 || n_threads <= 1 || CurrentThreads() <= 1) {
    for (intp i = 0; i < n_tasks; i++) fn(i);
    return;
  }
  detail::RunTasks(n_tasks, [&](intp i) { fn(i); });
}

}  // namespace ngb
