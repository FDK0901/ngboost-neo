#include "core/parallel.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <vector>

namespace ngb {

namespace {

struct Job {
  const std::function<void(intp)>* fn = nullptr;
  intp n = 0;
  std::atomic<intp> next{0};
  std::atomic<intp> done{0};
  std::mutex mu;
  std::condition_variable cv;
  std::exception_ptr error;
};

thread_local ThreadPool* tls_pool = nullptr;

}  // namespace

class ThreadPool {
 public:
  explicit ThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
    for (int i = 1; i < n_threads_; i++) workers_.emplace_back([this] { WorkerLoop(); });
  }
  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }
  int n_threads() const { return n_threads_; }

  void Run(intp n, const std::function<void(intp)>& fn) {
    auto job = std::make_shared<Job>();
    job->fn = &fn;
    job->n = n;
    {
      std::lock_guard<std::mutex> lock(mu_);
      jobs_.push_back(job);
    }
    cv_.notify_all();
    Work(job.get());  // the caller always works on its own job
    {
      std::unique_lock<std::mutex> lock(job->mu);
      job->cv.wait(lock, [&] { return job->done.load() >= job->n; });
    }
    {
      std::lock_guard<std::mutex> lock(mu_);
      for (auto it = jobs_.begin(); it != jobs_.end(); ++it) {
        if (it->get() == job.get()) {
          jobs_.erase(it);
          break;
        }
      }
    }
    if (job->error) std::rethrow_exception(job->error);
  }

 private:
  static void Work(Job* job) {
    while (true) {
      intp i = job->next.fetch_add(1);
      if (i >= job->n) break;
      try {
        (*job->fn)(i);
      } catch (...) {
        std::lock_guard<std::mutex> lock(job->mu);
        if (!job->error) job->error = std::current_exception();
      }
      if (job->done.fetch_add(1) + 1 >= job->n) {
        std::lock_guard<std::mutex> lock(job->mu);
        job->cv.notify_all();
      }
    }
  }

  void WorkerLoop() {
    tls_pool = this;
    while (true) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] {
          if (stop_) return true;
          for (auto& j : jobs_)
            if (j->next.load() < j->n) return true;
          return false;
        });
        if (stop_) return;
        for (auto& j : jobs_) {
          if (j->next.load() < j->n) {
            job = j;
            break;
          }
        }
      }
      if (job) Work(job.get());
    }
  }

  int n_threads_;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Job>> jobs_;
  bool stop_ = false;
};

ThreadPool* CurrentPool() { return tls_pool; }

int CurrentThreads() { return tls_pool == nullptr ? 1 : tls_pool->n_threads(); }

PoolScope::PoolScope(int n_threads) {
  if (tls_pool == nullptr && n_threads > 1) {
    owned_ = new ThreadPool(n_threads);
    tls_pool = owned_;
  }
}

PoolScope::~PoolScope() {
  if (owned_ != nullptr) {
    tls_pool = nullptr;
    delete owned_;
  }
}

namespace detail {

void RunTasks(intp n, const std::function<void(intp)>& fn) {
  ThreadPool* pool = tls_pool;
  if (pool == nullptr || n <= 1) {
    for (intp i = 0; i < n; i++) fn(i);
    return;
  }
  pool->Run(n, fn);
}

}  // namespace detail

}  // namespace ngb
