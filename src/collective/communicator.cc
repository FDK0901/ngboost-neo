#include "collective/communicator.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#if defined(_WIN32)

namespace ngb {
std::unique_ptr<Communicator> ConnectToHub(const std::string&, int, int, int) {
  throw std::runtime_error("distributed training is not available on Windows");
}
struct Hub::Impl {};
Hub::Hub(int) { throw std::runtime_error("distributed training is not available on Windows"); }
Hub::~Hub() {}
std::string Hub::Join() { return ""; }
void Hub::Close() {}
}  // namespace ngb

#else

#include <future>

#include "collective/allgather.h"
#include "collective/allreduce.h"
#include "collective/broadcast.h"
#include "collective/comm.h"
#include "collective/tracker.h"

namespace ngb {

namespace {

namespace xc = xgboost::collective;
using xgboost::common::Span;

enum Op : std::int64_t { kSumI64 = 1, kSumF64 = 2, kMaxF64 = 3, kBroadcast = 4, kGather = 5 };

// Every call starts with one exchange of these between all workers. It shows
// whether they are in step, and it carries the whole call when the data is small.
struct Frame {
  std::int64_t op;
  std::int64_t bytes;
  std::uint8_t payload[112];
};

void Reduce(std::int64_t op, const void* in, void* inout, size_t n) {
  if (op == kSumI64) {
    auto* a = static_cast<std::uint64_t*>(inout);  // two's complement: wraps like int64
    auto* b = static_cast<const std::uint64_t*>(in);
    for (size_t i = 0; i < n; i++) a[i] += b[i];
    return;
  }
  auto* a = static_cast<double*>(inout);
  auto* b = static_cast<const double*>(in);
  if (op == kSumF64) {
    for (size_t i = 0; i < n; i++) a[i] += b[i];
  } else {
    for (size_t i = 0; i < n; i++) a[i] = (b[i] > a[i] || a[i] != a[i]) ? b[i] : a[i];
  }
}

class PeerCommunicator final : public Communicator {
 public:
  PeerCommunicator(const std::string& host, int port, int rank, int size) : rank_(rank), size_(size) {
    if (size <= 1) return;  // nobody to talk to
    // The tracker orders workers by task id, which makes the ring rank ours.
    char task[32];
    std::snprintf(task, sizeof(task), "%010d", rank);
    try {
      comm_ = std::make_shared<xc::RabitComm>(host, port, std::chrono::seconds{xc::DefaultTimeoutSec()},
                                              xc::DefaultRetry(), task, xgboost::StringView{""}, 0);
    } catch (const std::exception& e) {
      throw std::runtime_error(std::string("collective: cannot join the group of workers: ") + e.what());
    }
    if (comm_->Rank() != rank || comm_->World() != size) {
      comm_->Abandon();
      throw std::runtime_error("collective: a worker announced itself with an invalid rank");
    }
  }
  ~PeerCommunicator() override {
    if (!comm_) return;
    try {
      if (!failed_) failed_ = !comm_->Shutdown().OK();
    } catch (...) {
      failed_ = true;
    }
    if (failed_) {
      // tell the hub, which ends the session; the peers see the closed sockets
      comm_->ReportFailure();
      comm_->Abandon();
    }
  }
  int rank() const override { return rank_; }
  void Fail() override { failed_ = true; }
  int size() const override { return size_; }

  void SumI64(std::int64_t* data, size_t n) override { Combine(kSumI64, data, n); }
  void SumF64(double* data, size_t n) override { Combine(kSumF64, data, n); }
  void MaxF64(double* data, size_t n) override { Combine(kMaxF64, data, n); }

  void Broadcast(void* data, size_t bytes) override {
    if (size_ <= 1) return;
    Announce(kBroadcast, data, bytes);
    if (bytes == 0) return;
    if (bytes <= sizeof(Frame::payload)) {
      std::memcpy(data, frames_[0].payload, bytes);
      return;
    }
    Try([&] { return xc::cpu_impl::Broadcast(*comm_, Bytes(data, bytes), 0); });
  }

  std::vector<std::vector<std::uint8_t>> Gather(const void* data, size_t bytes) override {
    const auto* p = static_cast<const std::uint8_t*>(data);
    if (size_ <= 1) return {std::vector<std::uint8_t>(p, p + bytes)};
    Announce(kGather, data, bytes);
    // Equal segments of the largest size, so that empty shares need no special case.
    size_t seg = 1;
    for (const Frame& f : frames_) seg = std::max(seg, static_cast<size_t>(f.bytes));
    std::vector<std::uint8_t> all(seg * static_cast<size_t>(size_), 0);
    if (bytes > 0) std::memcpy(all.data() + seg * static_cast<size_t>(rank_), data, bytes);
    Try([&] { return xc::RingAllgather(*comm_, Bytes(all.data(), all.size())); });
    std::vector<std::vector<std::uint8_t>> out;
    if (rank_ != 0) return out;
    for (int r = 0; r < size_; r++) {
      const auto* b = all.data() + seg * static_cast<size_t>(r);
      out.emplace_back(b, b + frames_[static_cast<size_t>(r)].bytes);
    }
    return out;
  }

 private:
  static Span<std::int8_t> Bytes(void* data, size_t n) { return {static_cast<std::int8_t*>(data), n}; }

  template <class F>
  void Try(F&& f) {
    std::string why;
    try {
      xc::Result rc = f();
      if (rc.OK()) return;
      why = rc.Report();
    } catch (const std::exception& e) {
      why = e.what();
    }
    failed_ = true;
    throw std::runtime_error("collective: lost the connection to another worker (it may have failed): " + why);
  }

  void Announce(std::int64_t op, const void* data, size_t bytes) {
    frames_.assign(static_cast<size_t>(size_), Frame{});
    Frame& mine = frames_[static_cast<size_t>(rank_)];
    mine.op = op;
    mine.bytes = static_cast<std::int64_t>(bytes);
    if (bytes > 0 && bytes <= sizeof(mine.payload)) std::memcpy(mine.payload, data, bytes);
    Try([&] { return xc::RingAllgather(*comm_, Bytes(frames_.data(), frames_.size() * sizeof(Frame))); });
    for (const Frame& f : frames_) {
      if (f.op != frames_[0].op || (op != kGather && f.bytes != frames_[0].bytes)) {
        failed_ = true;
        throw std::runtime_error(
            "collective: workers are out of step (different data or settings on different workers)");
      }
    }
  }

  void Combine(std::int64_t op, void* data, size_t n) {
    if (size_ <= 1) return;
    const size_t bytes = n * 8;
    Announce(op, data, bytes);
    if (n == 0) return;
    if (bytes <= sizeof(Frame::payload)) {
      std::memcpy(data, frames_[0].payload, bytes);
      for (int r = 1; r < size_; r++) Reduce(op, frames_[static_cast<size_t>(r)].payload, data, n);
      return;
    }
    if (op == kSumI64) {
      Try([&] {
        return xc::Allreduce(*comm_, Span<std::int64_t>{static_cast<std::int64_t*>(data), n},
                             [](Span<std::int64_t const> in, Span<std::int64_t> out) {
                               Reduce(kSumI64, in.data(), out.data(), in.size());
                             });
      });
      return;
    }
    std::vector<double> all(n * static_cast<size_t>(size_));
    std::memcpy(all.data() + n * static_cast<size_t>(rank_), data, bytes);
    Try([&] { return xc::RingAllgather(*comm_, Bytes(all.data(), all.size() * 8)); });
    std::memcpy(data, all.data(), bytes);
    for (int r = 1; r < size_; r++) Reduce(op, all.data() + n * static_cast<size_t>(r), data, n);
  }

  int rank_, size_;
  bool failed_ = false;
  std::shared_ptr<xc::RabitComm> comm_;
  std::vector<Frame> frames_;
};

}  // namespace

std::unique_ptr<Communicator> ConnectToHub(const std::string& host, int port, int rank, int size) {
  return std::make_unique<PeerCommunicator>(host, port, rank, size);
}

struct Hub::Impl {
  std::unique_ptr<xc::RabitTracker> tracker;
  std::future<xc::Result> done;
  std::string error;
};

Hub::Hub(int n_workers, int port, int timeout_seconds) : impl_(new Impl), port_(port) {
  if (n_workers < 1) throw std::invalid_argument("a hub needs at least one worker");
  if (n_workers == 1) return;  // a single worker has no peers to find
  xgboost::Json config{xgboost::Object{}};
  config["host"] = xgboost::String{"0.0.0.0"};
  config["n_workers"] = xgboost::Integer{n_workers};
  config["port"] = xgboost::Integer{port};
  config["timeout"] = xgboost::Integer{timeout_seconds};  // for the workers to show up
  config["sortby"] = xgboost::Integer{static_cast<std::int64_t>(xc::Tracker::SortBy::kTask)};
  impl_->tracker = std::make_unique<xc::RabitTracker>(config);
  port_ = impl_->tracker->Port();
  impl_->done = impl_->tracker->Run();
}

Hub::~Hub() {
  Close();
  Join();
}

void Hub::Close() {
  if (impl_->tracker) impl_->tracker->Interrupt();
}

std::string Hub::Join() {
  if (impl_->done.valid()) {
    try {
      xc::Result rc = impl_->done.get();
      if (!rc.OK()) impl_->error = rc.Report();
    } catch (const std::exception& e) {
      impl_->error = e.what();
    }
  }
  return impl_->error;
}

}  // namespace ngb

#endif
