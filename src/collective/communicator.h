// Collective operations for distributed training (one worker process per
// device). Every worker runs the same program and makes the same sequence of
// calls; each call combines the workers' buffers and gives every worker the
// same result, bit for bit.
//
// The transport is XGBoost's collective layer (third_party/xgboost_collective):
// a tracker (see Hub) introduces the workers to each other, and data then moves
// between the workers directly, integer sums by ring allreduce and broadcasts
// down a binomial tree. Sums of integers are exact whatever the order. Doubles
// are gathered and added in rank order on every worker, so a result never
// depends on timing or on how the ring splits an array.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ngb {

class Communicator {
 public:
  virtual ~Communicator() = default;
  virtual int rank() const = 0;
  virtual int size() const = 0;
  // Element-wise over all workers; the result replaces `data` on every worker.
  virtual void SumI64(std::int64_t* data, size_t n) = 0;
  virtual void SumF64(double* data, size_t n) = 0;
  virtual void MaxF64(double* data, size_t n) = 0;
  // Every worker ends with rank 0's bytes: rank 0 decides, the others follow.
  virtual void Broadcast(void* data, size_t bytes) = 0;
  // Rank 0 receives every worker's buffer, in rank order; the others get none.
  virtual std::vector<std::vector<std::uint8_t>> Gather(const void* data, size_t bytes) = 0;
  // After an error on this worker: it will leave without the closing handshake,
  // so that the other workers and the hub see the session as failed.
  virtual void Fail() {}
};

// Joins worker `rank` of `size` to the group the hub introduces.
std::unique_ptr<Communicator> ConnectToHub(const std::string& host, int port, int rank, int size);

// The tracker of one training session: it assigns nothing and carries no
// training data, it only tells every worker how to reach its peers.
class Hub {
 public:
  // Listens on all interfaces, on `port` (0: a free one). Workers have
  // `timeout_seconds` to show up.
  explicit Hub(int n_workers, int port = 0, int timeout_seconds = 600);
  ~Hub();
  Hub(const Hub&) = delete;
  Hub& operator=(const Hub&) = delete;
  int port() const { return port_; }
  // Waits for the session to end. Returns "" or what went wrong.
  std::string Join();
  // Ends the session now (workers still waiting to be introduced see an error).
  void Close();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int port_ = 0;
};

}  // namespace ngb
