// Collective operations for distributed training (one worker process per
// device). Every worker runs the same program and makes the same sequence of
// calls; each call combines the workers' buffers and gives every worker the
// same result, bit for bit.
//
// The implementation is a star: every worker holds one TCP connection to a hub
// (run by the tracker, see Hub), which combines the buffers in rank order and
// sends the result back. Sums of integers are exact, and sums of doubles are
// taken in rank order, so a result never depends on message timing.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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
};

// Connects worker `rank` of `size` to the hub.
std::unique_ptr<Communicator> ConnectToHub(const std::string& host, int port, int rank, int size);

// Serves one training session for n_workers workers on a background thread.
class Hub {
 public:
  explicit Hub(int n_workers);  // listens on all interfaces, on a free port
  ~Hub();
  Hub(const Hub&) = delete;
  Hub& operator=(const Hub&) = delete;
  int port() const { return port_; }
  // Waits for the session to end. Returns "" or what went wrong.
  std::string Join();
  // Ends the session now (workers still connected see an error).
  void Close();

 private:
  void Serve();
  int n_workers_;
  int listen_fd_ = -1;
  int port_ = 0;
  std::thread thread_;
  std::string error_;
  std::atomic<bool> stop_{false};
  std::mutex mutex_;
  std::vector<int> worker_fds_;  // open connections, for Close()
};

}  // namespace ngb
