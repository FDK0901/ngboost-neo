#include "collective/communicator.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#if defined(_WIN32)

namespace ngb {
std::unique_ptr<Communicator> ConnectToHub(const std::string&, int, int, int) {
  throw std::runtime_error("distributed training is not available on Windows");
}
Hub::Hub(int n) : n_workers_(n) { throw std::runtime_error("distributed training is not available on Windows"); }
Hub::~Hub() {}
std::string Hub::Join() { return ""; }
void Hub::Close() {}
void Hub::Serve() {}
}  // namespace ngb

#else

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace ngb {

namespace {

enum Op : std::uint32_t { kSumI64 = 1, kSumF64 = 2, kMaxF64 = 3, kBroadcast = 4, kGather = 5, kError = 99 };

struct Header {
  std::uint32_t op;
  std::uint32_t rank;
  std::uint64_t bytes;
};

bool SendAll(int fd, const void* buf, size_t n) {
  const char* p = static_cast<const char*>(buf);
  while (n > 0) {
#if defined(MSG_NOSIGNAL)
    ssize_t k = ::send(fd, p, n, MSG_NOSIGNAL);
#else
    ssize_t k = ::send(fd, p, n, 0);
#endif
    if (k <= 0) return false;
    p += k;
    n -= static_cast<size_t>(k);
  }
  return true;
}

bool RecvAll(int fd, void* buf, size_t n) {
  char* p = static_cast<char*>(buf);
  while (n > 0) {
    ssize_t k = ::recv(fd, p, n, 0);
    if (k <= 0) return false;
    p += k;
    n -= static_cast<size_t>(k);
  }
  return true;
}

void Tune(int fd) {
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
}

class TcpCommunicator final : public Communicator {
 public:
  TcpCommunicator(const std::string& host, int port, int rank, int size) : rank_(rank), size_(size) {
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    const std::string service = std::to_string(port);
    if (::getaddrinfo(host.c_str(), service.c_str(), &hints, &res) != 0 || res == nullptr)
      throw std::runtime_error("collective: cannot resolve the hub address " + host);
    for (addrinfo* a = res; a != nullptr; a = a->ai_next) {
      fd_ = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
      if (fd_ < 0) continue;
      if (::connect(fd_, a->ai_addr, a->ai_addrlen) == 0) break;
      ::close(fd_);
      fd_ = -1;
    }
    ::freeaddrinfo(res);
    if (fd_ < 0) throw std::runtime_error("collective: cannot connect to the hub at " + host + ":" + service);
    Tune(fd_);
    Header hello{0, static_cast<std::uint32_t>(rank), static_cast<std::uint64_t>(size)};
    if (!SendAll(fd_, &hello, sizeof(hello))) throw std::runtime_error("collective: the hub closed the connection");
  }
  ~TcpCommunicator() override {
    if (fd_ >= 0) ::close(fd_);
  }
  int rank() const override { return rank_; }
  int size() const override { return size_; }

  void SumI64(std::int64_t* data, size_t n) override { Call(kSumI64, data, n * 8, data, n * 8); }
  void SumF64(double* data, size_t n) override { Call(kSumF64, data, n * 8, data, n * 8); }
  void MaxF64(double* data, size_t n) override { Call(kMaxF64, data, n * 8, data, n * 8); }
  void Broadcast(void* data, size_t bytes) override { Call(kBroadcast, data, bytes, data, bytes); }
  std::vector<std::vector<std::uint8_t>> Gather(const void* data, size_t bytes) override {
    std::vector<std::uint8_t> reply = Exchange(kGather, data, bytes);
    std::vector<std::vector<std::uint8_t>> out;
    size_t pos = 0;
    while (pos + 8 <= reply.size()) {
      std::uint64_t len;
      std::memcpy(&len, reply.data() + pos, 8);
      pos += 8;
      out.emplace_back(reply.begin() + static_cast<std::ptrdiff_t>(pos),
                       reply.begin() + static_cast<std::ptrdiff_t>(pos + len));
      pos += len;
    }
    return out;
  }

 private:
  std::vector<std::uint8_t> Exchange(std::uint32_t op, const void* in, size_t bytes) {
    Header h{op, static_cast<std::uint32_t>(rank_), bytes};
    if (!SendAll(fd_, &h, sizeof(h)) || (bytes > 0 && !SendAll(fd_, in, bytes)))
      throw std::runtime_error("collective: lost the connection to the hub (another worker may have failed)");
    Header r{};
    if (!RecvAll(fd_, &r, sizeof(r)))
      throw std::runtime_error("collective: lost the connection to the hub (another worker may have failed)");
    std::vector<std::uint8_t> reply(r.bytes);
    if (r.bytes > 0 && !RecvAll(fd_, reply.data(), r.bytes))
      throw std::runtime_error("collective: lost the connection to the hub");
    if (r.op == kError)
      throw std::runtime_error("collective: " + std::string(reply.begin(), reply.end()));
    return reply;
  }
  void Call(std::uint32_t op, const void* in, size_t bytes, void* out, size_t out_bytes) {
    std::vector<std::uint8_t> reply = Exchange(op, in, bytes);
    if (reply.size() != out_bytes) throw std::runtime_error("collective: reply of unexpected size");
    if (out_bytes > 0) std::memcpy(out, reply.data(), out_bytes);
  }
  int fd_ = -1;
  int rank_, size_;
};

}  // namespace

std::unique_ptr<Communicator> ConnectToHub(const std::string& host, int port, int rank, int size) {
  return std::make_unique<TcpCommunicator>(host, port, rank, size);
}

Hub::Hub(int n_workers) : n_workers_(n_workers) {
  if (n_workers < 1) throw std::invalid_argument("a hub needs at least one worker");
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) throw std::runtime_error("collective: cannot create a socket");
  int one = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  addr.sin_port = 0;
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::listen(listen_fd_, n_workers + 8) != 0) {
    ::close(listen_fd_);
    throw std::runtime_error("collective: cannot listen for workers");
  }
  socklen_t len = sizeof(addr);
  ::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len);
  port_ = ntohs(addr.sin_port);
  thread_ = std::thread([this] { Serve(); });
}

Hub::~Hub() {
  Close();
  if (thread_.joinable()) thread_.join();
  if (listen_fd_ >= 0) ::close(listen_fd_);
}

void Hub::Close() {
  stop_ = true;
  // Wake the serving thread if it is waiting on a worker.
  std::lock_guard<std::mutex> lock(mutex_);
  for (int fd : worker_fds_) ::shutdown(fd, SHUT_RDWR);
}

std::string Hub::Join() {
  if (thread_.joinable()) thread_.join();
  return error_;
}

void Hub::Serve() {
  std::vector<int> fds(static_cast<size_t>(n_workers_), -1);
  auto close_all = [&] {
    std::lock_guard<std::mutex> lock(mutex_);
    worker_fds_.clear();
    for (int& fd : fds) {
      if (fd >= 0) ::close(fd);
      fd = -1;
    }
  };
  auto fail = [&](const std::string& message) {
    error_ = message;
    Header h{kError, 0, message.size()};
    for (int fd : fds) {
      if (fd < 0) continue;
      if (SendAll(fd, &h, sizeof(h))) SendAll(fd, message.data(), message.size());
    }
    close_all();
  };

  for (int joined = 0; joined < n_workers_; joined++) {
    // Wait for the next worker, but give up when the session is closed or
    // when workers have not shown up for ten minutes.
    int fd = -1;
    for (int waited_ms = 0; waited_ms < 600000 && !stop_; waited_ms += 100) {
      pollfd p{listen_fd_, POLLIN, 0};
      if (::poll(&p, 1, 100) > 0) {
        fd = ::accept(listen_fd_, nullptr, nullptr);
        break;
      }
    }
    if (fd < 0) return fail(stop_ ? "the session was closed" : "not every worker connected to the hub");
    Tune(fd);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      worker_fds_.push_back(fd);
    }
    Header hello{};
    if (!RecvAll(fd, &hello, sizeof(hello)) || hello.rank >= static_cast<std::uint32_t>(n_workers_) ||
        hello.bytes != static_cast<std::uint64_t>(n_workers_) || fds[hello.rank] >= 0) {
      ::close(fd);
      return fail("a worker announced itself with an invalid rank");
    }
    fds[hello.rank] = fd;
  }

  std::vector<std::vector<std::uint8_t>> in(static_cast<size_t>(n_workers_));
  std::vector<Header> hs(static_cast<size_t>(n_workers_));
  while (true) {
    // One round: the same call from every worker.
    for (int r = 0; r < n_workers_; r++) {
      if (!RecvAll(fds[static_cast<size_t>(r)], &hs[static_cast<size_t>(r)], sizeof(Header))) {
        // A clean end is every worker closing between rounds, starting with rank 0.
        if (r == 0 && !stop_) {
          close_all();
          return;
        }
        if (stop_) return fail("the session was closed");
        return fail("worker " + std::to_string(r) + " left the computation");
      }
      in[static_cast<size_t>(r)].resize(hs[static_cast<size_t>(r)].bytes);
      if (hs[static_cast<size_t>(r)].bytes > 0 &&
          !RecvAll(fds[static_cast<size_t>(r)], in[static_cast<size_t>(r)].data(), hs[static_cast<size_t>(r)].bytes))
        return fail("worker " + std::to_string(r) + " left the computation");
    }
    const std::uint32_t op = hs[0].op;
    for (int r = 1; r < n_workers_; r++) {
      if (hs[static_cast<size_t>(r)].op != op ||
          (op != kGather && hs[static_cast<size_t>(r)].bytes != hs[0].bytes))
        return fail("workers are out of step (different data or settings on different workers)");
    }
    std::vector<std::uint8_t> out;
    bool only_root = false;
    if (op == kSumI64 || op == kSumF64 || op == kMaxF64) {
      const size_t n = hs[0].bytes / 8;
      out = in[0];
      for (int r = 1; r < n_workers_; r++) {
        if (op == kSumI64) {
          auto* a = reinterpret_cast<std::uint64_t*>(out.data());
          auto* b = reinterpret_cast<const std::uint64_t*>(in[static_cast<size_t>(r)].data());
          for (size_t i = 0; i < n; i++) a[i] += b[i];  // two's complement: wraps like int64
        } else {
          auto* a = reinterpret_cast<double*>(out.data());
          auto* b = reinterpret_cast<const double*>(in[static_cast<size_t>(r)].data());
          if (op == kSumF64) {
            for (size_t i = 0; i < n; i++) a[i] += b[i];
          } else {
            for (size_t i = 0; i < n; i++) a[i] = (b[i] > a[i] || a[i] != a[i]) ? b[i] : a[i];
          }
        }
      }
    } else if (op == kBroadcast) {
      out = in[0];
    } else if (op == kGather) {
      only_root = true;
      for (int r = 0; r < n_workers_; r++) {
        std::uint64_t len = in[static_cast<size_t>(r)].size();
        const auto* p = reinterpret_cast<const std::uint8_t*>(&len);
        out.insert(out.end(), p, p + 8);
        out.insert(out.end(), in[static_cast<size_t>(r)].begin(), in[static_cast<size_t>(r)].end());
      }
    } else {
      return fail("unknown collective operation");
    }
    for (int r = 0; r < n_workers_; r++) {
      const bool empty = only_root && r != 0;
      Header h{op, 0, empty ? 0 : out.size()};
      if (!SendAll(fds[static_cast<size_t>(r)], &h, sizeof(h)) ||
          (!empty && !out.empty() && !SendAll(fds[static_cast<size_t>(r)], out.data(), out.size())))
        return fail("worker " + std::to_string(r) + " left the computation");
    }
  }
}

}  // namespace ngb

#endif
