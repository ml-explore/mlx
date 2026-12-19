// Copyright © 2025 Apple Inc.

#include <dlfcn.h>
#include <unistd.h>
#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <system_error>

#include "jaccl/rdma.h"

#define LOAD_SYMBOL(symbol, variable)                               \
  {                                                                 \
    variable = (decltype(variable))dlsym(librdma_handle_, #symbol); \
    char* error = dlerror();                                        \
    if (error != nullptr) {                                         \
      std::cerr << IBV_TAG << " " << error << std::endl;            \
      librdma_handle_ = nullptr;                                    \
      return;                                                       \
    }                                                               \
  }

namespace {

void* page_aligned_alloc(size_t num_bytes) {
  static size_t page_size = sysconf(_SC_PAGESIZE);
  void* buf;
  if (posix_memalign(&buf, page_size, num_bytes)) {
    return nullptr;
  }
  return buf;
}

ibv_mtu normalize_mtu(int raw) {
  if (raw >= static_cast<int>(IBV_MTU_256) &&
      raw <= static_cast<int>(IBV_MTU_4096)) {
    return static_cast<ibv_mtu>(raw);
  }
  return IBV_MTU_1024;
}

int parse_env_mtu_override() {
  const char* env = std::getenv("JACCL_PATH_MTU");
  if (env == nullptr || env[0] == '\0') {
    return 0;
  }
  switch (std::atoi(env)) {
    case 256:
      return static_cast<int>(IBV_MTU_256);
    case 512:
      return static_cast<int>(IBV_MTU_512);
    case 1024:
      return static_cast<int>(IBV_MTU_1024);
    case 2048:
      return static_cast<int>(IBV_MTU_2048);
    case 4096:
      return static_cast<int>(IBV_MTU_4096);
    default:
      return 0;
  }
}

} // namespace

namespace jaccl {

IBVWrapper::IBVWrapper() {
  librdma_handle_ = dlopen("librdma.dylib", RTLD_NOW | RTLD_GLOBAL);
  if (librdma_handle_ == nullptr) {
    return;
  }

  LOAD_SYMBOL(ibv_get_device_list, get_device_list);
  LOAD_SYMBOL(ibv_get_device_name, get_device_name);
  LOAD_SYMBOL(ibv_open_device, open_device);
  LOAD_SYMBOL(ibv_free_device_list, free_device_list);
  LOAD_SYMBOL(ibv_close_device, close_device);

  LOAD_SYMBOL(ibv_alloc_pd, alloc_pd);
  LOAD_SYMBOL(ibv_create_qp, create_qp);
  LOAD_SYMBOL(ibv_create_cq, create_cq);
  LOAD_SYMBOL(ibv_destroy_cq, destroy_cq);
  LOAD_SYMBOL(ibv_destroy_qp, destroy_qp);
  LOAD_SYMBOL(ibv_dealloc_pd, dealloc_pd);

  LOAD_SYMBOL(ibv_query_port, query_port);
  LOAD_SYMBOL(ibv_query_gid, query_gid);
  LOAD_SYMBOL(ibv_query_qp, query_qp);
  LOAD_SYMBOL(ibv_modify_qp, modify_qp);
  LOAD_SYMBOL(ibv_reg_mr, reg_mr);
  LOAD_SYMBOL(ibv_dereg_mr, dereg_mr);

  // Not really symbols but leaving them here in case they become symbols in
  // the future.
  //
  // LOAD_SYMBOL(ibv_post_send, post_send);
  // LOAD_SYMBOL(ibv_post_recv, post_recv);
  // LOAD_SYMBOL(ibv_poll_cq, poll_cq);
}

IBVWrapper& ibv() {
  static IBVWrapper wrapper;
  return wrapper;
}

SharedBuffer::SharedBuffer(size_t num_bytes)
    : data_(page_aligned_alloc(num_bytes)), num_bytes_(num_bytes) {}

SharedBuffer::SharedBuffer(SharedBuffer&& b) : data_(nullptr), num_bytes_(0) {
  std::swap(data_, b.data_);
  std::swap(num_bytes_, b.num_bytes_);
  std::swap(memory_regions_, b.memory_regions_);
}

SharedBuffer::~SharedBuffer() {
  for (auto& [pd, mr] : memory_regions_) {
    ibv().dereg_mr(mr);
  }
  if (data_ != nullptr) {
    std::free(data_);
  }
}

void SharedBuffer::register_to_protection_domain(ibv_pd* protection_domain) {
  if (memory_regions_.find(protection_domain) != memory_regions_.end()) {
    throw std::runtime_error(
        "[jaccl] Buffer can be registered once per protection domain");
  }

  ibv_mr* mr = ibv().reg_mr(
      protection_domain,
      data_,
      num_bytes_,
      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
          IBV_ACCESS_REMOTE_WRITE);
  if (!mr) {
    throw std::runtime_error("[jaccl] Register memory region failed");
  }

  try {
    memory_regions_.emplace(protection_domain, mr);
  } catch (...) {
    ibv().dereg_mr(mr);
    throw;
  }
}

Connection::Connection(ibv_context* ctx_)
    : ctx(ctx_),
      protection_domain(nullptr),
      completion_queue(nullptr),
      queue_pair(nullptr),
      src{},
      negotiated_mtu(IBV_MTU_1024) {
  src.local_id = -1;
}

Connection::Connection(Connection&& c) : Connection(nullptr) {
  std::swap(ctx, c.ctx);
  std::swap(protection_domain, c.protection_domain);
  std::swap(completion_queue, c.completion_queue);
  std::swap(queue_pair, c.queue_pair);
  std::swap(src, c.src);
  std::swap(negotiated_mtu, c.negotiated_mtu);
  std::swap(failure_, c.failure_);
  std::swap(empty_polls_, c.empty_polls_);
  std::swap(stall_start_, c.stall_start_);
  std::swap(last_query_, c.last_query_);
}

void Connection::destroy_queues() {
  if (queue_pair != nullptr) {
    ibv().destroy_qp(queue_pair);
    queue_pair = nullptr;
  }
  if (completion_queue != nullptr) {
    ibv().destroy_cq(completion_queue);
    completion_queue = nullptr;
  }
}

Connection::~Connection() {
  destroy_queues();
  if (protection_domain != nullptr) {
    ibv().dealloc_pd(protection_domain);
  }
  if (ctx != nullptr) {
    ibv().close_device(ctx);
  }
}

void Connection::check_stalled() const {
  throw_if_failed();
  auto now = std::chrono::steady_clock::now();
  if (empty_polls_ == STALL_CHECK_POLLS) {
    stall_start_ = last_query_ = now;
  } else if (now - last_query_ >= STALL_QUERY_INTERVAL) {
    last_query_ = now;
    check_queue_pair();
  }
}

void Connection::check_stall_end() const {
  if (std::chrono::steady_clock::now() - stall_start_ >= STALL_WAKE_QUERY) {
    check_queue_pair();
  }
}

void Connection::check_queue_pair() const {
  ibv_qp_attr attr = {};
  ibv_qp_init_attr init_attr = {};
  if (ibv().query_qp(queue_pair, &attr, IBV_QP_STATE, &init_attr)) {
    return;
  }
  if (attr.qp_state == IBV_QPS_ERR || attr.qp_state == IBV_QPS_SQE) {
    fail("Queue pair is in error state");
  }
}

void Connection::allocate_protection_domain() {
  protection_domain = ibv().alloc_pd(ctx);
  if (protection_domain == nullptr) {
    throw std::runtime_error("[jaccl] Couldn't allocate protection domain");
  }
}

void Connection::create_completion_queue(int num_entries) {
  completion_queue = ibv().create_cq(ctx, num_entries, nullptr, nullptr, 0);
  if (completion_queue == nullptr) {
    throw std::runtime_error("[jaccl] Couldn't create completion queue");
  }
}

void Connection::create_queue_pair() {
  ibv_qp_init_attr init_attr;
  init_attr.qp_context = ctx;
  init_attr.qp_context = ctx;
  init_attr.send_cq = completion_queue;
  init_attr.recv_cq = completion_queue;
  init_attr.srq = nullptr;
  init_attr.cap.max_send_wr = MAX_SEND_WR;
  init_attr.cap.max_recv_wr = MAX_RECV_WR;
  init_attr.cap.max_send_sge = 1;
  init_attr.cap.max_recv_sge = 1;
  init_attr.cap.max_inline_data = 0;
  init_attr.qp_type = IBV_QPT_UC;
  init_attr.sq_sig_all = 0;

  queue_pair = ibv().create_qp(protection_domain, &init_attr);

  if (queue_pair == nullptr) {
    int err = errno;
    std::string error_message = std::generic_category().message(err);
    std::ostringstream msg;
    msg << "[jaccl] Creating the queue pair failed with '" << error_message
        << " (" << errno << ")'.";
    throw std::runtime_error(msg.str());
  }
}

const Destination& Connection::info() {
  if (queue_pair == nullptr || src.local_id >= 0) {
    return src;
  }

  ibv_port_attr port_attr = {};
  ibv().query_port(ctx, 1, &port_attr);
  ibv_gid gid = {};
  bool found_gid = false;
  for (int i = 0; i < port_attr.gid_tbl_len; i++) {
    ibv_gid tmp;
    if (ibv().query_gid(ctx, 1, i, &tmp) == 0) {
      if (*(uint64_t*)&tmp.raw[0] == 0 && *(uint16_t*)&tmp.raw[8] == 0 &&
          *(uint16_t*)&tmp.raw[10] == 0xffff) {
        gid = tmp;
        found_gid = true;
        break;
      }
    }
  }

  // Fail here rather than hand an unset GID to the queue pair.
  if (!found_gid) {
    std::ostringstream msg;
    msg << "[jaccl] No IPv4-mapped GID for this device. Thunderbolt RDMA ports "
        << "only publish one once the interface has an IPv4 address; assign a "
        << "link-local address to it, for example: ifconfig <interface> inet "
        << "169.254.0.1 netmask 255.255.0.0 alias";
    throw std::runtime_error(msg.str());
  }

  ibv_mtu port_mtu = normalize_mtu(static_cast<int>(port_attr.active_mtu));
  if (int override_mtu = parse_env_mtu_override(); override_mtu != 0) {
    port_mtu = static_cast<ibv_mtu>(override_mtu);
  }

  src.local_id = port_attr.lid;
  src.queue_pair_number = queue_pair->qp_num;
  src.packet_sequence_number = 7;
  src.active_mtu = static_cast<int>(port_mtu);
  src.global_identifier = gid;

  return src;
}

void Connection::queue_pair_reset() {
  ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_RESET;

  if (int status = ibv().modify_qp(queue_pair, &attr, IBV_QP_STATE);
      status != 0) {
    std::ostringstream msg;
    msg << "[jaccl] Changing queue pair to RESET failed with errno " << status;
    throw std::invalid_argument(msg.str());
  }
}

void Connection::queue_pair_init() {
  ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_INIT;
  attr.port_num = 1;
  attr.pkey_index = 0;
  attr.qp_access_flags =
      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;

  int mask =
      IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;

  if (int status = ibv().modify_qp(queue_pair, &attr, mask); status != 0) {
    std::ostringstream msg;
    msg << "[jaccl] Changing queue pair to INIT failed with errno " << status;
    throw std::invalid_argument(msg.str());
  }
}

ibv_mtu Connection::negotiated_target_mtu(const Destination& dst) const {
  ibv_mtu local_mtu = normalize_mtu(src.active_mtu);
  ibv_mtu remote_mtu = normalize_mtu(dst.active_mtu);
  return std::min(local_mtu, remote_mtu);
}

int Connection::queue_pair_rtr_try(const Destination& dst, ibv_mtu path_mtu) {
  ibv_qp_attr attr = {};
  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = path_mtu;
  attr.rq_psn = dst.packet_sequence_number;
  attr.dest_qp_num = dst.queue_pair_number;
  attr.ah_attr.dlid = dst.local_id;
  attr.ah_attr.sl = 0;
  attr.ah_attr.src_path_bits = 0;
  attr.ah_attr.port_num = 1;
  attr.ah_attr.is_global = 0;

  if (dst.global_identifier.global.interface_id) {
    attr.ah_attr.is_global = 1;
    attr.ah_attr.grh.hop_limit = 1;
    attr.ah_attr.grh.dgid = dst.global_identifier;
    attr.ah_attr.grh.sgid_index = 1;
  }

  int mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
      IBV_QP_RQ_PSN;

  int status = ibv().modify_qp(queue_pair, &attr, mask);
  if (status == 0) {
    negotiated_mtu = path_mtu;
  }
  return status;
}

void Connection::queue_pair_rtr_exact(
    const Destination& dst,
    ibv_mtu path_mtu) {
  int status = queue_pair_rtr_try(dst, path_mtu);
  if (status != 0) {
    std::ostringstream msg;
    msg << "[jaccl] Changing queue pair to RTR with path_mtu="
        << mtu_to_bytes(path_mtu) << " failed with errno " << status;
    throw std::invalid_argument(msg.str());
  }
}

void Connection::queue_pair_rtr(const Destination& dst) {
  queue_pair_rtr_exact(dst, negotiated_target_mtu(dst));
}

void Connection::queue_pair_rts() {
  ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_RTS;
  attr.sq_psn = src.packet_sequence_number;

  int mask = IBV_QP_STATE | IBV_QP_SQ_PSN;

  if (int status = ibv().modify_qp(queue_pair, &attr, mask); status != 0) {
    std::ostringstream msg;
    msg << "[jaccl] Changing queue pair to RTS failed with errno " << status;
    throw std::invalid_argument(msg.str());
  }
}

std::vector<Connection> create_connections(
    const std::vector<std::string>& device_names) {
  std::vector<Connection> connections;
  int num_devices = 0;
  ibv_device** devices = ibv().get_device_list(&num_devices);
  for (auto& name : device_names) {
    // Empty so add a nullptr context
    if (name.empty()) {
      connections.emplace_back(nullptr);
      continue;
    }

    // Search for the name and try to open the device
    bool found = false;
    for (int i = 0; i < num_devices; i++) {
      if (name == ibv().get_device_name(devices[i])) {
        auto ctx = ibv().open_device(devices[i]);
        if (ctx == nullptr) {
          std::ostringstream msg;
          msg << "[jaccl] Could not open device " << name;
          throw std::runtime_error(msg.str());
        }
        connections.emplace_back(ctx);
        found = true;
        break;
      }
    }

    // Returning a shorter vector than device_names would leave the callers,
    // which size themselves from device_names, indexing past its end.
    if (!found) {
      std::ostringstream msg;
      msg << "[jaccl] Could not find device " << name << " (" << num_devices
          << " available)";
      throw std::runtime_error(msg.str());
    }
  }
  ibv().free_device_list(devices);

  return connections;
}

TCPAllGather::TCPAllGather(int rank, int size, const char* addr)
    : rank_(rank), size_(size) {
  auto address = parse_address(addr);

  if (rank_ == 0) {
    TCPSocket server(IBV_TAG);
    server.listen(IBV_TAG, address);

    for (int i = 0; i < size - 1; i++) {
      sockets_.push_back(server.accept(IBV_TAG));
    }

    std::vector<int> ranks(size - 1);
    for (int i = 0; i < size - 1; i++) {
      sockets_[i].recv(
          IBV_TAG, reinterpret_cast<char*>(&ranks[i]), sizeof(int));
      ranks[i]--;
    }
    for (int i = 0; i < size - 1; i++) {
      while (i != ranks[i]) {
        std::swap(sockets_[i], sockets_[ranks[i]]);
        std::swap(ranks[i], ranks[ranks[i]]);
      }
    }
  } else {
    sockets_.push_back(
        TCPSocket::connect(
            IBV_TAG, address, 4, 1000, [](int attempt, int wait) {
              std::cerr << IBV_TAG << " Connection attempt " << attempt
                        << " waiting " << wait << " ms" << std::endl;
            }));
    sockets_[0].send(IBV_TAG, reinterpret_cast<char*>(&rank_), sizeof(int));
  }
}

void TCPAllGather::operator()(const char* src, char* dst, size_t n_bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (rank_ == 0) {
    std::copy(src, src + n_bytes, dst);
    for (int i = 1; i < size_; i++) {
      sockets_[i - 1].recv(IBV_TAG, dst + i * n_bytes, n_bytes);
    }
    for (int i = 1; i < size_; i++) {
      sockets_[i - 1].send(IBV_TAG, dst, size_ * n_bytes);
    }
  } else {
    sockets_[0].send(IBV_TAG, src, n_bytes);
    sockets_[0].recv(IBV_TAG, dst, size_ * n_bytes);
  }
}

SideChannel::SideChannel(int rank, int size, AllGatherFn agf)
    : rank_(rank), size_(size), all_gather_fn_(std::move(agf)) {}

SideChannel::SideChannel(SideChannel&& sc)
    : rank_(sc.rank_),
      size_(sc.size_),
      all_gather_fn_(std::move(sc.all_gather_fn_)) {
  sc.rank_ = -1;
  sc.size_ = -1;
}

} // namespace jaccl
