// Copyright © 2026 Apple Inc.

#pragma once

#include <atomic>
#include <cstring>
#include <span>

#include "jaccl/rdma.h"
#include "jaccl/threadpool.h"

constexpr int RING_MAX_CONNS = 4;
constexpr int RING_RECV_BUFFERS = 6;
constexpr size_t RING_PER_QP_MIN_BYTES = 2 * 1024 * 1024;
constexpr size_t RING_PER_QP_3W_MIN_BYTES = 8 * 1024 * 1024;

namespace jaccl {

class RingImpl {
 public:
  RingImpl(
      int rank,
      int size,
      std::vector<Connection>& left,
      std::vector<Connection>& right,
      std::vector<SharedBuffer>& send_buffers,
      std::vector<SharedBuffer>& recv_buffers,
      ThreadPool* pool = nullptr)
      : rank_(rank),
        size_(size),
        n_conns_(left.size()),
        left_(left),
        right_(right),
        send_buffers_(send_buffers),
        recv_buffers_(recv_buffers),
        pool_(pool) {}

  RingImpl(
      int rank,
      int size,
      Connection* left_begin,
      Connection* right_begin,
      size_t n_conns,
      std::vector<SharedBuffer>& send_buffers,
      std::vector<SharedBuffer>& recv_buffers,
      ThreadPool* pool = nullptr)
      : rank_(rank),
        size_(size),
        n_conns_(n_conns),
        left_(left_begin, n_conns),
        right_(right_begin, n_conns),
        send_buffers_(send_buffers),
        recv_buffers_(recv_buffers),
        pool_(pool) {}

  RingImpl() : rank_(0), size_(1), n_conns_(0), pool_(nullptr) {}

  template <int MAX_DIR, typename T, typename ReduceOp>
  void all_reduce(
      const T* in_ptr,
      T* out_ptr,
      int64_t size,
      int n_wires,
      ReduceOp reduce_op) {
    int64_t chunk_size = (size + size_ - 1) / size_;
    int64_t per_wire =
        (chunk_size + (MAX_DIR * n_wires) - 1) / (MAX_DIR * n_wires);
    int64_t send_offset[MAX_DIR];
    int64_t recv_offset[MAX_DIR];
    for (int lr = 0; lr < MAX_DIR; lr++) {
      send_offset[lr] = rank_ * chunk_size;
    }
    recv_offset[0] = ((rank_ + size_ - 1) % size_) * chunk_size;
    if constexpr (MAX_DIR == 2) {
      recv_offset[1] = ((rank_ + 1) % size_) * chunk_size;
      if (use_per_qp(n_wires, static_cast<size_t>(size) * sizeof(T))) {
        RingWireSync syncs[RING_MAX_CONNS];
        dispatch_wires(pool_, 2 * n_wires, [&](int tid) {
          int lw = tid / 2, side = tid % 2;
          int64_t wo[2], we[2];
          wire_bounds<2>(lw, n_wires, chunk_size, per_wire, wo, we);
          ring_stream_qp<T>(
              lw,
              side,
              syncs[lw],
              size,
              chunk_size,
              size_ * chunk_size,
              per_wire,
              wo,
              we,
              send_offset,
              recv_offset,
              in_ptr,
              out_ptr,
              size_ - 1,
              2 * (size_ - 1),
              reduce_op);
        });
        return;
      }
    }

    dispatch_wires(pool_, n_wires, [&](int lw) {
      int64_t wo[MAX_DIR], we[MAX_DIR];
      wire_bounds<MAX_DIR>(lw, n_wires, chunk_size, per_wire, wo, we);
      ring_stream<MAX_DIR, T>(
          lw,
          size,
          chunk_size,
          size_ * chunk_size,
          per_wire,
          wo,
          we,
          send_offset,
          recv_offset,
          in_ptr,
          out_ptr,
          size_ - 1,
          2 * (size_ - 1),
          reduce_op);
    });
  }

  void
  all_gather(const char* in_ptr, char* out_ptr, int64_t n_bytes, int n_wires) {
    int64_t per_wire = (n_bytes + (2 * n_wires) - 1) / (2 * n_wires);
    int64_t send_offset[2] = {rank_ * n_bytes, rank_ * n_bytes};
    int64_t recv_offset[2] = {
        ((rank_ + size_ - 1) % size_) * n_bytes,
        ((rank_ + 1) % size_) * n_bytes};
    char* our_data = out_ptr + rank_ * n_bytes;

    if (use_per_qp(n_wires, static_cast<size_t>(n_bytes) * size_)) {
      RingWireSync syncs[RING_MAX_CONNS];
      dispatch_wires(pool_, 2 * n_wires, [&](int tid) {
        int lw = tid / 2, side = tid % 2;
        int64_t wo[2], we[2];
        wire_bounds<2>(lw, n_wires, n_bytes, per_wire, wo, we);
        int64_t copy_pos = (in_ptr == our_data) ? we[side] : wo[side];
        auto idle_copy = [&]() {
          if (copy_pos < we[side]) {
            int64_t len = std::min<int64_t>(64 * 1024, we[side] - copy_pos);
            std::memcpy(our_data + copy_pos, in_ptr + copy_pos, len);
            copy_pos += len;
          }
        };
        ring_stream_qp<char>(
            lw,
            side,
            syncs[lw],
            n_bytes * size_,
            n_bytes,
            n_bytes * size_,
            per_wire,
            wo,
            we,
            send_offset,
            recv_offset,
            in_ptr,
            out_ptr,
            /*phase1_k=*/0,
            size_ - 1,
            NoReduceOp{},
            /*in_is_local=*/true,
            /*out_is_local=*/false,
            idle_copy);
        if (copy_pos < we[side]) {
          std::memcpy(
              our_data + copy_pos, in_ptr + copy_pos, we[side] - copy_pos);
        }
      });
      return;
    }

    dispatch_wires(pool_, n_wires, [&](int lw) {
      int64_t wo[2], we[2];
      wire_bounds<2>(lw, n_wires, n_bytes, per_wire, wo, we);
      int64_t copy_pos[2] = {wo[0], wo[1]};
      if (in_ptr == our_data) {
        copy_pos[0] = we[0];
        copy_pos[1] = we[1];
      }
      auto idle_copy = [&]() {
        for (int lr = 0; lr < 2; lr++) {
          if (copy_pos[lr] < we[lr]) {
            int64_t len = std::min<int64_t>(64 * 1024, we[lr] - copy_pos[lr]);
            std::memcpy(our_data + copy_pos[lr], in_ptr + copy_pos[lr], len);
            copy_pos[lr] += len;
            return;
          }
        }
      };
      ring_stream<2, char>(
          lw,
          n_bytes * size_,
          n_bytes,
          n_bytes * size_,
          per_wire,
          wo,
          we,
          send_offset,
          recv_offset,
          in_ptr,
          out_ptr,
          /*phase1_k=*/0,
          size_ - 1,
          NoReduceOp{},
          /*in_is_local=*/true,
          /*out_is_local=*/false,
          idle_copy);
      for (int lr = 0; lr < 2; lr++) {
        if (copy_pos[lr] < we[lr]) {
          std::memcpy(
              our_data + copy_pos[lr],
              in_ptr + copy_pos[lr],
              we[lr] - copy_pos[lr]);
        }
      }
    });
  }

  template <typename T, typename ReduceOp>
  void reduce_scatter(
      const T* in_ptr,
      T* out_ptr,
      int64_t size,
      int n_wires,
      ReduceOp reduce_op) {
    int64_t chunk = size / size_;
    int64_t per_wire = (chunk + (2 * n_wires) - 1) / (2 * n_wires);
    int64_t send_offset[2] = {
        ((rank_ - 1 + size_) % size_) * chunk, ((rank_ + 1) % size_) * chunk};
    int64_t recv_offset[2] = {
        ((rank_ - 2 + 2 * size_) % size_) * chunk,
        ((rank_ + 2) % size_) * chunk};

    if (use_per_qp(n_wires, static_cast<size_t>(size) * sizeof(T))) {
      RingWireSync syncs[RING_MAX_CONNS];
      dispatch_wires(pool_, 2 * n_wires, [&](int tid) {
        int lw = tid / 2, side = tid % 2;
        int64_t wo[2], we[2];
        wire_bounds<2>(lw, n_wires, chunk, per_wire, wo, we);
        ring_stream_qp<T>(
            lw,
            side,
            syncs[lw],
            size,
            chunk,
            static_cast<int64_t>(size_) * chunk,
            per_wire,
            wo,
            we,
            send_offset,
            recv_offset,
            in_ptr,
            out_ptr,
            size_ - 1,
            size_ - 1,
            reduce_op,
            /*in_is_local=*/false,
            /*out_is_local=*/true);
      });
      return;
    }

    dispatch_wires(pool_, n_wires, [&](int lw) {
      int64_t wo[2], we[2];
      wire_bounds<2>(lw, n_wires, chunk, per_wire, wo, we);
      ring_stream<2, T>(
          lw,
          size,
          chunk,
          static_cast<int64_t>(size_) * chunk,
          per_wire,
          wo,
          we,
          send_offset,
          recv_offset,
          in_ptr,
          out_ptr,
          size_ - 1,
          size_ - 1,
          reduce_op,
          /*in_is_local=*/false,
          /*out_is_local=*/true);
    });
  }

  void send(const char* in_ptr, int64_t n_bytes, int dst, int n_wires) {
    int left = (rank_ + size_ - 1) % size_;
    // When size_ == 2, left == right; bias send to left and recv to right.
    int dir = dst == left;
    int64_t bytes_per_wire = (n_bytes + n_wires - 1) / n_wires;
    dispatch_wires(pool_, n_wires, [&](int lw) {
      send_wire(in_ptr, n_bytes, dir, bytes_per_wire, lw);
    });
  }

  void recv(char* out_ptr, int64_t n_bytes, int src, int n_wires) {
    int right = (rank_ + 1) % size_;
    // When size_ == 2, left == right; bias send to left and recv to right.
    int dir = src == right;
    int64_t bytes_per_wire = (n_bytes + n_wires - 1) / n_wires;
    dispatch_wires(pool_, n_wires, [&](int lw) {
      recv_wire(out_ptr, n_bytes, dir, bytes_per_wire, lw);
    });
  }

 private:
  struct NoReduceOp {
    template <typename T>
    void operator()(const T*, T*, int64_t) const {}
    template <typename T>
    void operator()(const T*, const T*, T*, int64_t) const {}
  };

  struct NoIdleOp {
    void operator()() const {}
  };

  template <typename Item>
  struct alignas(64) SpscQueue {
    static constexpr int CAP = 8;
    Item buf[CAP];
    alignas(64) std::atomic<uint32_t> head{0};
    alignas(64) std::atomic<uint32_t> tail{0};

    void push(const Item& item) {
      uint32_t t = tail.load(std::memory_order_relaxed);
      buf[t & (CAP - 1)] = item;
      tail.store(t + 1, std::memory_order_release);
    }
    bool try_pop(Item& item) {
      uint32_t h = head.load(std::memory_order_relaxed);
      if (h == tail.load(std::memory_order_acquire)) {
        return false;
      }
      item = buf[h & (CAP - 1)];
      head.store(h + 1, std::memory_order_release);
      return true;
    }
  };

  struct alignas(64) RingWireSync {
    SpscQueue<int> fwd_q[2];
    SpscQueue<int> ret_q[2];
  };

  // Shared tiled ring cursor iterating (tile t, hop k, slice s).
  struct RingCursor {
    int lr{0};
    int total_k{0};
    int64_t wire_offset{0};
    int64_t wire_end{0};
    int64_t dir_steps{0};
    int64_t dir_tiles{0};
    int64_t N{0};
    int64_t size{0};
    int64_t stride{0};
    int64_t total{0};
    int64_t base{0};

    int64_t t{0};
    int k{0};
    int64_t s{0};
    int64_t off{0};
    int64_t lim{0};
    int64_t end_s{0};

    void init(
        int dir,
        int tk,
        int64_t wo,
        int64_t we,
        int64_t chunk_elems,
        int64_t sz,
        int64_t st,
        int64_t tot,
        int64_t b) {
      lr = dir;
      total_k = tk;
      wire_offset = wo;
      wire_end = we;
      N = chunk_elems;
      size = sz;
      stride = st;
      total = tot;
      base = b;
      int64_t len = std::max<int64_t>(0, we - wo);
      dir_steps = (len + N - 1) / N;
      dir_tiles = (dir_steps + 3) / 4;
      seek_valid();
    }

    bool done() const {
      return t >= dir_tiles;
    }

    int64_t elem_offset() const {
      return wire_offset + s * N;
    }

    int64_t elems() const {
      return std::min(N, lim - elem_offset());
    }

    void seek_valid() {
      while (t < dir_tiles) {
        int64_t shift = (static_cast<int64_t>(k) * stride) % total;
        off = lr == 0 ? (base + total - shift) % total : (base + shift) % total;
        int64_t s0 = (t * dir_steps) / dir_tiles;
        int64_t s1 = ((t + 1) * dir_steps) / dir_tiles;
        int64_t start_off = wire_offset + s0 * N;
        int64_t tile_end = std::min(wire_end, wire_offset + s1 * N);
        lim = std::min(tile_end, std::max<int64_t>(0, size - off));
        int64_t slices = (std::max<int64_t>(0, lim - start_off) + N - 1) / N;
        s = s0;
        end_s = s0 + slices;
        if (s < end_s) {
          return;
        }
        if (++k >= total_k) {
          k = 0;
          t++;
        }
      }
    }

    void advance() {
      if (++s < end_s) {
        return;
      }
      if (++k >= total_k) {
        k = 0;
        t++;
      }
      seek_valid();
    }
  };

  bool use_per_qp(int n_wires, size_t total_bytes) const {
    size_t min_bytes =
        n_wires >= 3 ? RING_PER_QP_3W_MIN_BYTES : RING_PER_QP_MIN_BYTES;
    return pool_ && pool_->size() >= static_cast<size_t>(2 * n_wires - 1) &&
        total_bytes >= min_bytes;
  }

  template <int MAX_DIR>
  static void wire_bounds(
      int lw,
      int n_wires,
      int64_t chunk,
      int64_t per_wire,
      int64_t (&offset)[MAX_DIR],
      int64_t (&end)[MAX_DIR]) {
    for (int lr = 0; lr < MAX_DIR; lr++) {
      offset[lr] =
          lr * n_wires * per_wire + static_cast<int64_t>(lw) * per_wire;
      int64_t region_end = std::min(chunk, (lr + 1) * n_wires * per_wire);
      end[lr] = std::min(region_end, offset[lr] + per_wire);
    }
  }

  // Process a completed recv slice in-place. Returns true if the buffer was
  // handed to push_fwd() for zero-copy forwarding on the next hop.
  template <typename T, typename ReduceOp, typename PushFwd>
  bool handle_recv_slice(
      int sz,
      int buff,
      int lr,
      int lw,
      const RingCursor& rd,
      const T* in_ptr,
      T* out_ptr,
      int phase1_k,
      int total_k,
      ReduceOp& reduce_op,
      bool out_is_local,
      PushFwd&& push_fwd) {
    int64_t offset = rd.elem_offset();
    int64_t elems = rd.elems();
    T* rbuf = recv_buffer(sz, buff, lr, lw).template begin<T>();
    T* dst = out_is_local ? (out_ptr + offset) : (out_ptr + rd.off + offset);
    const T* in_src = in_ptr + rd.off + offset;
    bool forward = rd.k < total_k - 1;
    if (rd.k < phase1_k) {
      if (!forward) {
        if (in_src == dst) {
          reduce_op(rbuf, dst, elems);
        } else {
          reduce_op(in_src, rbuf, dst, elems);
        }
      } else {
        reduce_op(in_src, rbuf, elems);
        push_fwd(buff);
        if (rd.k == phase1_k - 1) {
          std::copy(rbuf, rbuf + elems, dst);
        }
      }
    } else {
      if (forward) {
        push_fwd(buff);
      }
      std::copy(rbuf, rbuf + elems, dst);
    }
    return forward;
  }

  // Single-thread-per-wire cut-through engine for all_reduce, all_gather, and
  // reduce_scatter. Hop 0 sends from send_buffer; hops k >= 1 forward
  // recv_buffer zero-copy.
  template <
      int MAX_DIR,
      typename T,
      typename ReduceOp,
      typename IdleOp = NoIdleOp>
  inline void ring_stream(
      int lw,
      int64_t size,
      int64_t stride,
      int64_t total,
      int64_t per_wire,
      const int64_t (&wire_offset)[MAX_DIR],
      const int64_t (&wire_end)[MAX_DIR],
      const int64_t (&init_send_offset)[MAX_DIR],
      const int64_t (&init_recv_offset)[MAX_DIR],
      const T* in_ptr,
      T* out_ptr,
      int phase1_k,
      int total_k,
      ReduceOp reduce_op,
      bool in_is_local = false,
      bool out_is_local = false,
      IdleOp idle_op = NoIdleOp{}) {
    constexpr int SEND_PIPE = 2;
    constexpr int WC_NUM = (SEND_PIPE + RING_RECV_BUFFERS) * MAX_DIR;

    auto [sz, buffer_bytes] = buffer_size_from_message(per_wire * sizeof(T));
    int64_t N = buffer_bytes / sizeof(T);

    RingCursor send_cur[MAX_DIR], recv_post_cur[MAX_DIR],
        recv_done_cur[MAX_DIR];
    int free_send_buf[MAX_DIR][SEND_PIPE];
    int free_send_head[MAX_DIR] = {0}, free_send_cnt[MAX_DIR] = {0};
    int fwd_q[MAX_DIR][8];
    int fwd_head[MAX_DIR] = {0}, fwd_cnt[MAX_DIR] = {0};
    int fwd_in_flight[MAX_DIR] = {0};
    int64_t max_steps = 0;

    for (int lr = 0; lr < MAX_DIR; lr++) {
      send_cur[lr].init(
          lr,
          total_k,
          wire_offset[lr],
          wire_end[lr],
          N,
          size,
          stride,
          total,
          init_send_offset[lr]);
      recv_post_cur[lr].init(
          lr,
          total_k,
          wire_offset[lr],
          wire_end[lr],
          N,
          size,
          stride,
          total,
          init_recv_offset[lr]);
      recv_done_cur[lr] = recv_post_cur[lr];
      max_steps = std::max(max_steps, recv_post_cur[lr].dir_steps);
      for (int b = 0; b < SEND_PIPE; b++) {
        free_send_buf[lr][b] = b;
      }
      free_send_cnt[lr] = SEND_PIPE;
    }

    int recv_pipe = (max_steps <= 1) ? 2 : RING_RECV_BUFFERS;
    int in_flight = 0;

    auto repost_recv = [&](int lr, int b) {
      if (!recv_post_cur[lr].done()) {
        recv_from(sz, b, lr, lw, recv_post_cur[lr].elems() * sizeof(T));
        in_flight++;
        recv_post_cur[lr].advance();
      }
    };

    auto try_post_sends = [&](int lr) {
      auto& sc = send_cur[lr];
      while (!sc.done()) {
        int64_t offset = sc.elem_offset();
        int64_t elems = sc.elems();
        if (sc.k == 0) {
          if (free_send_cnt[lr] == 0) {
            break;
          }
          int sb = free_send_buf[lr][free_send_head[lr]];
          free_send_head[lr] = (free_send_head[lr] + 1) % SEND_PIPE;
          free_send_cnt[lr]--;
          const T* src =
              in_is_local ? (in_ptr + offset) : (in_ptr + sc.off + offset);
          std::copy(
              src,
              src + elems,
              send_buffer(sz, sb, lr, lw).template begin<T>());
          send_to(sz, sb, lr, lw, elems * sizeof(T));
          in_flight++;
        } else {
          if (fwd_in_flight[lr] >= SEND_PIPE || fwd_cnt[lr] == 0) {
            break;
          }
          int rb = fwd_q[lr][fwd_head[lr]];
          fwd_head[lr] = (fwd_head[lr] + 1) & 7;
          fwd_cnt[lr]--;
          forward_send_to(sz, rb, lr, lw, elems * sizeof(T));
          fwd_in_flight[lr]++;
          in_flight++;
        }
        sc.advance();
      }
    };

    for (int buff = 0; buff < recv_pipe; buff++) {
      for (int lr = 0; lr < MAX_DIR; lr++) {
        repost_recv(lr, buff);
      }
    }
    for (int lr = 0; lr < MAX_DIR; lr++) {
      try_post_sends(lr);
    }

    while (in_flight > 0) {
      ibv_wc wc[WC_NUM];
      int n = poll_wire(lw, WC_NUM, wc);
      if (n == 0) {
        idle_op();
        continue;
      }
      for (int i = 0; i < n; i++) {
        int work_type = wc[i].wr_id >> 16;
        int buff = (wc[i].wr_id >> 8) & 0xff;
        int lr = wc[i].wr_id & 0xff;
        in_flight--;

        if (work_type == SEND_WR) {
          if (buff & 0x80) {
            fwd_in_flight[lr]--;
            repost_recv(lr, buff & 0x7f);
          } else {
            free_send_buf[lr]
                         [(free_send_head[lr] + free_send_cnt[lr]) %
                          SEND_PIPE] = buff;
            free_send_cnt[lr]++;
          }
          try_post_sends(lr);
        } else if (work_type == RECV_WR) {
          bool forwarded = handle_recv_slice(
              sz,
              buff,
              lr,
              lw,
              recv_done_cur[lr],
              in_ptr,
              out_ptr,
              phase1_k,
              total_k,
              reduce_op,
              out_is_local,
              [&](int b) {
                fwd_q[lr][(fwd_head[lr] + fwd_cnt[lr]) & 7] = b;
                fwd_cnt[lr]++;
              });
          recv_done_cur[lr].advance();
          if (buffer_bytes <= FRAME_SIZE) {
            try_post_sends(lr);
            if (!forwarded) {
              repost_recv(lr, buff);
            }
          } else {
            if (!forwarded) {
              repost_recv(lr, buff);
            }
            try_post_sends(lr);
          }
        }
      }
    }
  }

  // Per-QP cut-through engine: side == 0 owns left_[lw] (recv dir 0, send
  // dir 1); side == 1 owns right_[lw] (recv dir 1, send dir 0).
  template <typename T, typename ReduceOp, typename IdleOp = NoIdleOp>
  inline void ring_stream_qp(
      int lw,
      int side,
      RingWireSync& sync,
      int64_t size,
      int64_t stride,
      int64_t total,
      int64_t per_wire,
      const int64_t (&wire_offset)[2],
      const int64_t (&wire_end)[2],
      const int64_t (&init_send_offset)[2],
      const int64_t (&init_recv_offset)[2],
      const T* in_ptr,
      T* out_ptr,
      int phase1_k,
      int total_k,
      ReduceOp reduce_op,
      bool in_is_local = false,
      bool out_is_local = false,
      IdleOp idle_op = NoIdleOp{}) {
    constexpr int SEND_PIPE = 2;
    constexpr int WC_NUM = SEND_PIPE + RING_RECV_BUFFERS;

    const int recv_dir = side;
    const int send_dir = 1 - side;
    Connection& conn = side ? right_[lw] : left_[lw];

    auto [sz, buffer_bytes] = buffer_size_from_message(per_wire * sizeof(T));
    int64_t N = buffer_bytes / sizeof(T);

    RingCursor send_cur, recv_post_cur;
    send_cur.init(
        send_dir,
        total_k,
        wire_offset[send_dir],
        wire_end[send_dir],
        N,
        size,
        stride,
        total,
        init_send_offset[send_dir]);
    recv_post_cur.init(
        recv_dir,
        total_k,
        wire_offset[recv_dir],
        wire_end[recv_dir],
        N,
        size,
        stride,
        total,
        init_recv_offset[recv_dir]);
    RingCursor recv_done_cur = recv_post_cur;

    int free_send_buf[SEND_PIPE] = {0, 1};
    int free_send_head = 0, free_send_cnt = SEND_PIPE;
    int fwd_in_flight = 0;
    int in_flight = 0;

    auto repost_recv = [&](int b) {
      if (!recv_post_cur.done()) {
        recv_from(sz, b, recv_dir, lw, recv_post_cur.elems() * sizeof(T));
        in_flight++;
        recv_post_cur.advance();
      }
    };

    auto drain_ret = [&]() {
      int b;
      while (sync.ret_q[recv_dir].try_pop(b)) {
        repost_recv(b);
      }
    };

    auto try_post_sends = [&]() {
      while (!send_cur.done()) {
        int64_t offset = send_cur.elem_offset();
        int64_t elems = send_cur.elems();
        if (send_cur.k == 0) {
          if (free_send_cnt == 0) {
            break;
          }
          int sb = free_send_buf[free_send_head];
          free_send_head = (free_send_head + 1) % SEND_PIPE;
          free_send_cnt--;
          const T* src = in_is_local ? (in_ptr + offset)
                                     : (in_ptr + send_cur.off + offset);
          std::copy(
              src,
              src + elems,
              send_buffer(sz, sb, send_dir, lw).template begin<T>());
          send_to(sz, sb, send_dir, lw, elems * sizeof(T));
          in_flight++;
        } else {
          int rb;
          if (fwd_in_flight >= SEND_PIPE || !sync.fwd_q[send_dir].try_pop(rb)) {
            break;
          }
          forward_send_to(sz, rb, send_dir, lw, elems * sizeof(T));
          fwd_in_flight++;
          in_flight++;
        }
        send_cur.advance();
      }
    };

    for (int buff = 0; buff < RING_RECV_BUFFERS && !recv_post_cur.done();
         buff++) {
      repost_recv(buff);
    }
    try_post_sends();

    while (in_flight > 0 || !send_cur.done() || !recv_done_cur.done()) {
      drain_ret();
      try_post_sends();
      if (in_flight == 0) {
        idle_op();
        continue;
      }
      ibv_wc wc[WC_NUM];
      int n = conn.poll(WC_NUM, wc);
      if (n == 0) {
        idle_op();
        continue;
      }
      for (int i = 0; i < n; i++) {
        int work_type = wc[i].wr_id >> 16;
        int buff = (wc[i].wr_id >> 8) & 0xff;
        in_flight--;
        if (work_type == SEND_WR) {
          if (buff & 0x80) {
            fwd_in_flight--;
            sync.ret_q[send_dir].push(buff & 0x7f);
          } else {
            free_send_buf[(free_send_head + free_send_cnt) % SEND_PIPE] = buff;
            free_send_cnt++;
          }
          try_post_sends();
        } else if (work_type == RECV_WR) {
          bool forwarded = handle_recv_slice(
              sz,
              buff,
              recv_dir,
              lw,
              recv_done_cur,
              in_ptr,
              out_ptr,
              phase1_k,
              total_k,
              reduce_op,
              out_is_local,
              [&](int b) { sync.fwd_q[recv_dir].push(b); });
          recv_done_cur.advance();
          if (!forwarded) {
            repost_recv(buff);
          }
        }
      }
    }
  }

  void send_wire(
      const char* in_ptr,
      int64_t n_bytes,
      int dir,
      int64_t bytes_per_wire,
      int lw) {
    auto& conns = dir ? left_ : right_;
    constexpr int PIPELINE = 2;
    auto [sz, N] = buffer_size_from_message(bytes_per_wire);

    int in_flight = 0;
    int64_t read_offset = std::min(lw * bytes_per_wire, n_bytes);
    int64_t limit = std::min((lw + 1) * bytes_per_wire, n_bytes);

    for (int buff = 0; read_offset < limit && buff < PIPELINE; buff++) {
      int64_t chunk_bytes = std::min(N, limit - read_offset);
      std::copy(
          in_ptr + read_offset,
          in_ptr + read_offset + chunk_bytes,
          send_buffer(sz, buff, dir, lw).begin<char>());
      send_to(sz, buff, dir, lw, chunk_bytes);
      read_offset += N;
      in_flight++;
    }

    while (in_flight > 0) {
      ibv_wc wc[PIPELINE];
      int n = conns[lw].poll(PIPELINE, wc);
      for (int i = 0; i < n; i++) {
        int buff = (wc[i].wr_id >> 8) & 0xff;
        in_flight--;
        if (read_offset < limit) {
          int64_t chunk_bytes = std::min(N, limit - read_offset);
          std::copy(
              in_ptr + read_offset,
              in_ptr + read_offset + chunk_bytes,
              send_buffer(sz, buff, dir, lw).begin<char>());
          send_to(sz, buff, dir, lw, chunk_bytes);
          read_offset += N;
          in_flight++;
        }
      }
    }
  }

  void recv_wire(
      char* out_ptr,
      int64_t n_bytes,
      int dir,
      int64_t bytes_per_wire,
      int lw) {
    auto& conns = dir ? right_ : left_;
    constexpr int PIPELINE = 2;
    auto [sz, N] = buffer_size_from_message(bytes_per_wire);

    int in_flight = 0;
    int64_t write_offset = std::min(lw * bytes_per_wire, n_bytes);
    int64_t limit = std::min((lw + 1) * bytes_per_wire, n_bytes);

    for (int buff = 0; write_offset + N * buff < limit && buff < PIPELINE;
         buff++) {
      recv_from(
          sz, buff, dir, lw, std::min(N, limit - (write_offset + N * buff)));
      in_flight++;
    }

    while (in_flight > 0) {
      ibv_wc wc[PIPELINE];
      int n = conns[lw].poll(PIPELINE, wc);
      for (int i = 0; i < n; i++) {
        int buff = (wc[i].wr_id >> 8) & 0xff;
        in_flight--;
        std::copy(
            recv_buffer(sz, buff, dir, lw).begin<char>(),
            recv_buffer(sz, buff, dir, lw).begin<char>() +
                std::max<int64_t>(
                    0, std::min<int64_t>(limit - write_offset, N)),
            out_ptr + write_offset);
        write_offset += N;
        int64_t next_off = write_offset + (PIPELINE - 1) * N;
        if (next_off < limit) {
          recv_from(sz, buff, dir, lw, std::min(N, limit - next_off));
          in_flight++;
        }
      }
    }
  }

  void send_to(int sz, int buff, int left_right, int wire, size_t n_bytes) {
    auto& conns = left_right ? left_ : right_;
    conns[wire].post_send(
        send_buffer(sz, buff, left_right, wire),
        SEND_WR << 16 | buff << 8 | left_right,
        n_bytes);
  }

  void
  forward_send_to(int sz, int rb, int left_right, int wire, size_t n_bytes) {
    auto& conns = left_right ? left_ : right_;
    conns[wire].post_send(
        recv_buffer(sz, rb, left_right, wire),
        SEND_WR << 16 | (0x80 | rb) << 8 | left_right,
        n_bytes);
  }

  void recv_from(int sz, int buff, int left_right, int wire, size_t n_bytes) {
    auto& conns = left_right ? right_ : left_;
    conns[wire].post_recv(
        recv_buffer(sz, buff, left_right, wire),
        RECV_WR << 16 | buff << 8 | left_right,
        n_bytes);
  }

  SharedBuffer& send_buffer(int sz, int buff, int left_right, int wire) {
    return send_buffers_
        [sz * NUM_BUFFERS * n_conns_ * 2 + buff * n_conns_ * 2 +
         left_right * n_conns_ + wire];
  }

  SharedBuffer& recv_buffer(int sz, int buff, int left_right, int wire) {
    return recv_buffers_
        [sz * RING_RECV_BUFFERS * n_conns_ * 2 + buff * n_conns_ * 2 +
         left_right * n_conns_ + wire];
  }

  int poll_wire(int wire, int num_completions, ibv_wc* work_completions) {
    return poll(
        std::span<Connection>(&left_[wire], 1),
        std::span<Connection>(&right_[wire], 1),
        num_completions,
        work_completions);
  }

  int rank_;
  int size_;
  int n_conns_;
  std::span<Connection> left_;
  std::span<Connection> right_;
  std::span<SharedBuffer> send_buffers_;
  std::span<SharedBuffer> recv_buffers_;
  ThreadPool* pool_;
};

} // namespace jaccl
