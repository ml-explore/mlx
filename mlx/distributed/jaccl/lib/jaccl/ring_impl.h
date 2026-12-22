// Copyright © 2026 Apple Inc.

#pragma once

#include <span>

#include "jaccl/rdma.h"
#include "jaccl/threadpool.h"

constexpr int RING_MAX_CONNS = 4;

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

  // Copy the received chunk into the output. Used by the all gather passes.
  struct CopyOp {
    template <typename T>
    inline void operator()(const T* recv, const T*, T* out, int64_t n) const {
      std::copy(recv, recv + std::max<int64_t>(0, n), out);
    }
  };

  // Reduce the received chunk with this rank's own input for the chunk. When
  // in place (input aliases output) we use the fast two argument kernel;
  // otherwise the fused out of place kernel seeds the output from the input.
  template <typename ReduceOp, bool INPLACE>
  struct ReduceRecvOp {
    ReduceOp reduce_op;
    template <typename T>
    inline void operator()(const T* recv, const T* base, T* out, int64_t n)
        const {
      n = std::max<int64_t>(0, n);
      if constexpr (INPLACE) {
        reduce_op(recv, out, n);
      } else {
        reduce_op(base, recv, out, n);
      }
    }
  };

  template <int MAX_DIR, typename T, typename ReduceOp>
  void all_reduce(
      const T* in_ptr,
      T* out_ptr,
      int64_t size,
      int n_wires,
      ReduceOp reduce_op) {
    int64_t chunk_size = (size + size_ - 1) / size_;
    int64_t size_per_wire =
        (chunk_size + (MAX_DIR * n_wires) - 1) / (MAX_DIR * n_wires);

    // Split the reduce scatter + all gather across the available wires. Each
    // wire handles a contiguous slice of each chunk in every direction.
    dispatch_wires(pool_, n_wires, [&](int lw) {
      all_reduce_wire<MAX_DIR>(
          in_ptr,
          out_ptr,
          size,
          chunk_size,
          size_per_wire,
          n_wires,
          lw,
          reduce_op);
    });
  }

  // Perform the ring all reduce (reduce scatter followed by all gather) for a
  // single wire lw.
  //
  // Every chunk of chunk_size elements is divided into MAX_DIR directional
  // regions and each region is further split into n_wires contiguous slices of
  // size_per_wire elements. This function is responsible for slice lw in every
  // direction and only touches left_[lw] / right_[lw] and the buffers that
  // belong to wire lw, so several wires can run concurrently.
  template <int MAX_DIR, typename T, typename ReduceOp>
  void all_reduce_wire(
      const T* in_ptr,
      T* out_ptr,
      int64_t size,
      int64_t chunk_size,
      int64_t size_per_wire,
      int n_wires,
      int lw,
      ReduceOp reduce_op) {
    // This wire's slice within the chunk: [wire_offset, wire_end). Clamp to the
    // per wire end (not the whole region) so the last frame can't spill into
    // the next wire's slice when size_per_wire is not a multiple of N.
    int64_t wire_offset[MAX_DIR];
    int64_t wire_end[MAX_DIR];
    int64_t send_offset[MAX_DIR];
    int64_t recv_offset[MAX_DIR];
    for (int lr = 0; lr < MAX_DIR; lr++) {
      wire_offset[lr] = lr * n_wires * size_per_wire +
          static_cast<int64_t>(lw) * size_per_wire;
      int64_t region_end =
          std::min(chunk_size, (lr + 1) * n_wires * size_per_wire);
      wire_end[lr] = std::min(region_end, wire_offset[lr] + size_per_wire);
      send_offset[lr] = rank_ * chunk_size;
    }
    recv_offset[0] = ((rank_ + size_ - 1) % size_) * chunk_size;
    if constexpr (MAX_DIR == 2) {
      recv_offset[1] = ((rank_ + 1) % size_) * chunk_size;
    }

    // First reduce scatter, then all gather. The offsets carry over from the
    // reduce scatter into the all gather. Pick the in place vs out of place
    // reduction kernel once so the hot loop stays branch free.
    if (in_ptr == out_ptr) {
      ring_pass<MAX_DIR, T>(
          lw,
          size,
          chunk_size,
          size_ * chunk_size,
          size_per_wire,
          wire_offset,
          wire_end,
          send_offset,
          recv_offset,
          in_ptr,
          out_ptr,
          ReduceRecvOp<ReduceOp, true>{reduce_op});
    } else {
      ring_pass<MAX_DIR, T>(
          lw,
          size,
          chunk_size,
          size_ * chunk_size,
          size_per_wire,
          wire_offset,
          wire_end,
          send_offset,
          recv_offset,
          in_ptr,
          out_ptr,
          ReduceRecvOp<ReduceOp, false>{reduce_op});
    }
    ring_pass<MAX_DIR, T>(
        lw,
        size,
        chunk_size,
        size_ * chunk_size,
        size_per_wire,
        wire_offset,
        wire_end,
        send_offset,
        recv_offset,
        out_ptr,
        out_ptr,
        CopyOp{});
  }

  void
  all_gather(const char* in_ptr, char* out_ptr, int64_t n_bytes, int n_wires) {
    // Split the all gather across the available wires. Each wire handles a
    // contiguous slice of every rank's data in both directions, and overlaps
    // its local self-copy with idle RDMA poll spins.
    size_t n_bytes_per_wire = (n_bytes + (2 * n_wires) - 1) / (2 * n_wires);
    dispatch_wires(pool_, n_wires, [&](int lw) {
      all_gather_wire(
          in_ptr,
          out_ptr,
          n_bytes,
          static_cast<int64_t>(n_bytes_per_wire),
          n_wires,
          lw);
    });
  }

  // Perform the ring all gather for a single wire lw.
  //
  // The wire is responsible for the contiguous slice
  //   [lw * n_bytes_per_wire, (lw + 1) * n_bytes_per_wire)
  // of every rank's n_bytes region, sent in the left direction (lr == 0), and
  // the mirrored slice sent in the right direction (lr == 1).
  //
  // This function only ever touches left_[lw] / right_[lw] and the buffers that
  // belong to wire lw so several wires can run concurrently.
  void all_gather_wire(
      const char* in_ptr,
      char* out_ptr,
      int64_t n_bytes,
      int64_t n_bytes_per_wire,
      int n_wires,
      int lw) {
    // Each rank's region is divided into 2 directional halves, each split
    // into n_wires contiguous slices - mirroring all_reduce_wire. Without
    // the lr term both directions cover the same lower-half slice and the
    // upper half of every peer's region is never transferred.
    int64_t wire_offset[2];
    int64_t wire_end[2];
    for (int lr = 0; lr < 2; lr++) {
      wire_offset[lr] = lr * n_wires * n_bytes_per_wire +
          static_cast<int64_t>(lw) * n_bytes_per_wire;
      int64_t region_end =
          std::min(n_bytes, (lr + 1) * n_wires * n_bytes_per_wire);
      wire_end[lr] = std::min(region_end, wire_offset[lr] + n_bytes_per_wire);
    }
    int64_t send_offset[2] = {rank_ * n_bytes, rank_ * n_bytes};
    int64_t recv_offset[2] = {
        ((rank_ + size_ - 1) % size_) * n_bytes,
        ((rank_ + 1) % size_) * n_bytes};

    char* our_data = out_ptr + rank_ * n_bytes;
    int64_t copy_pos[2] = {wire_offset[0], wire_offset[1]};
    if (in_ptr == our_data) {
      copy_pos[0] = wire_end[0];
      copy_pos[1] = wire_end[1];
    }
    constexpr int64_t COPY_CHUNK = 64 * 1024;
    auto idle_copy = [&]() -> bool {
      for (int lr = 0; lr < 2; lr++) {
        if (copy_pos[lr] < wire_end[lr]) {
          int64_t len = std::min(COPY_CHUNK, wire_end[lr] - copy_pos[lr]);
          std::memcpy(our_data + copy_pos[lr], in_ptr + copy_pos[lr], len);
          copy_pos[lr] += len;
          return true;
        }
      }
      return false;
    };

    ring_pass<2, char>(
        lw,
        n_bytes * size_,
        n_bytes,
        n_bytes * size_,
        n_bytes_per_wire,
        wire_offset,
        wire_end,
        send_offset,
        recv_offset,
        in_ptr,
        out_ptr,
        CopyOp{},
        /*in_is_local=*/true,
        idle_copy);

    for (int lr = 0; lr < 2; lr++) {
      if (copy_pos[lr] < wire_end[lr]) {
        std::memcpy(
            our_data + copy_pos[lr],
            in_ptr + copy_pos[lr],
            wire_end[lr] - copy_pos[lr]);
      }
    }
  }

  // Standalone ring reduce scatter.
  //
  // The input holds size_ contiguous chunks of `chunk = size / size_` elements
  // (size is guaranteed divisible by size_ for a sum_scatter). Rank r produces
  // the full reduction of chunk r in out_ptr (chunk elements). Compared to the
  // reduce scatter phase embedded in the ring all_reduce this converges every
  // rank on its *own* chunk index so it can be exposed directly, and it writes
  // straight into the chunk sized output using it as the rolling accumulator.
  template <typename T, typename ReduceOp>
  void reduce_scatter(
      const T* in_ptr,
      T* out_ptr,
      int64_t size,
      int n_wires,
      ReduceOp reduce_op) {
    int64_t chunk = size / size_;
    // Two directional regions, each split across the wires.
    int64_t size_per_wire = (chunk + (2 * n_wires) - 1) / (2 * n_wires);

    dispatch_wires(pool_, n_wires, [&](int lw) {
      reduce_scatter_wire<T>(
          in_ptr, out_ptr, chunk, size_per_wire, n_wires, lw, reduce_op);
    });
  }

  // Perform the dual direction ring reduce scatter for a single wire lw.
  //
  // The output chunk is divided into 2 directional regions and each region is
  // split into n_wires contiguous slices of size_per_wire elements. Direction 0
  // flows left (send right / recv left), direction 1 flows right. Both
  // directions converge on chunk rank_, so together they fill the whole output
  // chunk. This wire owns slice lw of every region and only touches
  // left_[lw] / right_[lw].
  //
  // The rolling partial for each direction lives in the chunk sized output
  // itself: every step sends the partial produced by the previous step and the
  // recv writes the next partial into the same location. To avoid clobbering a
  // partial that is still being staged for sending, a recv slice is only
  // reduced into the output once the matching send slice has been staged (i.e.
  // recv_count[lr] < send_count[lr]).
  template <typename T, typename ReduceOp>
  void reduce_scatter_wire(
      const T* in_ptr,
      T* out_ptr,
      int64_t chunk,
      int64_t size_per_wire,
      int n_wires,
      int lw,
      ReduceOp reduce_op) {
    constexpr int MAX_DIR = 2;
    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE * 2 * MAX_DIR;

    auto [sz, buffer_bytes] =
        buffer_size_from_message(size_per_wire * sizeof(T));
    int64_t N = buffer_bytes / sizeof(T);
    int64_t total = static_cast<int64_t>(size_) * chunk;

    // This wire's slice within the chunk: [wire_offset, wire_end). Clamp to the
    // per wire end (not the whole region) so the last frame can't spill into
    // the next wire's slice when size_per_wire is not a multiple of N.
    int64_t wire_offset[MAX_DIR];
    int64_t wire_end[MAX_DIR];
    for (int lr = 0; lr < MAX_DIR; lr++) {
      wire_offset[lr] = lr * n_wires * size_per_wire +
          static_cast<int64_t>(lw) * size_per_wire;
      int64_t region_end = std::min(chunk, (lr + 1) * n_wires * size_per_wire);
      wire_end[lr] = std::min(region_end, wire_offset[lr] + size_per_wire);
    }

    // Input windows (count space, chunk aligned). Both directions converge on
    // chunk rank_ (verified: rank r finishes chunk r). Direction 0 flows left
    // and rotates backward; direction 1 flows right and rotates forward.
    int64_t in_send_offset[MAX_DIR];
    int64_t in_recv_offset[MAX_DIR];
    in_send_offset[0] = ((rank_ - 1 + size_) % size_) * chunk;
    in_recv_offset[0] = ((rank_ - 2 + 2 * size_) % size_) * chunk;
    in_send_offset[1] = ((rank_ + 1) % size_) * chunk;
    in_recv_offset[1] = ((rank_ + 2) % size_) * chunk;

    int64_t dir_steps[MAX_DIR];
    for (int lr = 0; lr < MAX_DIR; lr++) {
      int64_t len = std::max<int64_t>(0, wire_end[lr] - wire_offset[lr]);
      dir_steps[lr] = (len + N - 1) / N;
    }

    int in_flight = 0;
    int send_count[MAX_DIR] = {0};
    int recv_count[MAX_DIR] = {0};
    // Recv completions that arrived before their matching send slice was staged
    // are deferred until the send catches up so we never overwrite a partial
    // that is still being read for sending.
    int deferred_recv[MAX_DIR] = {0};

    // Apply as many deferred recv slices for direction lr as are now unblocked
    // by staged sends. Recv completions arrive in FIFO order per queue pair, so
    // recv slice recv_count[lr] lives in pipeline buffer recv_count[lr] %
    // PIPELINE.
    auto drain_deferred = [&](int lr) {
      while (deferred_recv[lr] > 0 && recv_count[lr] < send_count[lr]) {
        int slice = recv_count[lr];
        int b = slice % PIPELINE;
        int64_t offset = wire_offset[lr] + static_cast<int64_t>(slice) * N;
        int64_t n = std::min(N, wire_end[lr] - offset);
        reduce_op(
            recv_buffer(sz, b, lr, lw).template begin<T>(),
            in_ptr + in_recv_offset[lr] + offset,
            out_ptr + offset,
            std::max<int64_t>(0, n));
        recv_count[lr]++;
        deferred_recv[lr]--;
        int next_slice = recv_count[lr] + (PIPELINE - 1);
        if (next_slice < dir_steps[lr]) {
          int64_t next_off =
              wire_offset[lr] + static_cast<int64_t>(next_slice) * N;
          int64_t next_elems = std::min(N, wire_end[lr] - next_off);
          recv_from(sz, b, lr, lw, next_elems * sizeof(T));
          in_flight++;
        }
      }
    };

    for (int k = 0; k < size_ - 1; k++) {
      // Step 0 forwards this rank's own input; later steps forward the partial
      // accumulated in the output by the previous step.
      const T* send_base = (k == 0) ? in_ptr : out_ptr;
      // For step 0 the send window is in the input (count space); for later
      // steps the partial lives at wire_offset in the chunk sized output.
      int64_t send_base_offset[MAX_DIR];
      for (int lr = 0; lr < MAX_DIR; lr++) {
        send_base_offset[lr] = (k == 0) ? in_send_offset[lr] : 0;
      }

      // Prefill the pipeline
      for (int buff = 0; buff < PIPELINE; buff++) {
        for (int lr = 0; lr < MAX_DIR; lr++) {
          if (buff < dir_steps[lr]) {
            int64_t offset = wire_offset[lr] + static_cast<int64_t>(buff) * N;
            int64_t elems = std::min(N, wire_end[lr] - offset);
            recv_from(sz, buff, lr, lw, elems * sizeof(T));
            in_flight++;
          }
        }
        for (int lr = 0; lr < MAX_DIR; lr++) {
          if (send_count[lr] < dir_steps[lr]) {
            int64_t offset =
                wire_offset[lr] + static_cast<int64_t>(send_count[lr]) * N;
            int64_t elems = std::min(N, wire_end[lr] - offset);
            std::copy(
                send_base + send_base_offset[lr] + offset,
                send_base + send_base_offset[lr] + offset + elems,
                send_buffer(sz, buff, lr, lw).template begin<T>());
            send_count[lr]++;
            send_to(sz, buff, lr, lw, elems * sizeof(T));
            in_flight++;
          }
        }
      }

      // Main loop
      while (in_flight > 0) {
        ibv_wc wc[WC_NUM];
        int n = poll_wire(lw, WC_NUM, wc);
        for (int i = 0; i < n; i++) {
          int work_type = wc[i].wr_id >> 16;
          int buff = (wc[i].wr_id >> 8) & 0xff;
          int lr = wc[i].wr_id & 0xff;

          in_flight--;

          if (work_type == SEND_WR) {
            if (send_count[lr] < dir_steps[lr]) {
              int64_t offset =
                  wire_offset[lr] + static_cast<int64_t>(send_count[lr]) * N;
              int64_t elems = std::min(N, wire_end[lr] - offset);
              std::copy(
                  send_base + send_base_offset[lr] + offset,
                  send_base + send_base_offset[lr] + offset + elems,
                  send_buffer(sz, buff, lr, lw).template begin<T>());
              send_count[lr]++;
              send_to(sz, buff, lr, lw, elems * sizeof(T));
              in_flight++;
            }
            // A newly staged send may unblock deferred recvs.
            drain_deferred(lr);
          }

          else if (work_type == RECV_WR) {
            // Only reduce into the output once the matching send slice has been
            // staged; otherwise defer until send_count catches up.
            deferred_recv[lr]++;
            drain_deferred(lr);
          }
        }
      }

      // Advance the input windows around the ring for the next step and reset
      // the per step counters.
      in_send_offset[0] = (in_send_offset[0] + total - chunk) % total;
      in_recv_offset[0] = (in_recv_offset[0] + total - chunk) % total;
      in_send_offset[1] = (in_send_offset[1] + chunk) % total;
      in_recv_offset[1] = (in_recv_offset[1] + chunk) % total;
      for (int lr = 0; lr < MAX_DIR; lr++) {
        send_count[lr] = recv_count[lr] = 0;
        deferred_recv[lr] = 0;
      }
    }
  }

  // Run size_ - 1 pipelined ring steps for a single wire in every direction.
  //
  // At every step each direction sends its current slice to a neighbor and
  // receives the neighbor's slice, which recv_op either reduces or copies into
  // out_ptr. After each step the send and recv windows rotate around the ring
  // (direction 0 backward, direction 1 forward). This is the shared engine
  // behind both all reduce passes and all gather.
  //
  // The first step sends from in_ptr, later steps from out_ptr; this lets the
  // all reduce seed its output without an up front copy. Callers that stage
  // into out_ptr (both all gather paths) pass out_ptr for in_ptr. wire_offset
  // is this wire's element offset within a chunk, wire_end the end of its
  // slice. send_offset and recv_offset are the starting windows, updated in
  // place so callers can chain passes. stride is the elements a window moves
  // per step and total is the wrap around modulus.
  struct NoIdleOp {
    bool operator()() const {
      return false;
    }
  };

  template <
      int MAX_DIR,
      typename T,
      typename RecvOp,
      typename IdleOp = NoIdleOp>
  inline void ring_pass(
      int lw,
      int64_t size,
      int64_t stride,
      int64_t total,
      int64_t size_per_wire,
      const int64_t (&wire_offset)[MAX_DIR],
      const int64_t (&wire_end)[MAX_DIR],
      int64_t (&send_offset)[MAX_DIR],
      int64_t (&recv_offset)[MAX_DIR],
      const T* in_ptr,
      T* out_ptr,
      RecvOp recv_op,
      bool in_is_local = false,
      IdleOp idle_op = NoIdleOp{}) {
    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE * 2 * MAX_DIR;
    auto [sz, buffer_bytes] =
        buffer_size_from_message(size_per_wire * sizeof(T));
    int64_t N = buffer_bytes / sizeof(T);

    int in_flight = 0;
    int64_t send_limits[MAX_DIR];
    int64_t recv_limits[MAX_DIR];
    int64_t send_steps[MAX_DIR];
    int64_t recv_steps[MAX_DIR];
    int send_count[MAX_DIR] = {0};
    int recv_count[MAX_DIR] = {0};
    auto set_limits = [&]() {
      for (int lr = 0; lr < MAX_DIR; lr++) {
        send_limits[lr] = std::min(
            wire_end[lr], std::max<int64_t>(0, size - send_offset[lr]));
        recv_limits[lr] = std::min(
            wire_end[lr], std::max<int64_t>(0, size - recv_offset[lr]));
        send_steps[lr] =
            (std::max<int64_t>(0, send_limits[lr] - wire_offset[lr]) + N - 1) /
            N;
        recv_steps[lr] =
            (std::max<int64_t>(0, recv_limits[lr] - wire_offset[lr]) + N - 1) /
            N;
      }
    };
    set_limits();

    for (int k = 0; k < size_ - 1; k++) {
      // Step 0 sends this rank's own input; later steps send the accumulated
      // partial from out_ptr.
      const T* send_base = (k == 0) ? in_ptr : out_ptr;

      // Prefill the pipeline
      for (int buff = 0; buff < PIPELINE; buff++) {
        for (int lr = 0; lr < MAX_DIR; lr++) {
          if (buff < recv_steps[lr]) {
            int64_t offset = wire_offset[lr] + static_cast<int64_t>(buff) * N;
            int64_t elems = std::min(N, recv_limits[lr] - offset);
            recv_from(sz, buff, lr, lw, elems * sizeof(T));
            in_flight++;
          }
        }
        for (int lr = 0; lr < MAX_DIR; lr++) {
          if (send_count[lr] < send_steps[lr]) {
            int64_t offset =
                wire_offset[lr] + static_cast<int64_t>(send_count[lr]) * N;
            int64_t elems = std::min(N, send_limits[lr] - offset);
            const T* src = (k == 0 && in_is_local)
                ? (in_ptr + offset)
                : (send_base + send_offset[lr] + offset);
            std::copy(
                src,
                src + elems,
                send_buffer(sz, buff, lr, lw).template begin<T>());
            send_count[lr]++;
            send_to(sz, buff, lr, lw, elems * sizeof(T));
            in_flight++;
          }
        }
      }

      // Main loop
      //
      // Keep going until we have no longer data in flight.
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

          if (work_type == SEND_WR && send_count[lr] < send_steps[lr]) {
            int64_t offset =
                wire_offset[lr] + static_cast<int64_t>(send_count[lr]) * N;
            int64_t elems = std::min(N, send_limits[lr] - offset);
            const T* src = (k == 0 && in_is_local)
                ? (in_ptr + offset)
                : (send_base + send_offset[lr] + offset);
            std::copy(
                src,
                src + elems,
                send_buffer(sz, buff, lr, lw).template begin<T>());
            send_to(sz, buff, lr, lw, elems * sizeof(T));
            in_flight++;
            send_count[lr]++;
          }

          else if (work_type == RECV_WR) {
            int64_t offset =
                wire_offset[lr] + static_cast<int64_t>(recv_count[lr]) * N;
            // The base operand is this rank's own input for the chunk; the all
            // gather passes copy and ignore it.
            recv_op(
                recv_buffer(sz, buff, lr, lw).template begin<T>(),
                in_ptr + recv_offset[lr] + offset,
                out_ptr + recv_offset[lr] + offset,
                std::min(N, recv_limits[lr] - offset));
            recv_count[lr]++;
            int next_slice = recv_count[lr] + (PIPELINE - 1);
            if (next_slice < recv_steps[lr]) {
              int64_t next_off =
                  wire_offset[lr] + static_cast<int64_t>(next_slice) * N;
              int64_t next_elems = std::min(N, recv_limits[lr] - next_off);
              recv_from(sz, buff, lr, lw, next_elems * sizeof(T));
              in_flight++;
            }
          }
        }
      }

      // Rotate the windows around the ring for the next step.
      send_offset[0] = (send_offset[0] + total - stride) % total;
      recv_offset[0] = (recv_offset[0] + total - stride) % total;
      if constexpr (MAX_DIR == 2) {
        send_offset[1] = (send_offset[1] + stride) % total;
        recv_offset[1] = (recv_offset[1] + stride) % total;
      }
      set_limits();
      for (int lr = 0; lr < MAX_DIR; lr++) {
        send_count[lr] = recv_count[lr] = 0;
      }
    }
  }

  void send(const char* in_ptr, int64_t n_bytes, int dst, int n_wires) {
    int left = (rank_ + size_ - 1) % size_;

    // In the case that size_ == 2 then left == right so we bias send towards
    // left and recv towards right so that the selections will be correct for
    // the 2 node case.
    int dir = dst == left;

    int64_t bytes_per_wire = (n_bytes + n_wires - 1) / n_wires;

    // Split the send across the available wires. Each wire handles the
    // contiguous slice [lw * bytes_per_wire, (lw + 1) * bytes_per_wire).
    dispatch_wires(pool_, n_wires, [&](int lw) {
      send_wire(in_ptr, n_bytes, dir, bytes_per_wire, lw);
    });
  }

  // Perform a point-to-point send for a single wire lw.
  //
  // Only touches the connection and buffers of wire lw so several wires can run
  // concurrently.
  void send_wire(
      const char* in_ptr,
      int64_t n_bytes,
      int dir,
      int64_t bytes_per_wire,
      int lw) {
    auto& conns = dir ? left_ : right_;

    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE;

    auto [sz, N] = buffer_size_from_message(bytes_per_wire);

    int in_flight = 0;
    int64_t read_offset = std::min(lw * bytes_per_wire, n_bytes);
    int64_t limit = std::min((lw + 1) * bytes_per_wire, n_bytes);

    // Prefill the pipeline
    int buff = 0;
    while (read_offset < limit && buff < PIPELINE) {
      int64_t chunk_bytes = std::min(N, limit - read_offset);
      std::copy(
          in_ptr + read_offset,
          in_ptr + read_offset + chunk_bytes,
          send_buffer(sz, buff, dir, lw).begin<char>());
      send_to(sz, buff, dir, lw, chunk_bytes);

      buff++;
      read_offset += N;
      in_flight++;
    }

    // Main loop
    while (in_flight > 0) {
      // Poll the hardware for completions.
      //
      // If a send was completed and we have more data to send then go ahead
      // and send them.
      ibv_wc wc[WC_NUM];
      int n = conns[lw].poll(WC_NUM, wc);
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

  void recv(char* out_ptr, int64_t n_bytes, int src, int n_wires) {
    int right = (rank_ + 1) % size_;

    // In the case that size_ == 2 then left == right so we bias send towards
    // left and recv towards right so that the selections will be correct for
    // the 2 node case.
    int dir = src == right;

    int64_t bytes_per_wire = (n_bytes + n_wires - 1) / n_wires;

    // Split the recv across the available wires. Each wire handles the
    // contiguous slice [lw * bytes_per_wire, (lw + 1) * bytes_per_wire).
    dispatch_wires(pool_, n_wires, [&](int lw) {
      recv_wire(out_ptr, n_bytes, dir, bytes_per_wire, lw);
    });
  }

  // Perform a point-to-point recv for a single wire lw.
  //
  // Only touches the connection and buffers of wire lw so several wires can run
  // concurrently.
  void recv_wire(
      char* out_ptr,
      int64_t n_bytes,
      int dir,
      int64_t bytes_per_wire,
      int lw) {
    auto& conns = dir ? right_ : left_;

    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE;

    auto [sz, N] = buffer_size_from_message(bytes_per_wire);

    int in_flight = 0;
    int64_t write_offset = std::min(lw * bytes_per_wire, n_bytes);
    int64_t limit = std::min((lw + 1) * bytes_per_wire, n_bytes);

    // Prefill the pipeline
    int buff = 0;
    while (write_offset + N * buff < limit && buff < PIPELINE) {
      int64_t chunk_bytes = std::min(N, limit - (write_offset + N * buff));
      recv_from(sz, buff, dir, lw, chunk_bytes);

      buff++;
      in_flight++;
    }

    // Main loop
    while (in_flight > 0) {
      // Poll the hardware for completions.
      //
      // If a recv was completed copy it to the output and if we have more
      // data to fetch post another recv.
      ibv_wc wc[WC_NUM];
      int n = conns[lw].poll(WC_NUM, wc);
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

 private:
  void send_to(int sz, int buff, int left_right, int wire, size_t n_bytes) {
    auto& conns = left_right ? left_ : right_;
    conns[wire].post_send(
        send_buffer(sz, buff, left_right, wire),
        SEND_WR << 16 | buff << 8 | left_right,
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
        [sz * NUM_BUFFERS * n_conns_ * 2 + buff * n_conns_ * 2 +
         left_right * n_conns_ + wire];
  }

  // Poll the completion queues that belong to a single wire.
  //
  // A wire always uses both its left and right connections (direction 0 sends
  // right / receives left, direction 1 sends left / receives right) so both are
  // polled here. Restricting polling to a single wire's connections is what
  // allows several wires to run concurrently.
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
