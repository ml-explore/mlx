// Copyright © 2026 Apple Inc.

#pragma once

#include <atomic>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include "jaccl/rdma.h"
#include "jaccl/reduction_ops.h"

constexpr int MESH_MAX_PEERS = 8;
constexpr int MESH_PIPELINE = 2;
constexpr int64_t MAX_BUFFER_SIZE = FRAME_SIZE * (1 << (BUFFER_SIZES - 1));
constexpr size_t MESH_MULTI_WIRE_MIN_BYTES = 256 * 1024;

namespace jaccl {

class MeshImpl {
 public:
  MeshImpl(
      int rank,
      int size,
      std::vector<Connection>& conns,
      std::vector<SharedBuffer>& buffers,
      std::vector<SharedBuffer>& scatter_buffers)
      : rank_(rank),
        size_(size),
        connections_(conns),
        buffers_(buffers),
        scatter_buffers_(scatter_buffers),
        staging_mem_(
            std::make_unique<char[]>(MESH_PIPELINE * MAX_BUFFER_SIZE)) {}

  MeshImpl() : rank_(0), size_(1) {}

  template <typename T, typename ReduceOp>
  void all_reduce(const T* in, T* out, int64_t size, ReduceOp reduce_op) {
    // Fully connected all reduce with deterministic reduction order.
    //
    // We copy rank 0's data to the output buffer and then we reduce every
    // subsequent rank in-place in the output.
    //
    // Our own data is copied to a staging buffer to ensure we can reduce it in
    // the output when needed.

    auto [sz, buffer_size] = buffer_size_from_message(size * sizeof(T));
    int64_t N = buffer_size / sizeof(T);
    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE * MESH_MAX_PEERS * 2;
    int64_t total = static_cast<int64_t>(size);
    int num_peers = size_ - 1;

    // A helper for convenient access to the staging buffer.
    auto local_staging = [&](int buff) -> T* {
      return reinterpret_cast<T*>(staging_mem_.get() + buff * MAX_BUFFER_SIZE);
    };

    // Counters to maintain the state of transfers
    int in_flight = 0;
    int64_t read_offset = 0;
    int completed_send_count[PIPELINE] = {0};
    int recv_end[MESH_MAX_PEERS] = {0};
    int reduce_chunk = 0;
    int reduce_rank = 0;

    // Only copy to local_staging when in aliases out and another rank writes
    // to out before our rank is reduced.
    const bool need_staging = (in == out && rank_ != 0);

    // Total number of chunks
    int64_t total_chunks = (total + N - 1) / N;

    // Prefill the pipeline
    int buff = 0;
    while (read_offset < total && buff < PIPELINE) {
      int64_t elems = std::min(N, total - read_offset);
      post_recv_all(sz, buff, elems * sizeof(T));

      // Copy the local data to send buffer (and staging buffer if needed)
      if (need_staging) {
        std::copy(
            in + read_offset, in + read_offset + elems, local_staging(buff));
      }
      std::copy(
          in + read_offset,
          in + read_offset + elems,
          send_buffer(sz, buff).begin<T>());
      recv_end[rank_]++;
      post_send_all(sz, buff, elems * sizeof(T));

      buff++;
      in_flight += 2 * num_peers;
      read_offset += N;
    }

    // Main loop
    while (reduce_chunk < total_chunks) {
      // Poll the hardware for completions.
      //
      // If a send was completed mark how many completions we have received
      // for that buffer. If we have sent the buffer to all peers we can
      // reuse the send buffer so copy the next chunk of data into it and
      // post the next send. local_staging is refilled later in the reduce
      // loop, since the chunk in it may still be needed for the own-rank
      // reduction step.
      //
      // If a receive is completed then advance the pointer of completed
      // receives.
      ibv_wc wc[WC_NUM];
      int n = poll(connections_, WC_NUM, wc);
      for (int i = 0; i < n; i++) {
        int work_type = wc[i].wr_id >> 16;
        int buff = (wc[i].wr_id >> 8) & 0xff;
        int rank = wc[i].wr_id & 0xff;

        in_flight--;

        if (work_type == SEND_WR && read_offset < total) {
          completed_send_count[buff]++;
          if (completed_send_count[buff] == num_peers) {
            int64_t elems = std::min(N, total - read_offset);
            std::copy(
                in + read_offset,
                in + read_offset + elems,
                send_buffer(sz, buff).begin<T>());
            post_send_all(sz, buff, elems * sizeof(T));

            completed_send_count[buff] = 0;
            in_flight += num_peers;
            read_offset += N;
          }
        }

        else if (work_type == RECV_WR) {
          recv_end[rank]++;
        }
      }

      // Process the received chunks in order.
      //
      // Rank 0 is always copied as is. Our rank is always read from the
      // staging area.
      while (reduce_chunk < total_chunks) {
        // w is our write location so break if it is ahead of the read location.
        int64_t w = static_cast<int64_t>(reduce_chunk) * N;
        if (w >= read_offset) {
          break;
        }
        // We want to reduce the 'reduce_chunk' chunk but it hasn't arrived
        // yet.
        if (recv_end[reduce_rank] <= reduce_chunk) {
          break;
        }
        int b = reduce_chunk % PIPELINE;
        int64_t elems = std::min(N, total - w);

        // Data is read from staging area (if needed) or directly from in
        if (reduce_rank == rank_) {
          const T* local_src = need_staging ? local_staging(b) : (in + w);
          if (reduce_rank == 0) {
            if (local_src != out + w) {
              std::copy_n(local_src, elems, out + w);
            }
          } else {
            reduce_op(local_src, out + w, elems);
          }

          // Refill local_staging(b) for the next own-rank chunk and bump
          // recv_end[rank_] to unblock its reduction.
          int64_t next_local_chunk =
              static_cast<int64_t>(reduce_chunk) + PIPELINE;
          if (next_local_chunk < total_chunks) {
            if (need_staging) {
              int64_t off = next_local_chunk * N;
              int64_t next_elems = std::min(N, total - off);
              std::copy(in + off, in + off + next_elems, local_staging(b));
            }
            recv_end[rank_]++;
          }
        }

        // Data is read from the recv buffers
        else {
          if (reduce_rank == 0) {
            std::copy_n(
                recv_buffer(sz, b, reduce_rank).begin<T>(), elems, out + w);
          } else {
            reduce_op(
                recv_buffer(sz, b, reduce_rank).begin<T>(), out + w, elems);
          }

          // Check if we need to post another receive
          int64_t next_chunk = static_cast<int64_t>(reduce_chunk) + PIPELINE;
          if (next_chunk < total_chunks) {
            int64_t next_elems = std::min(N, total - next_chunk * N);
            recv_from(sz, reduce_rank, b, next_elems * sizeof(T));
            in_flight++;
          }
        }

        // Means we processed that chunk so move to the next one
        reduce_rank++;
        if (reduce_rank >= size_) {
          reduce_rank = 0;
          reduce_chunk++;
        }
      }
    }

    // Drain remaining in-flight completions (outstanding sends).
    while (in_flight > 0) {
      ibv_wc wc[WC_NUM];
      int n = poll(connections_, WC_NUM, wc);
      in_flight -= n;
    }
  }

  void all_gather(
      const char* in_ptr,
      char* out_ptr,
      int64_t n_bytes,
      int64_t stride) {
    char* data = out_ptr;
    char* our_data = out_ptr + rank_ * stride;
    int64_t copy_offset = (in_ptr == our_data) ? n_bytes : 0;

    // Fully connected all gather
    auto [sz, N] = buffer_size_from_message(n_bytes);
    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE * MESH_MAX_PEERS * 2;
    int64_t total = static_cast<int64_t>(n_bytes);
    int num_peers = size_ - 1;

    // Counters to maintain the state of transfers
    int in_flight = 0;
    int64_t read_offset = 0;
    int completed_send_count[PIPELINE] = {0};
    int64_t write_offset[MESH_MAX_PEERS] = {0};

    // Prefill the pipeline (read directly from in_ptr so RDMA starts
    // immediately)
    int buff = 0;
    while (read_offset < total && buff < PIPELINE) {
      int64_t chunk_bytes = std::min(N, total - read_offset);
      post_recv_all(sz, buff, chunk_bytes);
      std::copy(
          in_ptr + read_offset,
          in_ptr + read_offset + chunk_bytes,
          send_buffer(sz, buff).begin<char>());
      post_send_all(sz, buff, chunk_bytes);

      buff++;
      in_flight += 2 * num_peers;
      read_offset += N;
    }

    // Main loop
    //
    // Keep going until we have no longer data in flight. Overlap local copy
    // with idle RDMA poll spins.
    constexpr int64_t COPY_CHUNK = 64 * 1024;
    while (in_flight > 0) {
      ibv_wc wc[WC_NUM];
      int n = poll(connections_, WC_NUM, wc);
      if (n == 0 && copy_offset < total) {
        int64_t len = std::min(COPY_CHUNK, total - copy_offset);
        std::memcpy(our_data + copy_offset, in_ptr + copy_offset, len);
        copy_offset += len;
        continue;
      }
      for (int i = 0; i < n; i++) {
        int work_type = wc[i].wr_id >> 16;
        int buff = (wc[i].wr_id >> 8) & 0xff;
        int rank = wc[i].wr_id & 0xff;

        in_flight--;

        // Send completed. If all sends completed then send the next chunk.
        if (work_type == SEND_WR && read_offset < total) {
          completed_send_count[buff]++;
          if (completed_send_count[buff] == num_peers) {
            int64_t chunk_bytes = std::min(N, total - read_offset);
            std::copy(
                in_ptr + read_offset,
                in_ptr + read_offset + chunk_bytes,
                send_buffer(sz, buff).begin<char>());
            post_send_all(sz, buff, chunk_bytes);

            completed_send_count[buff] = 0;
            in_flight += num_peers;
            read_offset += N;
          }
        }

        // Recv completed. If we have more chunks then post another recv.
        else if (work_type == RECV_WR) {
          std::copy(
              recv_buffer(sz, buff, rank).begin<char>(),
              recv_buffer(sz, buff, rank).begin<char>() +
                  std::min(N, total - write_offset[rank]),
              data + rank * stride + write_offset[rank]);
          write_offset[rank] += N;
          int64_t next_off = write_offset[rank] + N * (PIPELINE - 1);
          if (next_off < total) {
            recv_from(sz, rank, buff, std::min(N, total - next_off));
            in_flight++;
          }
        }
      }
    }

    if (copy_offset < total) {
      std::memcpy(
          our_data + copy_offset, in_ptr + copy_offset, total - copy_offset);
    }
  }

  template <typename T, typename ReduceOp>
  void sum_scatter(
      const T* in,
      T* out,
      int64_t count,
      int64_t stride,
      ReduceOp reduce_op) {
    // Fully connected reduce scatter.
    //
    // The input holds size_ chunks of `count` elements each, `stride` elements
    // apart. Every rank keeps chunk rank_ and needs the elementwise reduction
    // of that chunk across all ranks. To that end each rank p sends its chunk j
    // to rank j and receives every peer's chunk rank_. The output is seeded
    // with this rank's own chunk rank_ and every received chunk is reduced
    // into it.
    //
    // Unlike all_reduce/all_gather each peer receives a *different* chunk, so
    // we use the dedicated scatter buffers: per (sz, buff) tile there are size_
    // send slots (slot p -> peer p) and size_ recv slots (slot p <- peer p).

    const T* our_chunk = in + static_cast<int64_t>(rank_) * stride;

    auto [sz, buffer_size] = buffer_size_from_message(count * sizeof(T));
    int64_t N = buffer_size / sizeof(T);
    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE * MESH_MAX_PEERS * 2;
    int64_t total = static_cast<int64_t>(count);
    int num_peers = size_ - 1;

    if (num_peers == 0) {
      if (our_chunk != out) {
        std::copy_n(our_chunk, total, out);
      }
      return;
    }

    // Counters to maintain the state of transfers (independent send pacing per
    // peer, fused deterministic reduction in fixed 0..size_-1 rank order).
    int64_t total_chunks = (total + N - 1) / N;
    int in_flight = 0;
    int64_t send_offset[MESH_MAX_PEERS] = {0};
    int64_t recv_end[MESH_MAX_PEERS] = {0};
    int64_t reduce_chunk = 0;

    // Prefill the pipeline
    int buff = 0;
    int64_t prefill_offset = 0;
    while (prefill_offset < total && buff < PIPELINE) {
      int64_t elems = std::min(N, total - prefill_offset);
      scatter_post_recv_all(sz, buff, elems * sizeof(T));
      for (int p = 0; p < size_; p++) {
        if (p == rank_) {
          continue;
        }
        const T* src = in + static_cast<int64_t>(p) * stride + prefill_offset;
        std::copy(
            src, src + elems, scatter_send_buffer(sz, buff, p).begin<T>());
        send_offset[p] = prefill_offset + N;
      }
      scatter_post_send_all(sz, buff, elems * sizeof(T));

      buff++;
      in_flight += 2 * num_peers;
      prefill_offset += N;
    }

    // Main loop: keep going until all chunks are reduced and all WRs drained.
    while (reduce_chunk < total_chunks || in_flight > 0) {
      if (in_flight > 0) {
        ibv_wc wc[WC_NUM];
        int n = poll(connections_, WC_NUM, wc);
        for (int i = 0; i < n; i++) {
          int work_type = wc[i].wr_id >> 16;
          int b = (wc[i].wr_id >> 8) & 0xff;
          int peer = wc[i].wr_id & 0xff;

          in_flight--;

          // Send completed for `peer`. Refill that peer's send buffer
          // immediately without waiting on other peers.
          if (work_type == SEND_WR && send_offset[peer] < total) {
            int64_t off = send_offset[peer];
            int64_t elems = std::min(N, total - off);
            const T* src = in + static_cast<int64_t>(peer) * stride + off;
            std::copy(
                src, src + elems, scatter_send_buffer(sz, b, peer).begin<T>());
            scatter_send_to(sz, peer, b, elems * sizeof(T));
            send_offset[peer] = off + N;
            in_flight++;
          } else if (work_type == RECV_WR) {
            recv_end[peer]++;
          }
        }
      }

      // Fused deterministic K-way reduction in fixed 0..size_-1 rank order.
      while (reduce_chunk < total_chunks) {
        bool ready = true;
        for (int p = 0; p < size_; p++) {
          if (p != rank_ && recv_end[p] <= reduce_chunk) {
            ready = false;
            break;
          }
        }
        if (!ready) {
          break;
        }

        int b = static_cast<int>(reduce_chunk % PIPELINE);
        int64_t w = reduce_chunk * N;
        int64_t elems = std::min(N, total - w);
        const T* ptrs[MESH_MAX_PEERS];
        for (int p = 0; p < size_; p++) {
          ptrs[p] = (p == rank_) ? (our_chunk + w)
                                 : scatter_recv_buffer(sz, b, p).begin<T>();
        }
        reduce_n(reduce_op, ptrs, size_, out + w, elems);

        int64_t next_chunk = reduce_chunk + PIPELINE;
        if (next_chunk < total_chunks) {
          int64_t next_elems = std::min(N, total - next_chunk * N);
          scatter_post_recv_all(sz, b, next_elems * sizeof(T));
          in_flight += num_peers;
        }
        reduce_chunk++;
      }
    }
  }

  // Lock-free per-chunk synchronization for deterministic multi-threaded
  // per-peer sum_scatter. Each peer thread owns reducing chunks where
  // (rc % num_peers == my_pidx) once all peers have arrived, spreading
  // fused deterministic K-way reductions evenly across all peer CPU cores.
  struct ScatterReduceSync {
    static constexpr int64_t INLINE_CAP = 512;
    std::atomic<uint8_t> inline_arrived[INLINE_CAP];
    std::atomic<uint8_t> inline_done[INLINE_CAP];
    std::unique_ptr<std::atomic<uint8_t>[]> heap_arrived;
    std::unique_ptr<std::atomic<uint8_t>[]> heap_done;
    std::atomic<uint8_t>* arrived{nullptr};
    std::atomic<uint8_t>* done{nullptr};
    std::atomic<int> phase_done{0};

    void init(size_t n_bytes, size_t elem_size) {
      auto [sz, buffer_size] = peer_buffer_size(n_bytes);
      int64_t N = buffer_size / static_cast<int64_t>(elem_size);
      int64_t total = static_cast<int64_t>(n_bytes / elem_size);
      int64_t total_chunks = (total + N - 1) / N;
      if (total_chunks <= INLINE_CAP) {
        arrived = inline_arrived;
        done = inline_done;
      } else {
        heap_arrived = std::make_unique<std::atomic<uint8_t>[]>(total_chunks);
        heap_done = std::make_unique<std::atomic<uint8_t>[]>(total_chunks);
        arrived = heap_arrived.get();
        done = heap_done.get();
      }
      for (int64_t i = 0; i < total_chunks; i++) {
        arrived[i].store(0, std::memory_order_relaxed);
        done[i].store(0, std::memory_order_relaxed);
      }
      phase_done.store(0, std::memory_order_relaxed);
    }
  };

  struct AgPrepost {
    char* peer_data{nullptr};
    int64_t total{0};
    int64_t N_bytes{0};
    int64_t recv_post_off{0};
    int64_t write_off{0};
    int in_flight_recvs{0};
  };

  // Cap peer-path chunk size at 128 KB (256 KB for >= 16 MB slices) so startup
  // copy and final recv drain stay small on multi-cable meshes.
  static std::pair<int, int64_t> peer_buffer_size(size_t n_bytes) {
    auto [sz, N] = buffer_size_from_message(n_bytes);
    int max_sz = n_bytes >= 16 * 1024 * 1024 ? 6 : 5;
    if (sz > max_sz) {
      sz = max_sz;
      N = FRAME_SIZE * (1LL << sz);
    }
    return {sz, N};
  }

  // Return one of the 4 already-registered per-peer recv buffers (b in 0..3).
  SharedBuffer& peer_recv_buffer(int sz, int b, int peer) {
    return (b < 2) ? recv_buffer(sz, b, peer)
                   : scatter_recv_buffer(sz, b - 2, peer);
  }

  void peer_recv_from(int sz, int peer, int b, size_t n_bytes, int tag = 0) {
    connections_[peer].post_recv(
        peer_recv_buffer(sz, b, peer),
        RECV_WR << 16 | (tag | b) << 8 | peer,
        n_bytes);
  }

  void post_ag_recv(int sz, int peer, int b, AgPrepost& ag, int tag = 0) {
    if (ag.recv_post_off < ag.total) {
      int64_t nb = std::min(ag.N_bytes, ag.total - ag.recv_post_off);
      peer_recv_from(sz, peer, b, nb, tag);
      ag.recv_post_off += ag.N_bytes;
      ag.in_flight_recvs++;
    }
  }

  void complete_ag_recv(int sz, int peer, int b, AgPrepost& ag, int tag = 0) {
    int64_t cb = std::min(ag.N_bytes, ag.total - ag.write_off);
    std::memcpy(
        ag.peer_data + ag.write_off,
        peer_recv_buffer(sz, b, peer).begin<char>(),
        cb);
    ag.write_off += ag.N_bytes;
    ag.in_flight_recvs--;
    post_ag_recv(sz, peer, b, ag, tag);
  }

  // Single-peer slice of all_gather.
  void all_gather_peer(
      const char* in_ptr,
      char* out_ptr,
      int64_t n_bytes,
      int64_t stride,
      int peer,
      bool do_local_copy,
      AgPrepost* pre = nullptr) {
    if (n_bytes <= 0) {
      return;
    }
    char* our_data = out_ptr + static_cast<int64_t>(rank_) * stride;
    int64_t copy_offset = (!do_local_copy || in_ptr == our_data) ? n_bytes : 0;

    auto [sz, N] = peer_buffer_size(n_bytes);
    constexpr int SEND_PIPE = 2;
    constexpr int RECV_PIPE = 4;
    constexpr int WC_NUM = SEND_PIPE + RECV_PIPE;

    AgPrepost local_ag{
        out_ptr + static_cast<int64_t>(peer) * stride, n_bytes, N, 0, 0, 0};
    AgPrepost& ag = pre ? *pre : local_ag;
    if (!pre) {
      for (int rb = 0; rb < RECV_PIPE && ag.recv_post_off < ag.total; rb++) {
        post_ag_recv(sz, peer, rb, ag);
      }
    }

    int send_in_flight = 0;
    int64_t read_offset = 0;
    auto post_send_chunk = [&](int sb) {
      int64_t cb = std::min(N, n_bytes - read_offset);
      std::copy(
          in_ptr + read_offset,
          in_ptr + read_offset + cb,
          scatter_send_buffer(sz, sb, peer).begin<char>());
      scatter_send_to(sz, peer, sb, cb);
      read_offset += N;
      send_in_flight++;
    };
    for (int sb = 0; sb < SEND_PIPE && read_offset < n_bytes; sb++) {
      post_send_chunk(sb);
    }

    constexpr int64_t COPY_CHUNK = 64 * 1024;
    while (send_in_flight + ag.in_flight_recvs > 0) {
      ibv_wc wc[WC_NUM];
      int n = connections_[peer].poll(WC_NUM, wc);
      if (n == 0 && copy_offset < n_bytes) {
        int64_t len = std::min(COPY_CHUNK, n_bytes - copy_offset);
        std::memcpy(our_data + copy_offset, in_ptr + copy_offset, len);
        copy_offset += len;
        continue;
      }
      for (int i = 0; i < n; i++) {
        int work_type = wc[i].wr_id >> 16;
        int b = ((wc[i].wr_id >> 8) & 0xff) & 0x7f;
        if (work_type == SEND_WR) {
          send_in_flight--;
          if (read_offset < n_bytes) {
            post_send_chunk(b);
          }
        } else if (work_type == RECV_WR) {
          complete_ag_recv(sz, peer, b, ag);
        }
      }
    }

    if (copy_offset < n_bytes) {
      std::memcpy(
          our_data + copy_offset, in_ptr + copy_offset, n_bytes - copy_offset);
    }
  }

  // Single-peer slice of sum_scatter with lock-free round-robin deterministic
  // K-way reduction across all peer CPU threads.
  template <typename T, typename ReduceOp>
  void sum_scatter_peer(
      const T* in,
      T* out,
      int64_t count,
      int64_t stride,
      int peer,
      ScatterReduceSync& sync,
      ReduceOp reduce_op,
      AgPrepost* ag = nullptr) {
    if (count <= 0) {
      return;
    }
    const T* our_chunk = in + static_cast<int64_t>(rank_) * stride;
    const T* send_chunk = in + static_cast<int64_t>(peer) * stride;

    auto [sz, buffer_size] = peer_buffer_size(count * sizeof(T));
    int64_t N = buffer_size / sizeof(T);
    constexpr int SEND_PIPE = 2;
    constexpr int RECV_PIPE = 4;
    constexpr int WC_NUM = SEND_PIPE + RECV_PIPE;
    int64_t total = count;
    int64_t total_chunks = (total + N - 1) / N;
    int num_peers = size_ - 1;
    int my_pidx = (peer < rank_) ? peer : (peer - 1);

    if (ag) {
      ag->N_bytes = buffer_size;
    }

    int in_flight = 0;
    int64_t send_step = 0;
    int64_t recv_post_step = 0;
    int64_t recv_done_step = 0;
    int64_t repost_step = 0;
    int64_t my_reduce_rc = my_pidx;

    auto post_send_chunk = [&](int sb) {
      int64_t sc = send_step++;
      int64_t soff = sc * N;
      int64_t selems = std::min(N, total - soff);
      std::copy(
          send_chunk + soff,
          send_chunk + soff + selems,
          scatter_send_buffer(sz, sb, peer).begin<T>());
      scatter_send_to(sz, peer, sb, selems * sizeof(T));
      in_flight++;
    };

    for (int rb = 0; rb < RECV_PIPE && rb < total_chunks; rb++) {
      int64_t rc = recv_post_step++;
      peer_recv_from(sz, peer, rb, std::min(N, total - rc * N) * sizeof(T));
      in_flight++;
    }
    if (ag) {
      for (int rb = static_cast<int>(total_chunks); rb < RECV_PIPE; rb++) {
        post_ag_recv(sz, peer, rb, *ag, 0x80);
      }
    }
    for (int sb = 0; sb < SEND_PIPE && sb < total_chunks; sb++) {
      post_send_chunk(sb);
    }

    auto drain_owned_and_repost = [&]() {
      // Reduce any chunks assigned to this peer thread whose peers all arrived.
      while (my_reduce_rc < total_chunks &&
             sync.arrived[my_reduce_rc].load(std::memory_order_acquire) ==
                 num_peers) {
        int rb = static_cast<int>(my_reduce_rc % RECV_PIPE);
        int64_t roff = my_reduce_rc * N;
        int64_t relems = std::min(N, total - roff);
        const T* ptrs[MESH_MAX_PEERS];
        for (int p = 0; p < size_; p++) {
          ptrs[p] = (p == rank_) ? (our_chunk + roff)
                                 : peer_recv_buffer(sz, rb, p).begin<T>();
        }
        reduce_n(reduce_op, ptrs, size_, out + roff, relems);
        sync.done[my_reduce_rc].store(1, std::memory_order_release);
        my_reduce_rc += num_peers;
      }
      // Re-post any recv slots whose chunks have been reduced.
      while (repost_step < recv_done_step &&
             sync.done[repost_step].load(std::memory_order_acquire) != 0) {
        int rb = static_cast<int>(repost_step % RECV_PIPE);
        if (recv_post_step < total_chunks) {
          int64_t next_rc = recv_post_step++;
          peer_recv_from(
              sz, peer, rb, std::min(N, total - next_rc * N) * sizeof(T));
          in_flight++;
        } else if (ag) {
          post_ag_recv(sz, peer, rb, *ag, 0x80);
        }
        repost_step++;
      }
    };

    while (in_flight > 0 || repost_step < total_chunks ||
           my_reduce_rc < total_chunks) {
      if (in_flight > 0) {
        ibv_wc wc[WC_NUM];
        int n = connections_[peer].poll(WC_NUM, wc);
        for (int i = 0; i < n; i++) {
          int work_type = wc[i].wr_id >> 16;
          int raw_b = (wc[i].wr_id >> 8) & 0xff;
          if (work_type == RECV_WR && (raw_b & 0x80)) {
            complete_ag_recv(sz, peer, raw_b & 0x7f, *ag, 0x80);
            continue;
          }
          int b = raw_b;
          in_flight--;

          if (work_type == SEND_WR && send_step < total_chunks) {
            post_send_chunk(b);
          } else if (work_type == RECV_WR) {
            int64_t rc = recv_done_step++;
            sync.arrived[rc].fetch_add(1, std::memory_order_release);
          }
        }
      }
      drain_owned_and_repost();
    }
  }

  template <typename T, typename ReduceOp>
  void all_reduce_scatter_gather(
      const T* in,
      T* out,
      int64_t count,
      ReduceOp reduce_op) {
    // Bandwidth optimal all reduce for large messages: a reduce scatter
    // followed by an all gather. Compared to the fully connected all_reduce
    // (which sends every rank's whole input to every peer) this moves size_x
    // less data per link at the cost of an extra communication phase, so it is
    // preferred for large messages where bandwidth dominates latency.
    //
    // The input is split into size_ equal chunks of `chunk` elements. The
    // reduce scatter reduces chunk rank_ across all ranks and leaves it at
    // out + rank_ * chunk. The all gather then reads that reduced shard in
    // place and distributes every rank's reduced chunk into the output. No
    // intermediate buffer is needed: the shard already lives where the all
    // gather expects our contribution.
    //
    // Any trailing elements that do not divide evenly (fewer than size_) are
    // handled with the fully connected all_reduce on the tail.

    int64_t chunk = count / size_;
    int64_t base = chunk * size_;

    if (chunk > 0) {
      // Reduce scatter our chunk directly into its final location in the
      // output. sum_scatter only reads `in` and writes out + rank_ * chunk so
      // this is safe even when in aliases out.
      T* shard = out + static_cast<int64_t>(rank_) * chunk;
      sum_scatter(in, shard, chunk, chunk, reduce_op);

      // All gather every rank's reduced chunk into the output. Our own shard is
      // already in place so all_gather skips the self copy and only fills the
      // other ranks' slices, which held the (already sent) input chunks.
      all_gather(
          reinterpret_cast<const char*>(shard),
          reinterpret_cast<char*>(out),
          chunk * sizeof(T),
          chunk * sizeof(T));
    }

    // Reduce the trailing elements (fewer than size_) with the fully connected
    // all reduce so every rank ends up with the same tail.
    if (base < count) {
      all_reduce(in + base, out + base, count - base, reduce_op);
    }
  }

  void send(const char* in_ptr, int64_t n_bytes, int dst) {
    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE;
    auto [sz, N] = buffer_size_from_message(n_bytes);

    int in_flight = 0;
    int64_t read_offset = 0;

    // Prefill the pipeline
    int buff = 0;
    while (read_offset < n_bytes && buff < PIPELINE) {
      int64_t chunk_bytes = std::min(N, n_bytes - read_offset);
      std::copy(
          in_ptr + read_offset,
          in_ptr + read_offset + chunk_bytes,
          send_buffer(sz, buff).begin<char>());
      send_to(sz, dst, buff, chunk_bytes);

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
      int n = connections_[dst].poll(WC_NUM, wc);
      for (int i = 0; i < n; i++) {
        int buff = (wc[i].wr_id >> 8) & 0xff;
        int rank = wc[i].wr_id & 0xff;

        in_flight--;

        if (read_offset < n_bytes) {
          int64_t chunk_bytes = std::min(N, n_bytes - read_offset);
          std::copy(
              in_ptr + read_offset,
              in_ptr + read_offset + chunk_bytes,
              send_buffer(sz, buff).begin<char>());
          send_to(sz, dst, buff, chunk_bytes);

          read_offset += N;
          in_flight++;
        }
      }
    }
  }

  void recv(char* out_ptr, int64_t n_bytes, int src) {
    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE;
    auto [sz, N] = buffer_size_from_message(n_bytes);

    int in_flight = 0;
    int64_t write_offset = 0;

    // Prefill the pipeline
    int buff = 0;
    while (N * buff < n_bytes && buff < PIPELINE) {
      int64_t chunk_bytes = std::min(N, n_bytes - N * buff);
      recv_from(sz, src, buff, chunk_bytes);

      in_flight++;
      buff++;
    }

    // Main loop
    while (in_flight > 0) {
      // Poll the hardware for completions.
      //
      // If a recv was completed copy it to the output and if we have more
      // data to fetch post another recv.
      ibv_wc wc[WC_NUM];
      int n = connections_[src].poll(WC_NUM, wc);
      for (int i = 0; i < n; i++) {
        int buff = (wc[i].wr_id >> 8) & 0xff;
        int rank = wc[i].wr_id & 0xff;

        in_flight--;

        std::copy(
            recv_buffer(sz, buff, src).begin<char>(),
            recv_buffer(sz, buff, src).begin<char>() +
                std::min(n_bytes - write_offset, static_cast<int64_t>(N)),
            out_ptr + write_offset);
        write_offset += N;

        int64_t next_off = write_offset + (PIPELINE - 1) * N;
        if (next_off < n_bytes) {
          recv_from(sz, src, buff, std::min(N, n_bytes - next_off));

          in_flight++;
        }
      }
    }
  }

 private:
  void send_to(int sz, int rank, int buff, size_t n_bytes) {
    connections_[rank].post_send(
        send_buffer(sz, buff), SEND_WR << 16 | buff << 8 | rank, n_bytes);
  }

  void recv_from(int sz, int rank, int buff, size_t n_bytes) {
    connections_[rank].post_recv(
        recv_buffer(sz, buff, rank), RECV_WR << 16 | buff << 8 | rank, n_bytes);
  }

  SharedBuffer& send_buffer(int sz, int buff) {
    return buffers_[sz * NUM_BUFFERS * size_ + buff * size_ + rank_];
  }

  SharedBuffer& recv_buffer(int sz, int buff, int rank) {
    return buffers_[sz * NUM_BUFFERS * size_ + buff * size_ + rank];
  }

  void post_send_all(int sz, int buff, size_t n_bytes) {
    auto& b = send_buffer(sz, buff);
    int wr_id = SEND_WR << 16 | buff << 8;
    for (int i = 0; i < size_; i++) {
      if (i == rank_) {
        continue;
      }
      connections_[i].post_send(b, wr_id | i, n_bytes);
    }
  }

  void post_recv_all(int sz, int buff, size_t n_bytes) {
    int b = sz * NUM_BUFFERS * size_ + buff * size_;
    int wr_id = RECV_WR << 16 | buff << 8;
    for (int i = 0; i < size_; i++) {
      if (i == rank_) {
        continue;
      }
      connections_[i].post_recv(buffers_[b + i], wr_id | i, n_bytes);
    }
  }

  // Scatter buffer helpers. Per (sz, buff) tile there are 2 * size_ slots: the
  // first size_ are send buffers (slot p is sent to peer p) and the next size_
  // are recv buffers (slot p receives from peer p).
  SharedBuffer& scatter_send_buffer(int sz, int buff, int peer) {
    return scatter_buffers_
        [sz * NUM_BUFFERS * 2 * size_ + buff * 2 * size_ + peer];
  }

  SharedBuffer& scatter_recv_buffer(int sz, int buff, int peer) {
    return scatter_buffers_
        [sz * NUM_BUFFERS * 2 * size_ + buff * 2 * size_ + size_ + peer];
  }

  void scatter_send_to(int sz, int rank, int buff, size_t n_bytes) {
    connections_[rank].post_send(
        scatter_send_buffer(sz, buff, rank),
        SEND_WR << 16 | buff << 8 | rank,
        n_bytes);
  }

  void scatter_recv_from(int sz, int rank, int buff, size_t n_bytes) {
    connections_[rank].post_recv(
        scatter_recv_buffer(sz, buff, rank),
        RECV_WR << 16 | buff << 8 | rank,
        n_bytes);
  }

  void scatter_post_send_all(int sz, int buff, size_t n_bytes) {
    for (int i = 0; i < size_; i++) {
      if (i == rank_) {
        continue;
      }
      scatter_send_to(sz, i, buff, n_bytes);
    }
  }

  void scatter_post_recv_all(int sz, int buff, size_t n_bytes) {
    for (int i = 0; i < size_; i++) {
      if (i == rank_) {
        continue;
      }
      scatter_recv_from(sz, i, buff, n_bytes);
    }
  }

  int rank_;
  int size_;
  std::span<Connection> connections_;
  std::span<SharedBuffer> buffers_;
  std::span<SharedBuffer> scatter_buffers_;
  std::unique_ptr<char[]> staging_mem_;
};

} // namespace jaccl
