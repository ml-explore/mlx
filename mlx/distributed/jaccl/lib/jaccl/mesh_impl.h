// Copyright © 2026 Apple Inc.

#pragma once

#include <algorithm>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include "jaccl/rdma.h"
#include "jaccl/threadpool.h"

constexpr int MESH_MAX_PEERS = 8;
constexpr int MESH_PIPELINE = 2;
constexpr int64_t MAX_BUFFER_SIZE = FRAME_SIZE * (1 << (BUFFER_SIZES - 1));
constexpr size_t MESH_MULTI_WIRE_MIN_BYTES = 512 * 1024;
constexpr int WIDE_PIPELINE = 2;
constexpr size_t WIDE_CHUNK_BYTES = 1920 * 1024;
constexpr size_t WIDE_MIN_BYTES = 16 * 1024 * 1024;
constexpr size_t TB5_MAX_POSTED_RECV_BYTES = 4 * 1024 * 1024;
constexpr size_t WIDE_WIRE_ALIGN = 64;

static_assert(
    WIDE_PIPELINE * WIDE_CHUNK_BYTES < TB5_MAX_POSTED_RECV_BYTES,
    "Wide sliding window must stay below macOS TB5 4 MiB posted-RX limit");

namespace jaccl {

class MeshImpl {
 public:
  MeshImpl(
      int rank,
      int size,
      std::vector<Connection>& conns,
      std::vector<SharedBuffer>& buffers,
      std::vector<SharedBuffer>& scatter_buffers,
      int n_wires = 1)
      : rank_(rank),
        size_(size),
        n_wires_(n_wires),
        connections_(conns),
        buffers_(buffers),
        scatter_buffers_(scatter_buffers),
        staging_mem_(
            std::make_unique<char[]>(MESH_PIPELINE * MAX_BUFFER_SIZE)) {}

  MeshImpl() : rank_(0), size_(1) {}

  void stop_workers() {
    if (wide_pool_) {
      wide_pool_->stop();
    }
  }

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

    // Total number of chunks
    int64_t total_chunks = (total + N - 1) / N;

    // Prefill the pipeline
    int buff = 0;
    while (read_offset < total && buff < PIPELINE) {
      post_recv_all(sz, buff);

      // Copy the local data to send buffer and staging buffer
      int64_t elems = std::min(N, total - read_offset);
      std::copy(
          in + read_offset, in + read_offset + elems, local_staging(buff));
      std::copy(
          in + read_offset,
          in + read_offset + elems,
          send_buffer(sz, buff).begin<T>());
      recv_end[rank_]++;
      post_send_all(sz, buff);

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
            post_send_all(sz, buff);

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

        // Data is read from the staging area
        if (reduce_rank == rank_) {
          if (reduce_rank == 0) {
            std::copy_n(local_staging(b), elems, out + w);
          } else {
            reduce_op(local_staging(b), out + w, elems);
          }

          // Refill local_staging(b) for the next own-rank chunk and bump
          // recv_end[rank_] to unblock its reduction.
          int64_t next_local_chunk =
              static_cast<int64_t>(reduce_chunk) + PIPELINE;
          if (next_local_chunk < total_chunks) {
            int64_t off = next_local_chunk * N;
            int64_t next_elems = std::min(N, total - off);
            std::copy(in + off, in + off + next_elems, local_staging(b));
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
            recv_from(sz, reduce_rank, b);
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
    // Copy our data to the appropriate place. Skip when in place (the scatter
    // gather all reduce passes our own reduced shard which already lives at
    // out_ptr + rank_ * stride).
    char* data = out_ptr;
    char* our_data = out_ptr + rank_ * stride;
    if (in_ptr != our_data) {
      std::memcpy(our_data, in_ptr, n_bytes);
    }

    // Fully connected all gather
    auto [sz, N] = buffer_size_from_message(n_bytes);
    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE * MESH_MAX_PEERS * 2;
    int64_t total = static_cast<int64_t>(n_bytes);
    int num_peers = size_ - 1;

    // Counters to maintain the state of transfers
    int in_flight = 0;
    int read_offset = 0;
    int completed_send_count[PIPELINE] = {0};
    int write_offset[MESH_MAX_PEERS] = {0};

    // Prefill the pipeline
    int buff = 0;
    while (read_offset < total && buff < PIPELINE) {
      post_recv_all(sz, buff);
      std::copy(
          our_data + read_offset,
          our_data + std::min(read_offset + N, total),
          send_buffer(sz, buff).begin<char>());
      post_send_all(sz, buff);

      buff++;
      in_flight += 2 * num_peers;
      read_offset += N;
    }

    // Main loop
    //
    // Keep going until we have no longer data in flight.
    while (in_flight > 0) {
      ibv_wc wc[WC_NUM];
      int n = poll(connections_, WC_NUM, wc);
      for (int i = 0; i < n; i++) {
        int work_type = wc[i].wr_id >> 16;
        int buff = (wc[i].wr_id >> 8) & 0xff;
        int rank = wc[i].wr_id & 0xff;

        in_flight--;

        // Send completed. If all sends completed then send the next chunk.
        if (work_type == SEND_WR && read_offset < total) {
          completed_send_count[buff]++;
          if (completed_send_count[buff] == num_peers) {
            std::copy(
                our_data + read_offset,
                our_data + std::min(read_offset + N, total),
                send_buffer(sz, buff).begin<char>());
            post_send_all(sz, buff);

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
          if (write_offset[rank] + N * (PIPELINE - 1) < total) {
            recv_from(sz, rank, buff);
            in_flight++;
          }
        }
      }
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

    // Seed the output with our own chunk.
    std::copy_n(our_chunk, total, out);

    // Counters to maintain the state of transfers
    int in_flight = 0;
    int64_t read_offset = 0;
    int completed_send_count[PIPELINE] = {0};
    int64_t write_offset[MESH_MAX_PEERS] = {0};

    // Prefill the pipeline
    int buff = 0;
    while (read_offset < total && buff < PIPELINE) {
      int64_t elems = std::min(N, total - read_offset);
      scatter_post_recv_all(sz, buff);
      // Stage the chunk destined for each peer p (our input chunk p) into that
      // peer's send buffer.
      for (int p = 0; p < size_; p++) {
        if (p == rank_) {
          continue;
        }
        const T* src = in + static_cast<int64_t>(p) * stride + read_offset;
        std::copy(
            src, src + elems, scatter_send_buffer(sz, buff, p).begin<T>());
      }
      scatter_post_send_all(sz, buff);

      buff++;
      in_flight += 2 * num_peers;
      read_offset += N;
    }

    // Main loop
    //
    // Keep going until we have no longer data in flight.
    while (in_flight > 0) {
      ibv_wc wc[WC_NUM];
      int n = poll(connections_, WC_NUM, wc);
      for (int i = 0; i < n; i++) {
        int work_type = wc[i].wr_id >> 16;
        int buff = (wc[i].wr_id >> 8) & 0xff;
        int rank = wc[i].wr_id & 0xff;

        in_flight--;

        // Send completed. Once every peer received this buffer, refill it with
        // the next slice of each peer's chunk and post the next sends.
        if (work_type == SEND_WR && read_offset < total) {
          completed_send_count[buff]++;
          if (completed_send_count[buff] == num_peers) {
            int64_t elems = std::min(N, total - read_offset);
            for (int p = 0; p < size_; p++) {
              if (p == rank_) {
                continue;
              }
              const T* src =
                  in + static_cast<int64_t>(p) * stride + read_offset;
              std::copy(
                  src,
                  src + elems,
                  scatter_send_buffer(sz, buff, p).begin<T>());
            }
            scatter_post_send_all(sz, buff);

            completed_send_count[buff] = 0;
            in_flight += num_peers;
            read_offset += N;
          }
        }

        // Recv completed. Reduce the peer's contribution into our chunk and, if
        // there is more data to fetch from that peer, post another recv.
        else if (work_type == RECV_WR) {
          int64_t elems = std::min(N, total - write_offset[rank]);
          reduce_op(
              scatter_recv_buffer(sz, buff, rank).begin<T>(),
              out + write_offset[rank],
              elems);
          write_offset[rank] += N;
          if (write_offset[rank] + N * (PIPELINE - 1) < total) {
            scatter_recv_from(sz, rank, buff);
            in_flight++;
          }
        }
      }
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

  template <typename T, typename ReduceOp>
  void wide_all_reduce(const T* in, T* out, int64_t count, ReduceOp reduce_op) {
    if (count <= 0) {
      return;
    }
    if (size_ <= 1) {
      if (in != out) {
        std::memcpy(out, in, static_cast<size_t>(count) * sizeof(T));
      }
      return;
    }

    ensure_wide_resources(/*need_scatter=*/false, /*need_staging=*/false);

    int64_t chunk_elems = static_cast<int64_t>(WIDE_CHUNK_BYTES / sizeof(T));
    int64_t total_chunks = (count + chunk_elems - 1) / chunk_elems;
    int num_peers = size_ - 1;

    auto chunk_actual_elems = [&](int64_t c) -> int64_t {
      return std::min(chunk_elems, count - c * chunk_elems);
    };
    auto chunk_wire_bytes = [&](int64_t c) -> size_t {
      return wide_wire_bytes(
          static_cast<size_t>(chunk_actual_elems(c)) * sizeof(T));
    };

    WideWindow win(connections_, rank_, size_);
    int64_t next_send = 0;
    int64_t reduce_done = 0;

    auto try_launch_send = [&]() -> bool {
      // Keep wide_send_buffer(slot) intact until its chunk has been reduced
      // (it holds our own rank's copy for in-place safety).
      if (next_send >= total_chunks ||
          next_send >= reduce_done + WIDE_PIPELINE) {
        return false;
      }
      int slot = static_cast<int>(next_send % WIDE_PIPELINE);
      if (win.send_inflight[slot] != 0) {
        return false;
      }
      int64_t off = next_send * chunk_elems;
      size_t actual_b =
          static_cast<size_t>(chunk_actual_elems(next_send)) * sizeof(T);
      size_t wire_b = wide_wire_bytes(actual_b);
      char* sbuf = wide_send_buffer(slot).begin<char>();
      wide_pool_->parallel_copy(
          sbuf, reinterpret_cast<const char*>(in + off), actual_b);
      if (wire_b > actual_b) {
        std::memset(sbuf + actual_b, 0, wire_b - actual_b);
      }
      wide_post_send_all(slot, wire_b);
      win.note_send(slot, num_peers);
      next_send++;
      return true;
    };

    for (int64_t c = 0; c < std::min<int64_t>(WIDE_PIPELINE, total_chunks);
         c++) {
      wide_post_recv_all(static_cast<int>(c), chunk_wire_bytes(c));
      win.in_flight += num_peers;
    }

    for (int64_t r = 0; r < total_chunks; r++) {
      win.wait_round(r, next_send, try_launch_send);

      int r_slot = static_cast<int>(r % WIDE_PIPELINE);
      int64_t off = r * chunk_elems;
      size_t elems = static_cast<size_t>(chunk_actual_elems(r));
      wide_reduce_rank_ordered(
          r_slot,
          wide_send_buffer(r_slot).begin<T>(),
          out + off,
          elems,
          reduce_op);

      reduce_done++;
      if (r + WIDE_PIPELINE < total_chunks) {
        wide_post_recv_all(r_slot, chunk_wire_bytes(r + WIDE_PIPELINE));
        win.in_flight += num_peers;
      }
    }

    win.drain();
  }

  template <typename T, typename ReduceOp>
  void wide_all_reduce_scatter_gather(
      const T* in,
      T* out,
      int64_t count,
      ReduceOp reduce_op) {
    // Fused continuous 2-deep sliding-window reduce-scatter + all-gather for
    // wide tensors (>= WIDE_MIN_BYTES, size > 2). Eliminates the inter-phase
    // drain and cold all-gather restart while keeping deterministic rank
    // 0..N-1 order.
    int64_t shard_elems = count / size_;
    int64_t base = shard_elems * size_;

    if (shard_elems > 0) {
      const T* our_in = in + static_cast<int64_t>(rank_) * shard_elems;
      T* shard_out = out + static_cast<int64_t>(rank_) * shard_elems;
      bool need_staging =
          (size_ != 4) && (rank_ > 0) &&
          ptrs_overlap(
              our_in,
              shard_out,
              static_cast<size_t>(shard_elems) * sizeof(T));

      ensure_wide_resources(/*need_scatter=*/true, need_staging);

      int64_t chunk_elems = static_cast<int64_t>(WIDE_CHUNK_BYTES / sizeof(T));
      int64_t total_chunks = (shard_elems + chunk_elems - 1) / chunk_elems;
      int64_t total_rounds = 2 * total_chunks;
      int num_peers = size_ - 1;

      auto chunk_actual_elems = [&](int64_t ci) -> int64_t {
        return std::min(chunk_elems, shard_elems - ci * chunk_elems);
      };
      auto round_wire_bytes = [&](int64_t k) -> size_t {
        int64_t ci = (k < total_chunks) ? k : (k - total_chunks);
        return wide_wire_bytes(
            static_cast<size_t>(chunk_actual_elems(ci)) * sizeof(T));
      };

      WideWindow win(connections_, rank_, size_);
      int64_t next_send = 0;
      int64_t reduce_done = 0;

      auto try_launch_send = [&]() -> bool {
        if (next_send >= total_rounds) {
          return false;
        }
        int slot = static_cast<int>(next_send % WIDE_PIPELINE);
        if (win.send_inflight[slot] != 0) {
          return false;
        }
        if (next_send < total_chunks) {
          int64_t off = next_send * chunk_elems;
          size_t actual_b =
              static_cast<size_t>(chunk_actual_elems(next_send)) * sizeof(T);
          size_t wire_b = wide_wire_bytes(actual_b);
          wide_stage_scatter_send(slot, in, shard_elems, off, actual_b, wire_b);
          wide_scatter_post_send_all(slot, wire_b);
        } else {
          int64_t ag_ci = next_send - total_chunks;
          if (reduce_done <= ag_ci) {
            return false;
          }
          int64_t off = ag_ci * chunk_elems;
          size_t actual_b =
              static_cast<size_t>(chunk_actual_elems(ag_ci)) * sizeof(T);
          size_t wire_b = wide_wire_bytes(actual_b);
          char* sbuf = wide_send_buffer(slot).begin<char>();
          wide_pool_->parallel_copy(
              sbuf, reinterpret_cast<const char*>(shard_out + off), actual_b);
          if (wire_b > actual_b) {
            std::memset(sbuf + actual_b, 0, wire_b - actual_b);
          }
          wide_post_send_all(slot, wire_b);
        }
        win.note_send(slot, num_peers);
        next_send++;
        return true;
      };

      // Prefill 2 recvs (total_rounds >= 2 always); wait_round launches sends.
      wide_post_recv_all(0, round_wire_bytes(0));
      wide_post_recv_all(1, round_wire_bytes(1));
      win.in_flight += 2 * num_peers;

      for (int64_t r = 0; r < total_rounds; r++) {
        win.wait_round(r, next_send, try_launch_send);

        int r_slot = static_cast<int>(r % WIDE_PIPELINE);
        if (r < total_chunks) {
          int64_t off = r * chunk_elems;
          size_t elems = static_cast<size_t>(chunk_actual_elems(r));
          wide_reduce_rank_ordered(
              r_slot, our_in + off, shard_out + off, elems, reduce_op);
          reduce_done++;
        } else {
          int64_t ar = r - total_chunks;
          int64_t off = ar * chunk_elems;
          size_t actual_b =
              static_cast<size_t>(chunk_actual_elems(ar)) * sizeof(T);
          wide_unpack_gather_recv(
              r_slot,
              reinterpret_cast<char*>(out),
              static_cast<int64_t>(shard_elems * sizeof(T)),
              static_cast<int64_t>(off * sizeof(T)),
              actual_b);
        }

        if (r + WIDE_PIPELINE < total_rounds) {
          wide_post_recv_all(r_slot, round_wire_bytes(r + WIDE_PIPELINE));
          win.in_flight += num_peers;
        }
      }

      win.drain();
    }

    if (base < count) {
      all_reduce(in + base, out + base, count - base, reduce_op);
    }
  }

  template <typename T, typename ReduceOp>
  void wide_sum_scatter(
      const T* in,
      T* out,
      int64_t count,
      int64_t stride,
      ReduceOp reduce_op) {
    if (count <= 0) {
      return;
    }
    const T* our_in = in + static_cast<int64_t>(rank_) * stride;
    if (size_ <= 1) {
      if (our_in != out) {
        std::memcpy(out, our_in, static_cast<size_t>(count) * sizeof(T));
      }
      return;
    }

    bool need_staging =
        (size_ != 4) && (rank_ > 0) &&
        ptrs_overlap(our_in, out, static_cast<size_t>(count) * sizeof(T));
    ensure_wide_resources(/*need_scatter=*/true, need_staging);

    int64_t chunk_elems = static_cast<int64_t>(WIDE_CHUNK_BYTES / sizeof(T));
    int64_t total_chunks = (count + chunk_elems - 1) / chunk_elems;
    int num_peers = size_ - 1;

    auto chunk_actual_elems = [&](int64_t c) -> int64_t {
      return std::min(chunk_elems, count - c * chunk_elems);
    };
    auto chunk_wire_bytes = [&](int64_t c) -> size_t {
      return wide_wire_bytes(
          static_cast<size_t>(chunk_actual_elems(c)) * sizeof(T));
    };

    WideWindow win(connections_, rank_, size_);
    int64_t next_send = 0;

    auto try_launch_send = [&]() -> bool {
      if (next_send >= total_chunks) {
        return false;
      }
      int slot = static_cast<int>(next_send % WIDE_PIPELINE);
      if (win.send_inflight[slot] != 0) {
        return false;
      }
      int64_t off = next_send * chunk_elems;
      size_t actual_b =
          static_cast<size_t>(chunk_actual_elems(next_send)) * sizeof(T);
      size_t wire_b = wide_wire_bytes(actual_b);
      wide_stage_scatter_send(slot, in, stride, off, actual_b, wire_b);
      wide_scatter_post_send_all(slot, wire_b);
      win.note_send(slot, num_peers);
      next_send++;
      return true;
    };

    for (int64_t c = 0; c < std::min<int64_t>(WIDE_PIPELINE, total_chunks);
         c++) {
      wide_post_recv_all(static_cast<int>(c), chunk_wire_bytes(c));
      win.in_flight += num_peers;
    }

    for (int64_t r = 0; r < total_chunks; r++) {
      win.wait_round(r, next_send, try_launch_send);

      int r_slot = static_cast<int>(r % WIDE_PIPELINE);
      int64_t off = r * chunk_elems;
      size_t elems = static_cast<size_t>(chunk_actual_elems(r));
      wide_reduce_rank_ordered(
          r_slot, our_in + off, out + off, elems, reduce_op);

      if (r + WIDE_PIPELINE < total_chunks) {
        wide_post_recv_all(r_slot, chunk_wire_bytes(r + WIDE_PIPELINE));
        win.in_flight += num_peers;
      }
    }

    win.drain();
  }

  void wide_all_gather(
      const char* in_ptr,
      char* out_ptr,
      int64_t n_bytes,
      int64_t stride) {
    if (n_bytes <= 0) {
      return;
    }
    ensure_wide_resources(/*need_scatter=*/false, /*need_staging=*/false);

    char* our_data = out_ptr + static_cast<int64_t>(rank_) * stride;
    if (in_ptr != our_data) {
      wide_pool_->parallel_copy(our_data, in_ptr, static_cast<size_t>(n_bytes));
    }
    if (size_ <= 1) {
      return;
    }

    int64_t chunk_b = static_cast<int64_t>(WIDE_CHUNK_BYTES);
    int64_t total_chunks = (n_bytes + chunk_b - 1) / chunk_b;
    int num_peers = size_ - 1;

    auto chunk_actual_bytes = [&](int64_t c) -> size_t {
      return static_cast<size_t>(std::min(chunk_b, n_bytes - c * chunk_b));
    };
    auto chunk_wire_bytes = [&](int64_t c) -> size_t {
      return wide_wire_bytes(chunk_actual_bytes(c));
    };

    WideWindow win(connections_, rank_, size_);
    int64_t next_send = 0;

    auto try_launch_send = [&]() -> bool {
      if (next_send >= total_chunks) {
        return false;
      }
      int slot = static_cast<int>(next_send % WIDE_PIPELINE);
      if (win.send_inflight[slot] != 0) {
        return false;
      }
      int64_t off = next_send * chunk_b;
      size_t actual_b = chunk_actual_bytes(next_send);
      size_t wire_b = wide_wire_bytes(actual_b);
      char* sbuf = wide_send_buffer(slot).begin<char>();
      wide_pool_->parallel_copy(sbuf, our_data + off, actual_b);
      if (wire_b > actual_b) {
        std::memset(sbuf + actual_b, 0, wire_b - actual_b);
      }
      wide_post_send_all(slot, wire_b);
      win.note_send(slot, num_peers);
      next_send++;
      return true;
    };

    for (int64_t c = 0; c < std::min<int64_t>(WIDE_PIPELINE, total_chunks);
         c++) {
      wide_post_recv_all(static_cast<int>(c), chunk_wire_bytes(c));
      win.in_flight += num_peers;
    }

    for (int64_t r = 0; r < total_chunks; r++) {
      win.wait_round(r, next_send, try_launch_send);

      int r_slot = static_cast<int>(r % WIDE_PIPELINE);
      wide_unpack_gather_recv(
          r_slot, out_ptr, stride, r * chunk_b, chunk_actual_bytes(r));

      if (r + WIDE_PIPELINE < total_chunks) {
        wide_post_recv_all(r_slot, chunk_wire_bytes(r + WIDE_PIPELINE));
        win.in_flight += num_peers;
      }
    }

    win.drain();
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
      std::copy(
          in_ptr + read_offset,
          in_ptr + std::min(read_offset + N, n_bytes),
          send_buffer(sz, buff).begin<char>());
      send_to(sz, dst, buff);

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
          std::copy(
              in_ptr + read_offset,
              in_ptr + std::min(read_offset + N, n_bytes),
              send_buffer(sz, buff).begin<char>());
          send_to(sz, dst, buff);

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
      recv_from(sz, src, buff);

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

        if (write_offset + (PIPELINE - 1) * N < n_bytes) {
          recv_from(sz, src, buff);

          in_flight++;
        }
      }
    }
  }

 private:
  void send_to(int sz, int rank, int buff) {
    connections_[rank].post_send(
        send_buffer(sz, buff), SEND_WR << 16 | buff << 8 | rank);
  }

  void recv_from(int sz, int rank, int buff) {
    connections_[rank].post_recv(
        recv_buffer(sz, buff, rank), RECV_WR << 16 | buff << 8 | rank);
  }

  SharedBuffer& send_buffer(int sz, int buff) {
    return buffers_[sz * NUM_BUFFERS * size_ + buff * size_ + rank_];
  }

  SharedBuffer& recv_buffer(int sz, int buff, int rank) {
    return buffers_[sz * NUM_BUFFERS * size_ + buff * size_ + rank];
  }

  void post_send_all(int sz, int buff) {
    auto& b = send_buffer(sz, buff);
    int wr_id = SEND_WR << 16 | buff << 8;
    for (int i = 0; i < size_; i++) {
      if (i == rank_) {
        continue;
      }
      connections_[i].post_send(b, wr_id | i);
    }
  }

  void post_recv_all(int sz, int buff) {
    int b = sz * NUM_BUFFERS * size_ + buff * size_;
    int wr_id = RECV_WR << 16 | buff << 8;
    for (int i = 0; i < size_; i++) {
      if (i == rank_) {
        continue;
      }
      connections_[i].post_recv(buffers_[b + i], wr_id | i);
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

  void scatter_send_to(int sz, int rank, int buff) {
    connections_[rank].post_send(
        scatter_send_buffer(sz, buff, rank), SEND_WR << 16 | buff << 8 | rank);
  }

  void scatter_recv_from(int sz, int rank, int buff) {
    connections_[rank].post_recv(
        scatter_recv_buffer(sz, buff, rank), RECV_WR << 16 | buff << 8 | rank);
  }

  void scatter_post_send_all(int sz, int buff) {
    for (int i = 0; i < size_; i++) {
      if (i == rank_) {
        continue;
      }
      scatter_send_to(sz, i, buff);
    }
  }

  void scatter_post_recv_all(int sz, int buff) {
    for (int i = 0; i < size_; i++) {
      if (i == rank_) {
        continue;
      }
      scatter_recv_from(sz, i, buff);
    }
  }

  struct WideWindow {
    static constexpr int WC_NUM = WIDE_PIPELINE * MESH_MAX_PEERS * 2;
    std::span<Connection> conns;
    int rank;
    int size;
    int in_flight{0};
    int send_inflight[WIDE_PIPELINE]{0};
    int64_t recv_end[MESH_MAX_PEERS]{0};

    WideWindow(std::span<Connection> c, int r, int s)
        : conns(c), rank(r), size(s) {}

    void note_send(int slot, int num_peers) {
      send_inflight[slot] = num_peers;
      in_flight += num_peers;
    }

    void poll_once() {
      ibv_wc wc[WC_NUM];
      int n = poll(conns, WC_NUM, wc);
      for (int i = 0; i < n; i++) {
        int work_type = static_cast<int>(wc[i].wr_id >> 16);
        int buff = static_cast<int>((wc[i].wr_id >> 8) & 0xff);
        int peer = static_cast<int>(wc[i].wr_id & 0xff);
        in_flight--;
        if (work_type == SEND_WR) {
          send_inflight[buff]--;
        } else if (work_type == RECV_WR) {
          recv_end[peer]++;
        }
      }
    }

    template <typename LaunchFn>
    void wait_round(
        int64_t r,
        const int64_t& next_send,
        LaunchFn&& try_launch_send) {
      while (true) {
        while (try_launch_send()) {
        }
        bool ready = (next_send > r);
        for (int p = 0; ready && p < size; p++) {
          if (p != rank && recv_end[p] <= r) {
            ready = false;
          }
        }
        if (ready) {
          return;
        }
        poll_once();
      }
    }

    void drain() {
      while (in_flight > 0) {
        poll_once();
      }
    }
  };

  template <typename T>
  void wide_stage_scatter_send(
      int slot,
      const T* in,
      int64_t stride_elems,
      int64_t off_elems,
      size_t actual_b,
      size_t wire_b) {
    char* dsts[MESH_MAX_PEERS];
    const char* srcs[MESH_MAX_PEERS];
    size_t n_cp = 0;
    for (int p = 0; p < size_; p++) {
      if (p == rank_) {
        continue;
      }
      dsts[n_cp] = wide_scatter_send_buffer(slot, p).begin<char>();
      srcs[n_cp] = reinterpret_cast<const char*>(
          in + static_cast<int64_t>(p) * stride_elems + off_elems);
      n_cp++;
    }
    wide_pool_->parallel_copy_multi(dsts, srcs, n_cp, actual_b);
    if (wire_b > actual_b) {
      for (size_t k = 0; k < n_cp; k++) {
        std::memset(dsts[k] + actual_b, 0, wire_b - actual_b);
      }
    }
  }

  void wide_unpack_gather_recv(
      int slot,
      char* out_ptr,
      int64_t stride_bytes,
      int64_t off_bytes,
      size_t actual_b) {
    char* dsts[MESH_MAX_PEERS];
    const char* srcs[MESH_MAX_PEERS];
    size_t n_cp = 0;
    for (int p = 0; p < size_; p++) {
      if (p == rank_) {
        continue;
      }
      dsts[n_cp] = out_ptr + static_cast<int64_t>(p) * stride_bytes + off_bytes;
      srcs[n_cp] = wide_recv_buffer(slot, p).begin<char>();
      n_cp++;
    }
    wide_pool_->parallel_copy_multi(dsts, srcs, n_cp, actual_b);
  }

  static size_t wide_wire_bytes(size_t actual_bytes) {
    return (actual_bytes + WIDE_WIRE_ALIGN - 1) & ~(WIDE_WIRE_ALIGN - 1);
  }

  static bool ptrs_overlap(const void* a, const void* b, size_t n_bytes) {
    auto pa = reinterpret_cast<uintptr_t>(a);
    auto pb = reinterpret_cast<uintptr_t>(b);
    return (pa < pb + n_bytes) && (pb < pa + n_bytes);
  }

  int peer_index(int peer) const {
    return (peer < rank_) ? peer : (peer - 1);
  }

  // Lazily allocate and register 1920 KiB x 2 wide buffers and the worker pool
  // on first wide collective so decode-only groups pay zero memory or threads.
  void ensure_wide_resources(bool need_scatter, bool need_staging) {
    if (!wide_pool_) {
      wide_pool_ =
          std::make_unique<WidePool>(WidePool::default_threads(n_wires_));
    }
    int num_peers = size_ - 1;
    if (num_peers > 0 && wide_send_buffers_.empty()) {
      std::vector<SharedBuffer> sends;
      sends.reserve(WIDE_PIPELINE);
      for (int s = 0; s < WIDE_PIPELINE; s++) {
        sends.emplace_back(WIDE_CHUNK_BYTES);
        for (int p = 0; p < size_; p++) {
          if (p != rank_) {
            sends.back().register_to_protection_domain(
                connections_[p].protection_domain);
          }
        }
      }
      std::vector<SharedBuffer> recvs;
      recvs.reserve(static_cast<size_t>(WIDE_PIPELINE * num_peers));
      for (int s = 0; s < WIDE_PIPELINE; s++) {
        for (int p = 0; p < size_; p++) {
          if (p != rank_) {
            recvs.emplace_back(WIDE_CHUNK_BYTES);
            recvs.back().register_to_protection_domain(
                connections_[p].protection_domain);
          }
        }
      }
      wide_send_buffers_ = std::move(sends);
      wide_recv_buffers_ = std::move(recvs);
    }
    if (need_scatter && num_peers > 0 && wide_scatter_send_buffers_.empty()) {
      std::vector<SharedBuffer> sc_sends;
      sc_sends.reserve(static_cast<size_t>(WIDE_PIPELINE * num_peers));
      for (int s = 0; s < WIDE_PIPELINE; s++) {
        for (int p = 0; p < size_; p++) {
          if (p != rank_) {
            sc_sends.emplace_back(WIDE_CHUNK_BYTES);
            sc_sends.back().register_to_protection_domain(
                connections_[p].protection_domain);
          }
        }
      }
      wide_scatter_send_buffers_ = std::move(sc_sends);
    }
    if (need_staging && !wide_staging_) {
      wide_staging_ = std::make_unique<char[]>(WIDE_CHUNK_BYTES);
    }
  }

  SharedBuffer& wide_send_buffer(int slot) {
    return wide_send_buffers_[slot];
  }

  SharedBuffer& wide_recv_buffer(int slot, int peer) {
    return wide_recv_buffers_[slot * (size_ - 1) + peer_index(peer)];
  }

  SharedBuffer& wide_scatter_send_buffer(int slot, int peer) {
    return wide_scatter_send_buffers_[slot * (size_ - 1) + peer_index(peer)];
  }

  void wide_post_send_all(int slot, size_t wire_bytes) {
    auto& b = wide_send_buffer(slot);
    uint64_t wr_base = (static_cast<uint64_t>(SEND_WR) << 16) |
        (static_cast<uint64_t>(slot) << 8);
    for (int p = 0; p < size_; p++) {
      if (p != rank_) {
        connections_[p].post_send(b, wire_bytes, wr_base | p);
      }
    }
  }

  void wide_scatter_post_send_all(int slot, size_t wire_bytes) {
    uint64_t wr_base = (static_cast<uint64_t>(SEND_WR) << 16) |
        (static_cast<uint64_t>(slot) << 8);
    for (int p = 0; p < size_; p++) {
      if (p != rank_) {
        connections_[p].post_send(
            wide_scatter_send_buffer(slot, p), wire_bytes, wr_base | p);
      }
    }
  }

  void wide_post_recv_all(int slot, size_t wire_bytes) {
    uint64_t wr_base = (static_cast<uint64_t>(RECV_WR) << 16) |
        (static_cast<uint64_t>(slot) << 8);
    for (int p = 0; p < size_; p++) {
      if (p != rank_) {
        connections_[p].post_recv(
            wide_recv_buffer(slot, p), wire_bytes, wr_base | p);
      }
    }
  }

  template <typename T, typename ReduceOp>
  void wide_reduce_rank_ordered(
      int recv_slot,
      const T* own_slice,
      T* dst,
      size_t elems,
      ReduceOp reduce_op) {
    if (size_ == 4) {
      const T* s[4];
      for (int p = 0; p < 4; p++) {
        s[p] = (p == rank_) ? own_slice : wide_recv_buffer(recv_slot, p).begin<T>();
      }
      wide_pool_->parallel_reduce4(
          s[0], s[1], s[2], s[3], dst, elems, reduce_op);
      return;
    }

    size_t n_bytes = elems * sizeof(T);
    bool aliases_dst = ptrs_overlap(own_slice, dst, n_bytes);
    if (size_ == 2 && !aliases_dst) {
      const T* peer_ptr = wide_recv_buffer(recv_slot, 1 - rank_).begin<T>();
      if (rank_ == 0) {
        wide_pool_->parallel_reduce2(own_slice, peer_ptr, dst, elems, reduce_op);
      } else {
        wide_pool_->parallel_reduce2(peer_ptr, own_slice, dst, elems, reduce_op);
      }
      return;
    }

    const T* own_src = own_slice;
    if (aliases_dst && rank_ > 0) {
      wide_pool_->parallel_copy(
          wide_staging_.get(),
          reinterpret_cast<const char*>(own_slice),
          n_bytes);
      own_src = reinterpret_cast<const T*>(wide_staging_.get());
    }
    for (int p = 0; p < size_; p++) {
      const T* s =
          (p == rank_) ? own_src : wide_recv_buffer(recv_slot, p).begin<T>();
      if (p == 0) {
        if (s != dst) {
          wide_pool_->parallel_copy(
              reinterpret_cast<char*>(dst),
              reinterpret_cast<const char*>(s),
              n_bytes);
        }
      } else {
        wide_pool_->parallel_reduce_inplace(s, dst, elems, reduce_op);
      }
    }
  }

  int rank_;
  int size_;
  int n_wires_{1};
  std::span<Connection> connections_;
  std::span<SharedBuffer> buffers_;
  std::span<SharedBuffer> scatter_buffers_;
  std::unique_ptr<char[]> staging_mem_;
  std::unique_ptr<WidePool> wide_pool_;
  std::vector<SharedBuffer> wide_send_buffers_;
  std::vector<SharedBuffer> wide_recv_buffers_;
  std::vector<SharedBuffer> wide_scatter_send_buffers_;
  std::unique_ptr<char[]> wide_staging_;
};

} // namespace jaccl
