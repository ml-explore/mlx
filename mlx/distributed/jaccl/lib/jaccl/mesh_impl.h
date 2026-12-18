// Copyright © 2026 Apple Inc.

#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "jaccl/rdma.h"

constexpr int MESH_MAX_PEERS = 8;
constexpr int MESH_PIPELINE = 2;
constexpr int64_t MAX_BUFFER_SIZE = FRAME_SIZE * (1 << (BUFFER_SIZES - 1));
constexpr size_t MESH_MULTI_WIRE_MIN_BYTES = 512 * 1024;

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
        scatter_buffers_(scatter_buffers) {}

  MeshImpl() : rank_(0), size_(1) {}

  template <typename T, typename ReduceOp>
  void all_reduce(const T* in, T* out, int64_t size, ReduceOp reduce_op) {
    if (size <= 0) {
      return;
    }
    if (size_ <= 1) {
      if (in != out) {
        std::copy_n(in, size, out);
      }
      return;
    }

    // Fully connected all reduce with deterministic rank 0 + 1 + ... + N-1
    // reduction order.
    //
    // Out-of-place calls (in disjoint from out) read our rank's input directly
    // from `in` without staging. Single-chunk in-place calls read our rank's
    // input from send_buffer(sz, 0), and multi-chunk in-place calls on rank 0
    // reduce directly into `out` once the chunk has been sent. We only allocate
    // and populate staging_mem_ when multi-chunk aliasing inputs on rank > 0
    // would otherwise be overwritten before reduction.
    //
    // Rank 0 and rank 1 are fused into a single pass (3-operand out-of-place
    // reduce_op when src0, src1, and out are disjoint, or 2-operand in-place
    // when rank_ == 0 and in == out), eliminating a separate copy into `out`.

    auto [sz, buffer_size] = buffer_size_from_message(size * sizeof(T));
    int64_t N = buffer_size / sizeof(T);
    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE * MESH_MAX_PEERS * 2;
    int64_t total = static_cast<int64_t>(size);
    int num_peers = size_ - 1;
    int64_t total_chunks = (total + N - 1) / N;

    const bool aliases = (in == out) ||
        (reinterpret_cast<uintptr_t>(in) <
             reinterpret_cast<uintptr_t>(out + total) &&
         reinterpret_cast<uintptr_t>(out) <
             reinterpret_cast<uintptr_t>(in + total));
    const bool in_place_rank0 = (in == out && rank_ == 0);
    const bool single_chunk_in_place = (in == out && total_chunks == 1);
    const bool need_staging =
        aliases && !in_place_rank0 && !single_chunk_in_place;

    if (need_staging && !staging_mem_) {
      staging_mem_ = std::make_unique<char[]>(MESH_PIPELINE * MAX_BUFFER_SIZE);
    }

    // Helpers for accessing this rank's input and staging buffer.
    auto local_staging = [&](int buff) -> T* {
      return reinterpret_cast<T*>(staging_mem_.get() + buff * MAX_BUFFER_SIZE);
    };
    auto own_src = [&](int buff, int64_t w) -> const T* {
      if (need_staging) {
        return local_staging(buff);
      }
      if (single_chunk_in_place) {
        return send_buffer(sz, 0).begin<T>();
      }
      return in + w;
    };

    // Counters to maintain the state of transfers
    int in_flight = 0;
    int64_t read_offset = 0;
    int completed_send_count[PIPELINE] = {0};
    int64_t recv_end[MESH_MAX_PEERS] = {0};
    int64_t reduce_chunk = 0;
    int reduce_rank = 0;

    if (!need_staging) {
      // Own-rank data is ready for every chunk once w < read_offset.
      recv_end[rank_] = total_chunks;
    }

    auto advance_own_chunk = [&](int b) {
      if (!need_staging) {
        return;
      }
      int64_t next_local_chunk = reduce_chunk + PIPELINE;
      if (next_local_chunk < total_chunks) {
        int64_t off = next_local_chunk * N;
        int64_t next_elems = std::min(N, total - off);
        std::copy(in + off, in + off + next_elems, local_staging(b));
        recv_end[rank_]++;
      }
    };

    auto repost_peer_recv = [&](int peer, int b) {
      int64_t next_chunk = reduce_chunk + PIPELINE;
      if (next_chunk < total_chunks) {
        recv_from(sz, peer, b);
        in_flight++;
      }
    };

    // Prefill the pipeline
    int buff = 0;
    while (read_offset < total && buff < PIPELINE) {
      post_recv_all(sz, buff);

      int64_t elems = std::min(N, total - read_offset);
      if (need_staging) {
        std::copy(
            in + read_offset, in + read_offset + elems, local_staging(buff));
        recv_end[rank_]++;
      }
      std::copy(
          in + read_offset,
          in + read_offset + elems,
          send_buffer(sz, buff).begin<T>());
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
      // post the next send. When staging is active, local_staging is refilled
      // in the reduce loop once the previous own-rank chunk has been consumed.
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

      // Process the received chunks in deterministic rank order.
      //
      // Rank 0 and rank 1 are reduced together in a single pass, and any
      // remaining ranks (2..size_-1) are reduced in order into `out + w`.
      while (reduce_chunk < total_chunks) {
        // w is our write location so break if it is ahead of the read location.
        int64_t w = reduce_chunk * N;
        if (w >= read_offset) {
          break;
        }
        int b = static_cast<int>(reduce_chunk % PIPELINE);
        int64_t elems = std::min(N, total - w);

        if (reduce_rank == 0) {
          if (recv_end[0] <= reduce_chunk || recv_end[1] <= reduce_chunk) {
            break;
          }
          if (in_place_rank0) {
            reduce_op(recv_buffer(sz, b, 1).begin<T>(), out + w, elems);
            repost_peer_recv(1, b);
          } else {
            const T* src0 =
                (rank_ == 0) ? own_src(b, w) : recv_buffer(sz, b, 0).begin<T>();
            const T* src1 =
                (rank_ == 1) ? own_src(b, w) : recv_buffer(sz, b, 1).begin<T>();
            reduce_op(src0, src1, out + w, elems);
            if (rank_ == 0) {
              advance_own_chunk(b);
            } else {
              repost_peer_recv(0, b);
            }
            if (rank_ == 1) {
              advance_own_chunk(b);
            } else {
              repost_peer_recv(1, b);
            }
          }
          reduce_rank = 2;
          if (reduce_rank >= size_) {
            reduce_rank = 0;
            reduce_chunk++;
          }
        } else {
          if (recv_end[reduce_rank] <= reduce_chunk) {
            break;
          }
          if (reduce_rank == rank_) {
            reduce_op(own_src(b, w), out + w, elems);
            advance_own_chunk(b);
          } else {
            reduce_op(
                recv_buffer(sz, b, reduce_rank).begin<T>(), out + w, elems);
            repost_peer_recv(reduce_rank, b);
          }
          reduce_rank++;
          if (reduce_rank >= size_) {
            reduce_rank = 0;
            reduce_chunk++;
          }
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
    int64_t read_offset = 0;
    int completed_send_count[PIPELINE] = {0};
    int64_t write_offset[MESH_MAX_PEERS] = {0};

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

    // Seed the output with our own chunk (skip when already in place).
    if (our_chunk != out) {
      std::copy_n(our_chunk, total, out);
    }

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

  int rank_;
  int size_;
  std::span<Connection> connections_;
  std::span<SharedBuffer> buffers_;
  std::span<SharedBuffer> scatter_buffers_;
  std::unique_ptr<char[]> staging_mem_;
};

} // namespace jaccl
