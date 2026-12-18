// Copyright © 2026 Apple Inc.

#pragma once

#include <algorithm>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include "jaccl/rdma.h"

constexpr int MESH_MAX_PEERS = 8;
constexpr int MESH_PIPELINE = 2;
constexpr int64_t MAX_BUFFER_SIZE = FRAME_SIZE * (1 << (BUFFER_SIZES - 1));
constexpr size_t MESH_MULTI_WIRE_MIN_BYTES = 512 * 1024;
constexpr size_t WIDE_BUFFER_SIZE = 1920 * 1024;
constexpr size_t WIDE_MIN_BYTES = 16 * 1024 * 1024;
constexpr size_t TB5_MAX_POSTED_RECV_BYTES = 4 * 1024 * 1024;
constexpr size_t WIDE_WIRE_ALIGN = 64;

static_assert(
    MESH_PIPELINE * WIDE_BUFFER_SIZE < TB5_MAX_POSTED_RECV_BYTES,
    "Posted RX must stay below Apple librdma 4 MiB per-QP limit");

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

    auto [sz, buffer_size] =
        select_buffer(static_cast<size_t>(size) * sizeof(T), /*scatter=*/false);
    int64_t N = buffer_size / sizeof(T);
    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE * MESH_MAX_PEERS * 2;
    int64_t total = static_cast<int64_t>(size);
    int num_peers = size_ - 1;
    auto wire_for = [&](int64_t elems) -> size_t {
      return wire_length(
          sz, static_cast<size_t>(elems) * sizeof(T), buffer_size);
    };

    // A helper for convenient access to the staging buffer.
    auto local_staging = [&](int buff) -> T* {
      return reinterpret_cast<T*>(staging_mem_.get() + buff * staging_stride_);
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
      int64_t elems = std::min(N, total - read_offset);
      size_t actual_b = static_cast<size_t>(elems) * sizeof(T);
      size_t wire_b = wire_for(elems);
      post_recv_all(sz, buff, wire_b);

      // Copy the local data to send buffer and staging buffer
      std::copy(
          in + read_offset, in + read_offset + elems, local_staging(buff));
      copy_padded(
          send_buffer(sz, buff).begin<char>(),
          reinterpret_cast<const char*>(in + read_offset),
          actual_b,
          wire_b);
      recv_end[rank_]++;
      post_send_all(sz, buff, wire_b);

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
            size_t actual_b = static_cast<size_t>(elems) * sizeof(T);
            size_t wire_b = wire_for(elems);
            copy_padded(
                send_buffer(sz, buff).begin<char>(),
                reinterpret_cast<const char*>(in + read_offset),
                actual_b,
                wire_b);
            post_send_all(sz, buff, wire_b);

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
            int64_t next_elems = std::min(N, total - next_chunk * N);
            recv_from(sz, reduce_rank, b, wire_for(next_elems));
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
    auto [sz, N] =
        select_buffer(static_cast<size_t>(n_bytes), /*scatter=*/false);
    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE * MESH_MAX_PEERS * 2;
    int64_t total = static_cast<int64_t>(n_bytes);
    int num_peers = size_ - 1;
    auto wire_for = [&](int64_t bytes) -> size_t {
      return wire_length(sz, static_cast<size_t>(bytes), N);
    };

    // Counters to maintain the state of transfers
    int in_flight = 0;
    int64_t read_offset = 0;
    int completed_send_count[PIPELINE] = {0};
    int64_t write_offset[MESH_MAX_PEERS] = {0};

    // Prefill the pipeline
    int buff = 0;
    while (read_offset < total && buff < PIPELINE) {
      int64_t actual = std::min(N, total - read_offset);
      size_t wire_b = wire_for(actual);
      post_recv_all(sz, buff, wire_b);
      copy_padded(
          send_buffer(sz, buff).begin<char>(),
          our_data + read_offset,
          static_cast<size_t>(actual),
          wire_b);
      post_send_all(sz, buff, wire_b);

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
            int64_t actual = std::min(N, total - read_offset);
            size_t wire_b = wire_for(actual);
            copy_padded(
                send_buffer(sz, buff).begin<char>(),
                our_data + read_offset,
                static_cast<size_t>(actual),
                wire_b);
            post_send_all(sz, buff, wire_b);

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
            recv_from(sz, rank, buff, wire_for(std::min(N, total - next_off)));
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

    auto [sz, buffer_size] =
        select_buffer(static_cast<size_t>(count) * sizeof(T), /*scatter=*/true);
    int64_t N = buffer_size / sizeof(T);
    constexpr int PIPELINE = 2;
    constexpr int WC_NUM = PIPELINE * MESH_MAX_PEERS * 2;
    int64_t total = static_cast<int64_t>(count);
    int num_peers = size_ - 1;
    auto wire_for = [&](int64_t elems) -> size_t {
      return wire_length(
          sz, static_cast<size_t>(elems) * sizeof(T), buffer_size);
    };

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
      size_t actual_b = static_cast<size_t>(elems) * sizeof(T);
      size_t wire_b = wire_for(elems);
      scatter_post_recv_all(sz, buff, wire_b);
      // Stage the chunk destined for each peer p (our input chunk p) into that
      // peer's send buffer.
      for (int p = 0; p < size_; p++) {
        if (p == rank_) {
          continue;
        }
        const T* src = in + static_cast<int64_t>(p) * stride + read_offset;
        copy_padded(
            scatter_send_buffer(sz, buff, p).begin<char>(),
            reinterpret_cast<const char*>(src),
            actual_b,
            wire_b);
      }
      scatter_post_send_all(sz, buff, wire_b);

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
            size_t actual_b = static_cast<size_t>(elems) * sizeof(T);
            size_t wire_b = wire_for(elems);
            for (int p = 0; p < size_; p++) {
              if (p == rank_) {
                continue;
              }
              const T* src =
                  in + static_cast<int64_t>(p) * stride + read_offset;
              copy_padded(
                  scatter_send_buffer(sz, buff, p).begin<char>(),
                  reinterpret_cast<const char*>(src),
                  actual_b,
                  wire_b);
            }
            scatter_post_send_all(sz, buff, wire_b);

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
          int64_t next_off = write_offset[rank] + N * (PIPELINE - 1);
          if (next_off < total) {
            scatter_recv_from(
                sz, rank, buff, wire_for(std::min(N, total - next_off)));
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
  static size_t wire_length(int sz, size_t actual_bytes, size_t buf_size) {
    if (sz < BUFFER_SIZES) {
      return buf_size;
    }
    return (actual_bytes + WIDE_WIRE_ALIGN - 1) & ~(WIDE_WIRE_ALIGN - 1);
  }

  static void
  copy_padded(char* dst, const char* src, size_t actual_b, size_t wire_b) {
    std::memcpy(dst, src, actual_b);
    if (wire_b > actual_b) {
      std::memset(dst + actual_b, 0, wire_b - actual_b);
    }
  }

  std::pair<int, int64_t> select_buffer(size_t n_bytes, bool scatter) {
    if (n_bytes >= WIDE_MIN_BYTES && supports_large_rdma_buffers()) {
      ensure_wide_buffers(scatter);
      return {BUFFER_SIZES, static_cast<int64_t>(WIDE_BUFFER_SIZE)};
    }
    return buffer_size_from_message(static_cast<int64_t>(n_bytes));
  }

  void ensure_wide_buffers(bool need_scatter) {
    if (!need_scatter && wide_buffers_.empty()) {
      std::vector<SharedBuffer> bufs;
      bufs.reserve(static_cast<size_t>(MESH_PIPELINE * size_));
      for (int i = 0; i < MESH_PIPELINE; i++) {
        for (int j = 0; j < size_; j++) {
          bufs.emplace_back(WIDE_BUFFER_SIZE);
          if (j == rank_) {
            for (auto& conn : connections_) {
              if (conn.ctx != nullptr) {
                bufs.back().register_to_protection_domain(
                    conn.protection_domain);
              }
            }
          } else {
            bufs.back().register_to_protection_domain(
                connections_[j].protection_domain);
          }
        }
      }
      wide_buffers_ = std::move(bufs);
      if (staging_stride_ < WIDE_BUFFER_SIZE) {
        staging_mem_ =
            std::make_unique<char[]>(MESH_PIPELINE * WIDE_BUFFER_SIZE);
        staging_stride_ = WIDE_BUFFER_SIZE;
      }
    }
    if (need_scatter && wide_scatter_buffers_.empty()) {
      int n_peers = size_ - 1;
      std::vector<SharedBuffer> sbufs;
      sbufs.reserve(static_cast<size_t>(MESH_PIPELINE * 2 * n_peers));
      for (int i = 0; i < MESH_PIPELINE * 2; i++) {
        for (int peer = 0; peer < size_; peer++) {
          if (peer == rank_) {
            continue;
          }
          sbufs.emplace_back(WIDE_BUFFER_SIZE);
          sbufs.back().register_to_protection_domain(
              connections_[peer].protection_domain);
        }
      }
      wide_scatter_buffers_ = std::move(sbufs);
    }
  }

  void send_to(int sz, int rank, int buff) {
    connections_[rank].post_send(
        send_buffer(sz, buff), SEND_WR << 16 | buff << 8 | rank);
  }

  void recv_from(int sz, int rank, int buff) {
    connections_[rank].post_recv(
        recv_buffer(sz, buff, rank), RECV_WR << 16 | buff << 8 | rank);
  }

  void recv_from(int sz, int rank, int buff, size_t wire_b) {
    connections_[rank].post_recv(
        recv_buffer(sz, buff, rank), wire_b, RECV_WR << 16 | buff << 8 | rank);
  }

  SharedBuffer& send_buffer(int sz, int buff) {
    if (sz == BUFFER_SIZES) {
      return wide_buffers_[buff * size_ + rank_];
    }
    return buffers_[sz * NUM_BUFFERS * size_ + buff * size_ + rank_];
  }

  SharedBuffer& recv_buffer(int sz, int buff, int rank) {
    if (sz == BUFFER_SIZES) {
      return wide_buffers_[buff * size_ + rank];
    }
    return buffers_[sz * NUM_BUFFERS * size_ + buff * size_ + rank];
  }

  void post_send_all(int sz, int buff, size_t wire_b) {
    auto& b = send_buffer(sz, buff);
    int wr_id = SEND_WR << 16 | buff << 8;
    for (int i = 0; i < size_; i++) {
      if (i == rank_) {
        continue;
      }
      connections_[i].post_send(b, wire_b, wr_id | i);
    }
  }

  void post_recv_all(int sz, int buff, size_t wire_b) {
    int wr_id = RECV_WR << 16 | buff << 8;
    for (int i = 0; i < size_; i++) {
      if (i == rank_) {
        continue;
      }
      connections_[i].post_recv(recv_buffer(sz, buff, i), wire_b, wr_id | i);
    }
  }

  // Scatter buffer helpers. Per (sz, buff) tile there are 2 * size_ slots: the
  // first size_ are send buffers (slot p is sent to peer p) and the next size_
  // are recv buffers (slot p receives from peer p).
  int peer_index(int peer) const {
    return (peer < rank_) ? peer : (peer - 1);
  }

  SharedBuffer& scatter_send_buffer(int sz, int buff, int peer) {
    if (sz == BUFFER_SIZES) {
      return wide_scatter_buffers_[buff * 2 * (size_ - 1) + peer_index(peer)];
    }
    return scatter_buffers_
        [sz * NUM_BUFFERS * 2 * size_ + buff * 2 * size_ + peer];
  }

  SharedBuffer& scatter_recv_buffer(int sz, int buff, int peer) {
    if (sz == BUFFER_SIZES) {
      return wide_scatter_buffers_
          [(buff * 2 + 1) * (size_ - 1) + peer_index(peer)];
    }
    return scatter_buffers_
        [sz * NUM_BUFFERS * 2 * size_ + buff * 2 * size_ + size_ + peer];
  }

  void scatter_send_to(int sz, int rank, int buff, size_t wire_b) {
    connections_[rank].post_send(
        scatter_send_buffer(sz, buff, rank),
        wire_b,
        SEND_WR << 16 | buff << 8 | rank);
  }

  void scatter_recv_from(int sz, int rank, int buff, size_t wire_b) {
    connections_[rank].post_recv(
        scatter_recv_buffer(sz, buff, rank),
        wire_b,
        RECV_WR << 16 | buff << 8 | rank);
  }

  void scatter_post_send_all(int sz, int buff, size_t wire_b) {
    for (int i = 0; i < size_; i++) {
      if (i == rank_) {
        continue;
      }
      scatter_send_to(sz, i, buff, wire_b);
    }
  }

  void scatter_post_recv_all(int sz, int buff, size_t wire_b) {
    for (int i = 0; i < size_; i++) {
      if (i == rank_) {
        continue;
      }
      scatter_recv_from(sz, i, buff, wire_b);
    }
  }

  int rank_;
  int size_;
  std::span<Connection> connections_;
  std::span<SharedBuffer> buffers_;
  std::span<SharedBuffer> scatter_buffers_;
  std::unique_ptr<char[]> staging_mem_;
  size_t staging_stride_{MAX_BUFFER_SIZE};
  std::vector<SharedBuffer> wide_buffers_;
  std::vector<SharedBuffer> wide_scatter_buffers_;
};

} // namespace jaccl
