// Copyright © 2026 Apple Inc.

#include "doctest/doctest.h"

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/config.h"
#include "mlx/mlx.h"

using namespace mlx::core;

TEST_CASE("test command buffer counts new memory, not inputs") {
  auto s = default_stream(Device::gpu);
  // Only the 1 MB limit can end the buffer. With int8, elements equal bytes.
  auto limits = config::scoped_update(
      {{"MLX_MAX_SIZE_PER_BUFFER", 1}, {"MLX_MAX_OPS_PER_BUFFER", 1000}});
  auto x = zeros({2 << 20}, int8);
  eval(x);
  synchronize(s);

  auto& encoder = metal::get_command_encoder(s);
  // Reading an existing array adds no new memory.
  encoder.set_input_array(x, 0);
  CHECK_FALSE(encoder.needs_commit());

  // A new temporary of the same size does.
  array temp(x.shape(), int8, nullptr, {});
  temp.set_data(allocator::malloc(temp.nbytes()));
  encoder.add_temporary(temp);
  CHECK(encoder.needs_commit());
  synchronize(s);
}

TEST_CASE("test old command buffer limit counts inputs") {
  auto s = default_stream(Device::gpu);
  auto x = zeros({2 << 20}, int8);
  eval(x);
  synchronize(s);

  auto old_limit = config::scoped_update(
      {{"MLX_MAX_MB_PER_BUFFER", 1},
       {"MLX_MAX_SIZE_PER_BUFFER", -1},
       {"MLX_MAX_OPS_PER_BUFFER", 1000}});
  auto& encoder = metal::get_command_encoder(s);
  encoder.set_input_array(x, 0);
  CHECK(encoder.needs_commit());
  {
    // The new limit has priority.
    auto new_limit = config::scoped_update({{"MLX_MAX_SIZE_PER_BUFFER", 1}});
    CHECK_FALSE(encoder.needs_commit());
  }
  {
    // A negative old limit means no limit, for new memory too.
    array temp({64 << 20}, int8, nullptr, {});
    temp.set_data(allocator::malloc(temp.nbytes()));
    encoder.add_temporary(temp);
    auto no_limit = config::scoped_update({{"MLX_MAX_MB_PER_BUFFER", -1}});
    CHECK_FALSE(encoder.needs_commit());
  }
  synchronize(s);
}

TEST_CASE("test command buffer counts shared outputs once") {
  auto s = default_stream(Device::gpu);
  auto x = zeros({2 << 20}, int8);
  eval(x);
  synchronize(s);

  auto limits = config::scoped_update(
      {{"MLX_MAX_SIZE_PER_BUFFER", 3}, {"MLX_MAX_OPS_PER_BUFFER", 1000}});
  auto& encoder = metal::get_command_encoder(s);
  encoder.set_input_array(x, 0);
  encoder.count_output_bytes(x, {x});
  encoder.count_output_bytes(x, {x});
  CHECK_FALSE(encoder.needs_commit());

  encoder.add_temporary(x);
  encoder.count_output_bytes(x, {});
  CHECK_FALSE(encoder.needs_commit());

  array out(x.shape(), int8, nullptr, {});
  out.set_data(allocator::malloc(out.nbytes()));
  encoder.count_output_bytes(out, {x});
  CHECK(encoder.needs_commit());
  synchronize(s);
}
