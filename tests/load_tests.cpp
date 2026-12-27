// Copyright © 2023 Apple Inc.

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "doctest/doctest.h"

#include "mlx/mlx.h"

using namespace mlx::core;

std::string get_temp_file(const std::string& name) {
  return std::filesystem::temp_directory_path().append(name).string();
}

TEST_CASE("test save_safetensors") {
  std::string file_path = get_temp_file("test_arr.safetensors");
  auto map = std::unordered_map<std::string, array>();
  map.insert({"test", array({1.0, 2.0, 3.0, 4.0})});
  map.insert({"test2", ones({2, 2})});
  auto _metadata = std::unordered_map<std::string, std::string>();
  _metadata.insert({"test", "test"});
  _metadata.insert({"test2", "test2"});
  save_safetensors(file_path, map, _metadata);
  auto [dict, metadata] = load_safetensors(file_path);

  CHECK_EQ(metadata, _metadata);

  CHECK_EQ(dict.size(), 2);
  CHECK_EQ(dict.count("test"), 1);
  CHECK_EQ(dict.count("test2"), 1);
  array test = dict.at("test");
  CHECK_EQ(test.dtype(), float32);
  CHECK_EQ(test.shape(), Shape{4});
  CHECK(array_equal(test, array({1.0, 2.0, 3.0, 4.0})).item<bool>());
  array test2 = dict.at("test2");
  CHECK_EQ(test2.dtype(), float32);
  CHECK_EQ(test2.shape(), Shape{2, 2});
  CHECK(array_equal(test2, ones({2, 2})).item<bool>());
}

// Helper to write a raw safetensors file from a JSON header and data buffer
void write_raw_safetensors(
    const std::string& path,
    const std::string& json_header,
    const std::vector<char>& data) {
  std::ofstream out(path, std::ios::binary);
  uint64_t header_len = json_header.size();
  out.write(reinterpret_cast<const char*>(&header_len), 8);
  out.write(json_header.data(), json_header.size());
  out.write(data.data(), data.size());
}

TEST_CASE("test safetensors file boundary validation") {
  // Test that loading a safetensors file where data_offsets extend beyond the
  // actual file size throws an error instead of reading out-of-bounds memory.

  SUBCASE("data_offsets beyond file boundary") {
    std::string file_path = get_temp_file("test_oob_safetensors.safetensors");

    // Create a header claiming a 4MB tensor but only provide 4 bytes of data
    std::string json_header =
        R"({"tensor":{"dtype":"F32","shape":[1000,1000],"data_offsets":[0,4000000]}})";
    std::vector<char> data(4, 0); // Only 4 bytes of actual data

    write_raw_safetensors(file_path, json_header, data);
    CHECK_THROWS_AS(load_safetensors(file_path), std::runtime_error);
  }

  SUBCASE("data_offsets begin > end") {
    std::string file_path = get_temp_file("test_reversed_offsets.safetensors");

    std::string json_header =
        R"({"tensor":{"dtype":"F32","shape":[1],"data_offsets":[100,0]}})";
    std::vector<char> data(200, 0);

    write_raw_safetensors(file_path, json_header, data);
    CHECK_THROWS_AS(load_safetensors(file_path), std::runtime_error);
  }

  SUBCASE("valid file still loads correctly") {
    std::string file_path = get_temp_file("test_valid_safetensors.safetensors");
    auto map = std::unordered_map<std::string, array>();
    map.insert({"test", array({1.0, 2.0, 3.0, 4.0})});
    save_safetensors(file_path, map);
    auto [dict, metadata] = load_safetensors(file_path);

    CHECK_EQ(dict.size(), 1);
    CHECK_EQ(dict.count("test"), 1);
    array test = dict.at("test");
    CHECK(array_equal(test, array({1.0, 2.0, 3.0, 4.0})).item<bool>());
  }

  SUBCASE("mismatched data_offsets") {
    std::string file_path = get_temp_file("test_bad_offsets.safetensors");
    std::string json_header =
        R"({"t":{"dtype":"F32","shape":[10,10],"data_offsets":[0,4]}})";
    std::vector<char> data(400, 0);

    write_raw_safetensors(file_path, json_header, data);
    CHECK_THROWS_AS(load_safetensors(file_path), std::runtime_error);
  }

  SUBCASE("bad data_offsets count") {
    std::string file_path = get_temp_file("test_bad_offsets_count.safetensors");
    std::string json_header =
        R"({"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4,8]}})";
    std::vector<char> data(4, 0);

    write_raw_safetensors(file_path, json_header, data);
    CHECK_THROWS_AS(load_safetensors(file_path), std::runtime_error);
  }

  SUBCASE("partially overlapping tensors") {
    std::string file_path = get_temp_file("test_overlap.safetensors");
    std::string json_header =
        R"({"a":{"dtype":"F32","shape":[8],"data_offsets":[0,32]},)"
        R"("b":{"dtype":"F32","shape":[8],"data_offsets":[16,48]}})";
    std::vector<char> data(48, 0);

    write_raw_safetensors(file_path, json_header, data);
    CHECK_THROWS_AS(load_safetensors(file_path), std::runtime_error);
  }

  SUBCASE("identical tensor ranges") {
    std::string file_path = get_temp_file("test_same_range.safetensors");
    std::string json_header =
        R"({"a":{"dtype":"F32","shape":[8],"data_offsets":[0,32]},)"
        R"("b":{"dtype":"F32","shape":[8],"data_offsets":[0,32]}})";
    std::vector<char> data(32, 0);

    write_raw_safetensors(file_path, json_header, data);
    CHECK_THROWS_AS(load_safetensors(file_path), std::runtime_error);
  }

  SUBCASE("nested tensor range") {
    std::string file_path = get_temp_file("test_nested_range.safetensors");
    std::string json_header =
        R"({"a":{"dtype":"F32","shape":[8],"data_offsets":[0,32]},)"
        R"("b":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}})";
    std::vector<char> data(32, 0);

    write_raw_safetensors(file_path, json_header, data);
    CHECK_THROWS_AS(load_safetensors(file_path), std::runtime_error);
  }

  SUBCASE("gap between tensors") {
    std::string file_path = get_temp_file("test_gap.safetensors");
    std::string json_header =
        R"({"a":{"dtype":"F32","shape":[8],"data_offsets":[0,32]},)"
        R"("b":{"dtype":"F32","shape":[8],"data_offsets":[48,80]}})";
    std::vector<char> data(80, 0);

    write_raw_safetensors(file_path, json_header, data);
    CHECK_THROWS_AS(load_safetensors(file_path), std::runtime_error);
  }

  SUBCASE("first tensor not at offset 0") {
    std::string file_path = get_temp_file("test_leading_gap.safetensors");
    std::string json_header =
        R"({"t":{"dtype":"F32","shape":[8],"data_offsets":[16,48]}})";
    std::vector<char> data(48, 0);

    write_raw_safetensors(file_path, json_header, data);
    CHECK_THROWS_AS(load_safetensors(file_path), std::runtime_error);
  }

  SUBCASE("data_offsets wrap around") {
    std::string file_path = get_temp_file("test_offset_wrap.safetensors");
    std::string json_header =
        R"({"t":{"dtype":"F32","shape":[8],)"
        R"("data_offsets":[18446744073709551552,18446744073709551584]}})";
    std::vector<char> data(32, 0);

    write_raw_safetensors(file_path, json_header, data);
    CHECK_THROWS_AS(load_safetensors(file_path), std::runtime_error);
  }

  SUBCASE("data_offsets end wraps around from offset 0") {
    std::string file_path = get_temp_file("test_offset_end_wrap.safetensors");
    std::string json_header =
        R"({"t":{"dtype":"F32","shape":[16,536870911,536870913],)"
        R"("data_offsets":[0,18446744073709551552]}})";
    std::vector<char> data(32, 0);

    write_raw_safetensors(file_path, json_header, data);
    CHECK_THROWS_AS(load_safetensors(file_path), std::runtime_error);
  }

  SUBCASE("key order differs from storage order") {
    std::string file_path = get_temp_file("test_key_order.safetensors");
    std::string json_header =
        R"({"a":{"dtype":"I32","shape":[2],"data_offsets":[8,16]},)"
        R"("b":{"dtype":"I32","shape":[2],"data_offsets":[0,8]}})";
    std::vector<int32_t> values = {1, 2, 3, 4};
    auto bytes = reinterpret_cast<const char*>(values.data());
    std::vector<char> data(bytes, bytes + 16);

    write_raw_safetensors(file_path, json_header, data);
    auto [dict, metadata] = load_safetensors(file_path);
    CHECK(array_equal(dict.at("a"), array({3, 4})).item<bool>());
    CHECK(array_equal(dict.at("b"), array({1, 2})).item<bool>());
  }

  SUBCASE("empty tensor with a non-empty tensor") {
    std::string file_path = get_temp_file("test_empty_tensor.safetensors");
    std::string json_header =
        R"({"a":{"dtype":"I32","shape":[2],"data_offsets":[0,8]},)"
        R"("b":{"dtype":"I32","shape":[0],"data_offsets":[0,0]}})";
    std::vector<int32_t> values = {1, 2};
    auto bytes = reinterpret_cast<const char*>(values.data());
    std::vector<char> data(bytes, bytes + 8);

    write_raw_safetensors(file_path, json_header, data);
    auto [dict, metadata] = load_safetensors(file_path);
    CHECK(array_equal(dict.at("a"), array({1, 2})).item<bool>());
    CHECK_EQ(dict.at("b").shape(), Shape{0});
  }

  SUBCASE("scalar tensor") {
    std::string file_path = get_temp_file("test_scalar.safetensors");
    std::string json_header =
        R"({"t":{"dtype":"I32","shape":[],"data_offsets":[0,4]}})";
    int32_t value = 7;
    auto bytes = reinterpret_cast<const char*>(&value);
    std::vector<char> data(bytes, bytes + 4);

    write_raw_safetensors(file_path, json_header, data);
    auto [dict, metadata] = load_safetensors(file_path);
    CHECK_EQ(dict.at("t").shape(), Shape{});
    CHECK_EQ(dict.at("t").item<int32_t>(), 7);
  }
}

TEST_CASE("test gguf") {
  std::string file_path = get_temp_file("test_arr.gguf");
  using dict = std::unordered_map<std::string, array>;
  dict original_weights = {
      {"test", array({1.0f, 2.0f, 3.0f, 4.0f})},
      {"test2", reshape(arange(6), {3, 2})}};

  {
    // Check saving loading just arrays, no metadata
    save_gguf(file_path, original_weights);
    auto [loaded_weights, loaded_metadata] = load_gguf(file_path);
    CHECK_EQ(loaded_metadata.size(), 0);
    CHECK_EQ(loaded_weights.size(), 2);
    CHECK_EQ(loaded_weights.count("test"), 1);
    CHECK_EQ(loaded_weights.count("test2"), 1);
    for (auto [k, v] : loaded_weights) {
      CHECK(array_equal(v, original_weights.at(k)).item<bool>());
    }
  }

  // Test saving and loading string metadata
  std::unordered_map<std::string, GGUFMetaData> original_metadata;
  original_metadata.insert({"test_str", "my string"});

  save_gguf(file_path, original_weights, original_metadata);
  auto [loaded_weights, loaded_metadata] = load_gguf(file_path);
  CHECK_EQ(loaded_metadata.size(), 1);
  CHECK_EQ(loaded_metadata.count("test_str"), 1);
  CHECK_EQ(std::get<std::string>(loaded_metadata.at("test_str")), "my string");

  CHECK_EQ(loaded_weights.size(), 2);
  CHECK_EQ(loaded_weights.count("test"), 1);
  CHECK_EQ(loaded_weights.count("test2"), 1);
  for (auto [k, v] : loaded_weights) {
    CHECK(array_equal(v, original_weights.at(k)).item<bool>());
  }

  std::vector<Dtype> unsupported_types = {
      bool_, uint8, uint32, uint64, int64, bfloat16, complex64};
  for (auto t : unsupported_types) {
    dict to_save = {{"test", astype(arange(5), t)}};
    CHECK_THROWS(save_gguf(file_path, to_save, original_metadata));
  }

  std::vector<Dtype> supported_types = {int8, int32, float16, float32};
  for (auto t : supported_types) {
    auto arr = astype(arange(5), t);
    dict to_save = {{"test", arr}};
    save_gguf(file_path, to_save, original_metadata);
    const auto& [loaded_weights, loaded_metadata] = load_gguf(file_path);
    CHECK(array_equal(loaded_weights.at("test"), arr).item<bool>());
  }
}

// Writes a one-tensor GGUF (name "t", ndim 1, dim 4, type F32) whose tensor
// data offset field is set verbatim to `tensor_data_offset`. Writes
// `data_bytes` bytes of tensor data, defaulting to the full four floats.
void write_raw_gguf(
    const std::string& path,
    uint64_t tensor_data_offset,
    size_t data_bytes = 4 * sizeof(float)) {
  std::ofstream out(path, std::ios::binary);
  auto u32 = [&out](uint32_t v) {
    out.write(reinterpret_cast<const char*>(&v), 4);
  };
  auto u64 = [&out](uint64_t v) {
    out.write(reinterpret_cast<const char*>(&v), 8);
  };
  out.write("GGUF", 4);
  u32(3); // version
  u64(1); // tensor_count
  u64(0); // metadata_kv_count
  u64(1); // tensor name length
  out.write("t", 1);
  u32(1); // ndim
  u64(4); // dim[0]
  u32(0); // GGUF_TYPE_F32
  u64(tensor_data_offset);
  while (out.tellp() % 32 != 0) { // default GGUF alignment
    out.put(0);
  }
  std::vector<char> data(data_bytes, 0);
  out.write(data.data(), data.size());
}

TEST_CASE("test gguf tensor data offset validation") {
  // A crafted tensor data offset must be rejected rather than turned into a
  // pointer outside the mapping. See ml-explore/mlx#4136.
  SUBCASE("valid offset loads") {
    std::string file_path = get_temp_file("test_gguf_offset_ok.gguf");
    write_raw_gguf(file_path, 0);
    auto [weights, metadata] = load_gguf(file_path);
    CHECK_EQ(weights.size(), 1);
    CHECK(array_equal(weights.at("t"), zeros({4}, float32)).item<bool>());
  }

  SUBCASE("offset past the end of the file") {
    std::string file_path = get_temp_file("test_gguf_offset_past_end.gguf");
    write_raw_gguf(file_path, 1ull << 20);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }

  SUBCASE("offset far past the end of the file") {
    std::string file_path = get_temp_file("test_gguf_offset_far_past.gguf");
    write_raw_gguf(file_path, 1ull << 40);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }

  SUBCASE("offset that overflows the data section base") {
    // Wraps back to an in-mapping address, so an end-pointer-only check would
    // silently read the wrong bytes instead of reading out of bounds.
    std::string file_path = get_temp_file("test_gguf_offset_wrap.gguf");
    write_raw_gguf(file_path, ~0ull - 8);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }

  SUBCASE("tensor extends past the end of the file") {
    // In-range offset, but the data is truncated: only the extent check
    // catches this.
    std::string file_path = get_temp_file("test_gguf_truncated.gguf");
    write_raw_gguf(file_path, 0, 4 * sizeof(float) - 1);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }

  SUBCASE("tensor starts inside the file but ends past it") {
    // A small offset, so the start is in range and only the extent decides.
    // Pins the extent check to the tensor's own start rather than to the
    // start of the data section.
    std::string file_path = get_temp_file("test_gguf_partial_overrun.gguf");
    write_raw_gguf(file_path, 8);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }

  SUBCASE("offset just past the end of the file") {
    // Only a few bytes past the end rather than far outside it, so the
    // resulting pointer is still in the mapped page and reads succeed
    // silently. Pins the offset bound to the file size exactly.
    std::string file_path = get_temp_file("test_gguf_offset_just_past.gguf");
    write_raw_gguf(file_path, 20);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }
}

// Writes a one-tensor GGUF whose tensor header carries `dims` and `type`
// verbatim, so a test can drive the dimension product independently of the
// amount of tensor data in the file. The name ends in ".weight" because the
// quantized loader derives the scales and biases names from it.
void write_raw_gguf_dims(
    const std::string& path,
    const std::vector<uint64_t>& dims,
    uint32_t type,
    size_t data_bytes) {
  std::ofstream out(path, std::ios::binary);
  auto u32 = [&out](uint32_t v) {
    out.write(reinterpret_cast<const char*>(&v), 4);
  };
  auto u64 = [&out](uint64_t v) {
    out.write(reinterpret_cast<const char*>(&v), 8);
  };
  out.write("GGUF", 4);
  u32(3); // version
  u64(1); // tensor_count
  u64(0); // metadata_kv_count
  u64(8); // tensor name length
  out.write("w.weight", 8);
  u32(dims.size());
  for (auto dim : dims) {
    u64(dim);
  }
  u32(type);
  u64(0); // tensor data offset
  while (out.tellp() % 32 != 0) { // default GGUF alignment
    out.put(0);
  }
  std::vector<char> data(data_bytes, 0);
  out.write(data.data(), data.size());
}

TEST_CASE("test gguf tensor dimension validation") {
  // The element count exists in two widths: gguflib keeps the 64 bit product in
  // tensor.num_weights, and get_shape narrows each dimension to a 32 bit
  // ShapeElem. Only the byte size is checked against the file, so dimensions
  // that make the two disagree size a buffer from one and index it with the
  // other. See ml-explore/mlx#4244.
  const uint32_t q8_0 = 8;

  SUBCASE("valid quantized tensor loads") {
    std::string file_path = get_temp_file("test_gguf_dims_ok.gguf");
    // One block of 32 weights: 2 bytes of scale plus 32 bytes of weights.
    write_raw_gguf_dims(file_path, {32}, q8_0, 34);
    auto [weights, metadata] = load_gguf(file_path);
    CHECK_EQ(weights.at("w.weight").shape(), Shape{8});
    CHECK_EQ(weights.at("w.scales").shape(), Shape{1});
    CHECK_EQ(weights.at("w.biases").shape(), Shape{1});
  }

  SUBCASE("dimension past the ShapeElem range") {
    // Narrows to a shape of 32 that no longer describes the file.
    std::string file_path = get_temp_file("test_gguf_dim_narrowed.gguf");
    write_raw_gguf_dims(file_path, {(1ull << 32) + 32}, q8_0, 34);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }

  SUBCASE("dimension that narrows to a negative shape") {
    std::string file_path = get_temp_file("test_gguf_dim_negative.gguf");
    write_raw_gguf_dims(file_path, {1ull << 31}, q8_0, 34);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }

  SUBCASE("dimension product that wraps to a small byte size") {
    // 96 * 384307168202282326 wraps to 64, so the tensor needs only 68 bytes of
    // data and passes the byte size check, while the narrowed shape
    // {1431655766, 96} still describes 2^37 elements. That drives the scales
    // element count past INT32_MAX, which is what truncates the allocation size
    // while the extractor still loops over the full count.
    std::string file_path = get_temp_file("test_gguf_dim_wrap.gguf");
    write_raw_gguf_dims(file_path, {96, 384307168202282326ull}, q8_0, 68);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }

  SUBCASE("dimension product that wraps to zero") {
    // Wraps num_weights to exactly 0, so the tensor claims no data at all.
    std::string file_path = get_temp_file("test_gguf_dim_wrap_zero.gguf");
    write_raw_gguf_dims(
        file_path,
        {(1ull << 32) + (1ull << 25),
         (1ull << 32) + (1ull << 15),
         (1ull << 32) + (1ull << 24)},
        q8_0,
        0);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }

  SUBCASE("tensor without dimensions") {
    // gguf_load_quantized indexes the last shape element unconditionally.
    std::string file_path = get_temp_file("test_gguf_no_dims.gguf");
    write_raw_gguf_dims(file_path, {}, q8_0, 0);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }
}

TEST_CASE("test gguf tensor to f16 size overflow") {
  // A non-equivalent dtype (BF16) tensor whose element count times
  // sizeof(int16_t) overflows size_t. num_weights = 2^63 makes the
  // gguf_tensor_to_f16 malloc size wrap to 0 while the dequant loop still
  // writes 2^63 elements, a heap-buffer-overflow in libc malloc.
  const uint32_t bf16 = 30;
  std::string file_path = get_temp_file("test_gguf_f16_overflow.gguf");
  write_raw_gguf_dims(file_path, {1ull << 31, 1ull << 32}, bf16, 0);
  CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
}

// Writes a metadata-only GGUF (no tensors) whose metadata KV section is
// `kv_section` verbatim, so a caller can encode values whose lengths exceed the
// file to exercise check_metadata_value_in_file(). `kv_count` must match the
// number of KV pairs encoded in `kv_section`.
void write_raw_gguf_metadata(
    const std::string& path,
    uint64_t kv_count,
    const std::vector<char>& kv_section) {
  std::ofstream out(path, std::ios::binary);
  auto u32 = [&out](uint32_t v) {
    out.write(reinterpret_cast<const char*>(&v), 4);
  };
  auto u64 = [&out](uint64_t v) {
    out.write(reinterpret_cast<const char*>(&v), 8);
  };
  out.write("GGUF", 4);
  u32(3); // version
  u64(0); // tensor_count
  u64(kv_count); // metadata_kv_count
  out.write(kv_section.data(), kv_section.size());
}

TEST_CASE("test gguf metadata value validation") {
  // A STRING/ARRAY metadata value claiming a length larger than the file must
  // be rejected rather than read past the end of the mapping. See PR #4212.

  auto append_string_kv = [](std::vector<char>& b,
                             const std::string& key,
                             uint64_t claimed_len,
                             bool write_payload) {
    auto put = [&](const void* p, size_t n) {
      b.insert(
          b.end(),
          static_cast<const char*>(p),
          static_cast<const char*>(p) + n);
    };
    uint64_t klen = key.size();
    put(&klen, 8);
    put(key.data(), key.size());
    uint32_t vt = 8; // GGUF_VALUE_TYPE_STRING
    put(&vt, 4);
    put(&claimed_len, 8);
    if (write_payload) {
      b.insert(b.end(), claimed_len, '\0');
    }
  };

  auto append_array_kv = [](std::vector<char>& b,
                            const std::string& key,
                            uint32_t elt_type,
                            uint64_t claimed_len) {
    auto put = [&](const void* p, size_t n) {
      b.insert(
          b.end(),
          static_cast<const char*>(p),
          static_cast<const char*>(p) + n);
    };
    uint64_t klen = key.size();
    put(&klen, 8);
    put(key.data(), key.size());
    uint32_t vt = 9; // GGUF_VALUE_TYPE_ARRAY
    put(&vt, 4);
    put(&elt_type, 4);
    put(&claimed_len, 8);
  };

  SUBCASE("valid empty and small strings load") {
    std::vector<char> kv;
    append_string_kv(kv, "empty", 0, false);
    append_string_kv(kv, "small", 5, true);
    std::string file_path = get_temp_file("test_gguf_meta_ok.gguf");
    write_raw_gguf_metadata(file_path, 2, kv);
    auto [weights, metadata] = load_gguf(file_path);
    CHECK(weights.empty());
    CHECK(std::get<std::string>(metadata.at("empty")) == "");
    CHECK(std::get<std::string>(metadata.at("small")) == std::string(5, '\0'));
  }

  SUBCASE("string length extends past the end of the file") {
    // Claims 100 bytes of payload, none of which are present.
    std::vector<char> kv;
    append_string_kv(kv, "s", 100, false);
    std::string file_path = get_temp_file("test_gguf_meta_str_past.gguf");
    write_raw_gguf_metadata(file_path, 1, kv);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }

  SUBCASE("string length far past the end of the file") {
    std::vector<char> kv;
    append_string_kv(kv, "s", 1ull << 40, false);
    std::string file_path = get_temp_file("test_gguf_meta_str_far.gguf");
    write_raw_gguf_metadata(file_path, 1, kv);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }

  SUBCASE("fixed-size array length extends past the end of the file") {
    // GGUF_VALUE_TYPE_UINT8 = 0; claims 2^40 elements, none present.
    std::vector<char> kv;
    append_array_kv(kv, "a", 0, 1ull << 40);
    std::string file_path = get_temp_file("test_gguf_meta_arr_past.gguf");
    write_raw_gguf_metadata(file_path, 1, kv);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }

  SUBCASE("string array element length extends past the end of the file") {
    // GGUF_VALUE_TYPE_STRING = 8; two elements, neither present.
    std::vector<char> kv;
    append_array_kv(kv, "a", 8, 2);
    std::string file_path = get_temp_file("test_gguf_meta_strarr_past.gguf");
    write_raw_gguf_metadata(file_path, 1, kv);
    CHECK_THROWS_AS(load_gguf(file_path), std::runtime_error);
  }
}

TEST_CASE("test gguf metadata at unaligned offsets") {
  std::string file_path = get_temp_file("test_unaligned_metadata.gguf");
  std::unordered_map<std::string, array> weights = {{"w", array({1.0f, 2.0f})}};
  std::unordered_map<std::string, GGUFMetaData> metadata = {
      {"a", std::string("xyz")},
      {"bcd", std::vector<std::string>{"e", "fgh", "ij"}},
      {"efghi", array(7)},
      {"jkl", array({1, -2, 3})},
      {"m", array({1.5f, -2.5f})},
      {"nopqr", astype(array({1, 2, 3}), uint64)},
      {"stu", astype(array({-4, 5}), int16)},
      {"v", astype(array({6, 7, 8}), uint8)},
      {"wxyzw", array({true, false, true})}};
  save_gguf(file_path, weights, metadata);

  auto [loaded_weights, loaded_metadata] = load_gguf(file_path);
  CHECK_EQ(loaded_metadata.size(), metadata.size());
  CHECK_EQ(std::get<std::string>(loaded_metadata.at("a")), "xyz");
  const std::vector<std::string> expected_bcd = {"e", "fgh", "ij"};
  const auto& bcd =
      std::get<std::vector<std::string>>(loaded_metadata.at("bcd"));
  REQUIRE_EQ(bcd.size(), expected_bcd.size());
  for (size_t i = 0; i < bcd.size(); ++i) {
    CHECK_EQ(bcd[i], expected_bcd[i]);
  }
  CHECK_EQ(std::get<array>(loaded_metadata.at("efghi")).item<int>(), 7);
  for (auto key : {"jkl", "m", "nopqr", "stu", "v", "wxyzw"}) {
    CAPTURE(key);
    const auto& expected = std::get<array>(metadata.at(key));
    const auto& loaded = std::get<array>(loaded_metadata.at(key));
    CHECK_EQ(loaded.dtype(), expected.dtype());
    CHECK(array_equal(loaded, expected).item<bool>());
  }
}

TEST_CASE("test gguf metadata") {
  std::string file_path = get_temp_file("test_arr.gguf");
  using dict = std::unordered_map<std::string, array>;
  dict original_weights = {
      {"test", array({1.0f, 2.0f, 3.0f, 4.0f})},
      {"test2", reshape(arange(6), {3, 2})}};

  // Scalar array
  {
    std::unordered_map<std::string, GGUFMetaData> original_metadata;
    original_metadata.insert({"test_arr", array(1.0)});
    save_gguf(file_path, original_weights, original_metadata);

    auto [loaded_weights, loaded_metadata] = load_gguf(file_path);
    CHECK_EQ(loaded_metadata.size(), 1);
    CHECK_EQ(loaded_metadata.count("test_arr"), 1);

    auto arr = std::get<array>(loaded_metadata.at("test_arr"));
    CHECK_EQ(arr.item<float>(), 1.0f);
  }

  // 1D Array
  {
    std::unordered_map<std::string, GGUFMetaData> original_metadata;
    auto arr = array({1.0, 2.0});
    original_metadata.insert({"test_arr", arr});
    save_gguf(file_path, original_weights, original_metadata);

    auto [loaded_weights, loaded_metadata] = load_gguf(file_path);
    CHECK_EQ(loaded_metadata.size(), 1);
    CHECK_EQ(loaded_metadata.count("test_arr"), 1);

    auto loaded_arr = std::get<array>(loaded_metadata.at("test_arr"));
    CHECK(array_equal(arr, loaded_arr).item<bool>());

    // Preserves dims
    arr = array({1.0});
    original_metadata["test_arr"] = arr;
    save_gguf(file_path, original_weights, original_metadata);

    std::tie(loaded_weights, loaded_metadata) = load_gguf(file_path);
    CHECK_EQ(loaded_metadata.size(), 1);
    CHECK_EQ(loaded_metadata.count("test_arr"), 1);

    loaded_arr = std::get<array>(loaded_metadata.at("test_arr"));
    CHECK(array_equal(arr, loaded_arr).item<bool>());
  }

  // 1D int64 array with negative values
  {
    std::unordered_map<std::string, GGUFMetaData> original_metadata;
    auto arr = array({static_cast<int64_t>(-1)}, int64);
    original_metadata.insert({"test_arr", arr});
    save_gguf(file_path, original_weights, original_metadata);
    auto [loaded_weights, loaded_metadata] = load_gguf(file_path);
    CHECK(array_equal(arr, std::get<array>(loaded_metadata.at("test_arr")))
              .item<bool>());
  }

  // > 1D array throws
  {
    std::unordered_map<std::string, GGUFMetaData> original_metadata;
    original_metadata.insert({"test_arr", array({1.0}, {1, 1})});
    CHECK_THROWS(save_gguf(file_path, original_weights, original_metadata));
  }

  // empty array throws
  {
    std::unordered_map<std::string, GGUFMetaData> original_metadata;
    original_metadata.insert({"test_arr", array({})});
    CHECK_THROWS(save_gguf(file_path, original_weights, original_metadata));
  }

  // vector of string
  {
    std::unordered_map<std::string, GGUFMetaData> original_metadata;
    std::vector<std::string> data = {"data1", "data2", "data1234"};
    original_metadata.insert({"meta", data});
    save_gguf(file_path, original_weights, original_metadata);

    auto [loaded_weights, loaded_metadata] = load_gguf(file_path);
    CHECK_EQ(loaded_metadata.size(), 1);
    CHECK_EQ(loaded_metadata.count("meta"), 1);
    auto& strs = std::get<std::vector<std::string>>(loaded_metadata["meta"]);
    CHECK_EQ(strs.size(), 3);
    for (int i = 0; i < strs.size(); ++i) {
      CHECK_EQ(strs[i], data[i]);
    }
  }

  // vector of string, string, scalar, and array
  {
    std::unordered_map<std::string, GGUFMetaData> original_metadata;
    std::vector<std::string> data = {"data1", "data2", "data1234"};
    original_metadata.insert({"meta1", data});
    original_metadata.insert({"meta2", array(2.5)});
    original_metadata.insert({"meta3", array({1, 2, 3})});
    original_metadata.insert({"meta4", "last"});
    save_gguf(file_path, original_weights, original_metadata);

    auto [loaded_weights, loaded_metadata] = load_gguf(file_path);
    CHECK_EQ(loaded_metadata.size(), 4);
    auto& strs = std::get<std::vector<std::string>>(loaded_metadata["meta1"]);
    CHECK_EQ(strs.size(), 3);
    for (int i = 0; i < strs.size(); ++i) {
      CHECK_EQ(strs[i], data[i]);
    }
    auto& arr = std::get<array>(loaded_metadata["meta2"]);
    CHECK_EQ(arr.item<float>(), 2.5);

    arr = std::get<array>(loaded_metadata["meta3"]);
    CHECK(array_equal(arr, array({1, 2, 3})).item<bool>());

    auto& str = std::get<std::string>(loaded_metadata["meta4"]);
    CHECK_EQ(str, "last");
  }
}

TEST_CASE("test single array serialization") {
  // Basic test
  {
    auto a = random::uniform(-5.f, 5.f, {2, 5, 12}, float32);

    std::string file_path = get_temp_file("test_arr.npy");

    save(file_path, a);
    auto b = load(file_path);

    CHECK_EQ(a.dtype(), b.dtype());
    CHECK_EQ(a.shape(), b.shape());
    CHECK(array_equal(a, b).item<bool>());
  }

  // Other shapes
  {
    auto a = random::uniform(
        -5.f,
        5.f,
        {
            1,
        },
        float32);

    std::string file_path = get_temp_file("test_arr_0.npy");

    save(file_path, a);
    auto b = load(file_path);

    CHECK_EQ(a.dtype(), b.dtype());
    CHECK_EQ(a.shape(), b.shape());
    CHECK(array_equal(a, b).item<bool>());
  }

  {
    auto a = random::uniform(
        -5.f,
        5.f,
        {
            46,
        },
        float32);

    std::string file_path = get_temp_file("test_arr_1.npy");

    save(file_path, a);
    auto b = load(file_path);

    CHECK_EQ(a.dtype(), b.dtype());
    CHECK_EQ(a.shape(), b.shape());
    CHECK(array_equal(a, b).item<bool>());
  }

  {
    auto a = random::uniform(-5.f, 5.f, {5, 2, 1, 3, 4}, float32);

    std::string file_path = get_temp_file("test_arr_2.npy");

    save(file_path, a);
    auto b = load(file_path);

    CHECK_EQ(a.dtype(), b.dtype());
    CHECK_EQ(a.shape(), b.shape());
    CHECK(array_equal(a, b).item<bool>());
  }
}
