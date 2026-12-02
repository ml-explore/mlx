// Copyright © 2024 Apple Inc.

#include <algorithm>
#include <cassert>
#include <type_traits>

#include "mlx/backend/common/hadamard.h"
#include "mlx/backend/cpu/copy.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/primitives.h"

namespace mlx::core {

// n = 2^k component
static void hadamard_n(float* acc, int n, int m, float scale) {
  for (int b = 0; b < m; b++) {
    auto data_ptr = acc + size_t(b) * n;
    int h = 1;
    int n_over_2 = n / 2;
    while (h < n) {
      for (int i = 0; i < n / 2; i++) {
        int k = i & (h - 1);
        int j = ((i - k) << 1) + k;
        float x = *(data_ptr + j);
        float y = *(data_ptr + j + h);
        *(data_ptr + j) = x + y;
        *(data_ptr + j + h) = x - y;
        if (h == n_over_2) {
          *(data_ptr + j) *= scale;
          *(data_ptr + j + h) *= scale;
        }
      }
      h <<= 1;
    }
  }
}

static std::vector<bool> hadamard_signs(int m) {
  if (m == 1) {
    return {};
  }
  auto h_matrices = hadamard_matrices();
  auto& matrix = h_matrices[m];
  auto start = 1;
  auto end = matrix.find('\n', start);
  std::vector<bool> hmat_vec;
  while (end != std::string_view::npos) {
    auto row = matrix.substr(start, end - start);
    for (int i = 0; i < row.length(); i++) {
      hmat_vec.push_back(row[i] == '+');
    }
    start = end + 1;
    end = matrix.find('\n', start);
  }

  return hmat_vec;
}

// m component
template <typename T>
static void hadamard_m(
    const float* acc,
    T* out,
    int n,
    int m,
    float scale,
    const std::vector<bool>& hmat_vec) {
  for (int i = 0; i < n; i++) {
    std::vector<float> sums(m);
    for (int j = 0; j < m; j++) {
      for (int k = 0; k < m; k++) {
        float x = acc[i + k * n];
        if (hmat_vec[k + j * m]) {
          sums[j] += x;
        } else {
          sums[j] -= x;
        }
      }
    }
    for (int j = 0; j < m; j++) {
      out[i + j * n] = sums[j] * scale;
    }
  }
}

static float* hadamard_accumulator(int length, cpu::CommandEncoder& encoder) {
  array acc({length}, float32, nullptr, {});
  acc.set_data(allocator::malloc(acc.nbytes()));
  encoder.add_temporary(acc);
  encoder.set_input_array(acc);
  return acc.data<float>();
}

template <typename T>
static void hadamard_row(
    float* work,
    T* row,
    int n,
    int m,
    float scale,
    const std::vector<bool>& signs) {
  hadamard_n(work, n, m, m > 1 ? 1.0f : scale);
  if (m > 1) {
    hadamard_m(work, row, n, m, scale, signs);
  } else if constexpr (!std::is_same_v<T, float>) {
    std::copy_n(work, n, row);
  }
}

template <typename T>
void hadamard(array& out, int n, int m, float scale, Stream stream) {
  auto& encoder = cpu::get_command_encoder(stream);
  encoder.set_output_array(out);
  auto out_ptr = out.data<T>();
  auto width = out.shape(-1);
  auto size = out.size();
  if constexpr (std::is_same_v<T, float>) {
    encoder.dispatch([out_ptr, size, width, n, m, scale]() {
      auto signs = hadamard_signs(m);
      for (size_t offset = 0; offset < size; offset += width) {
        auto row = out_ptr + offset;
        hadamard_row(row, row, n, m, scale, signs);
      }
    });
  } else {
    auto scratch = hadamard_accumulator(width, encoder);
    encoder.dispatch([out_ptr, scratch, size, width, n, m, scale]() {
      auto signs = hadamard_signs(m);
      for (size_t offset = 0; offset < size; offset += width) {
        auto row = out_ptr + offset;
        std::copy_n(row, width, scratch);
        hadamard_row(scratch, row, n, m, scale, signs);
      }
    });
  }
}

void Hadamard::eval_cpu(const std::vector<array>& inputs, array& out) {
  assert(inputs.size() == 1);
  auto& in = inputs[0];

  // Copy input to output
  if (in.flags().row_contiguous && in.is_donatable()) {
    out.copy_shared_buffer(in);
  } else {
    copy_cpu(
        in,
        out,
        in.flags().row_contiguous ? CopyType::Vector : CopyType::General,
        stream());
  }

  int axis = out.ndim() - 1;
  auto [n, m] = decompose_hadamard(out.shape(axis));

  switch (in.dtype()) {
    case float32:
      return hadamard<float>(out, n, m, scale_, stream());
    case float16:
      return hadamard<float16_t>(out, n, m, scale_, stream());
    case bfloat16:
      return hadamard<bfloat16_t>(out, n, m, scale_, stream());
    default:
      throw std::invalid_argument("[hadamard] Unsupported type.");
  }
}

} // namespace mlx::core
