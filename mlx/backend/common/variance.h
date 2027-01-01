#pragma once

#include "mlx/primitives.h"

namespace mlx::core {

class Variance : public UnaryPrimitive {
 public:
  explicit Variance(Stream s, int ddof) : UnaryPrimitive(s), ddof_(ddof) {}

  void eval_cpu(const std::vector<array>& inputs, array& out) override;
  void eval_gpu(const std::vector<array>& inputs, array& out) override;
  DEFINE_NAME(Variance)

 private:
  int ddof_;
};

} // namespace mlx::core
