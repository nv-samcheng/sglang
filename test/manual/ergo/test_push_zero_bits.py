"""Host-only checks of the push Lamport wire helpers. No CUDA or model required."""

import subprocess
import tempfile
import unittest
from pathlib import Path

JIT = Path(__file__).resolve().parents[3] / "python/sglang/kernels/jit"
DIST = JIT / "include/sgl_kernel/distributed"

PRELUDE = """
#include <array>
#include <cassert>
#include <cstdint>
#include <type_traits>
#define SGL_DEVICE
template <class T> struct FloatTrait {
  static constexpr uint32_t kNegZero = sizeof(T) == 4 ? 0x80000000u : 0x8000u;
};
"""

MAIN = """
using Packet = std::array<uint32_t, 4>;

template <class T>
void check() {
  using Wire = LamportTrait<T, 16 / sizeof(T), 4>;
  auto verify = [](const Packet& raw) {
    auto wire = raw;
    Wire::encode_payload(wire.data());
    assert(!Wire::has_pos_zero(wire.data()));
    for (uint32_t mask = 0; mask < 16; ++mask) {
      auto reg = wire;
      for (int i = 0; i < 4; ++i)
        if (mask & (1u << i)) reg[i] = 0;
      assert(Wire::poll_payload(reg.data()) == (mask != 0));
      if (!mask) {
        for (int i = 0; i < 4; ++i)
          assert(reg[i] == (raw[i] == 0x7f827f82u ? 0x7fc27fc2u : raw[i]));
      }
    }
    Wire::fill_pos_zero(wire.data());
    assert(wire == Packet{});
  };
  verify({0u, 0x8000u, 0x80000000u, 0x80008000u});
  verify({0x7f827f82u, 0x7fc27fc2u, 0xffffffffu, 0u});
  verify({0x7f800000u, 0xff800000u, 0x7f807f80u, 0xff80ff80u});
  verify({0x7f800001u, 0x7f817f81u, 0x00010001u, 0u});
  for (uint32_t x = 0; x < 65536; ++x)
    verify({x, x << 16, x | (x << 16), x | ((65535 - x) << 16)});
}

int main() {
  check<uint16_t>();
  check<float>();
}
"""


class TestPushZeroBits(unittest.TestCase):
    def test_lamport_trait(self):
        header = (DIST / "communicator.cuh").read_text()
        start = header.rindex("template <", 0, header.index("struct LamportTrait {"))
        end = header.index("\n};", start) + 3
        source = PRELUDE + header[start:end] + MAIN
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "push_zero"
            subprocess.run(
                ["c++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", exe],
                input=source,
                text=True,
                check=True,
            )
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
