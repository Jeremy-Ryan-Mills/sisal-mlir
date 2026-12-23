#pragma once

namespace sisal {
// The device kernel's LocalSize and the host dispatch must agree.
inline constexpr int mapWorkgroupSize = 128;
} // namespace sisal
