#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>
namespace dmuon_comm {
struct OwnerSegment { size_t offset; size_t bytes; int owner_rank; };
inline std::vector<OwnerSegment> owner_layout(size_t bytes, int owner_count, int n_ranks, bool packed) {
  std::vector<OwnerSegment> segments;
  if (owner_count <= 0 || bytes == 0 || n_ranks <= 0) return segments;
  const int count = static_cast<int>(std::min<size_t>(owner_count, bytes));
  size_t weight_sum = 0;
  for (int i = 0; i < count; ++i) weight_sum += 1 + i % 3;
  size_t cursor = 0, accum = 0;
  for (int i = 0; i < count; ++i) {
    accum += 1 + i % 3;
    size_t end = i + 1 == count ? bytes : bytes * accum / weight_sum;
    end = std::min(bytes, end & ~size_t(15));
    if (i + 1 == count) end = bytes;
    if (end <= cursor) end = std::min(bytes, cursor + 1);
    segments.push_back({cursor, end - cursor,
        packed ? i % n_ranks : static_cast<int>((static_cast<long long>(i) * n_ranks) / count)});
    cursor = end;
    if (cursor >= bytes) break;
  }
  return segments;
}
}  // namespace dmuon_comm
