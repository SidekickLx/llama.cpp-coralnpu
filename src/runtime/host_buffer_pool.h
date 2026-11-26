// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace coral::runtime {
namespace detail {
class HostBufferPool;
}
struct HostPoolStats {
    std::uint64_t requests = 0, allocations = 0, reuses = 0, detached = 0;
    std::uint64_t leased_bytes = 0, leased_peak_bytes = 0;
    std::uint64_t idle_bytes = 0, idle_peak_bytes = 0;
};

// Exclusive, movable ownership of a host result. Holding this value prevents
// reuse of its storage. It retains only the host pool, not the VM or simulator.
// All access/release operations obey the runtime's single-host-thread contract.
class TensorResult {
  public:
    TensorResult() = default;
    ~TensorResult();
    TensorResult(TensorResult &&) noexcept;
    TensorResult &operator=(TensorResult &&) noexcept;
    TensorResult(const TensorResult &) = delete;
    TensorResult &operator=(const TensorResult &) = delete;
    float *data() noexcept {
        return storage_.data();
    }
    const float *data() const noexcept {
        return storage_.data();
    }
    std::size_t size() const noexcept {
        return size_;
    }
    void Crop(std::size_t count);
    // Transfer storage to the legacy owning-vector API, without another copy.
    // Detached storage is no longer retained/accounted for by the pool.
    std::vector<float> TakeVector() &&;

  private:
    friend class detail::HostBufferPool;
    TensorResult(std::shared_ptr<detail::HostBufferPool>, std::vector<float>, std::size_t);
    void Release() noexcept;
    std::shared_ptr<detail::HostBufferPool> owner_;
    std::vector<float> storage_;
    std::size_t size_ = 0;
};

namespace detail {
// A bounded free-list of standard owning vectors, not a new raw-memory
// allocator. Outstanding leases can exceed the idle-cache byte limit.
class HostBufferPool : public std::enable_shared_from_this<HostBufferPool> {
  public:
    explicit HostBufferPool(std::size_t idle_limit);
    TensorResult Acquire(std::size_t elements, const char *allocation_event,
                         const char *reuse_event);
    HostPoolStats stats() const noexcept {
        return stats_;
    }
    void Close() noexcept; // Drop idle storage; late leases release normally.
  private:
    friend class coral::runtime::TensorResult;
    void Return(std::vector<float> storage) noexcept;
    void Detach(std::size_t capacity) noexcept;
    const std::size_t idle_limit_;
    bool closed_ = false;
    HostPoolStats stats_;
    std::vector<std::vector<float>> idle_;
};
} // namespace detail
} // namespace coral::runtime
