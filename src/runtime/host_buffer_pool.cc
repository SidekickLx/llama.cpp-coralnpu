// SPDX-License-Identifier: MIT
#include "host_buffer_pool.h"
#include "memory_trace.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace coral::runtime {
TensorResult::TensorResult(std::shared_ptr<detail::HostBufferPool> owner,
                           std::vector<float> storage, std::size_t size)
    : owner_(std::move(owner)), storage_(std::move(storage)), size_(size) {}
TensorResult::~TensorResult() {
    Release();
}
TensorResult::TensorResult(TensorResult &&other) noexcept
    : owner_(std::move(other.owner_)), storage_(std::move(other.storage_)),
      size_(std::exchange(other.size_, 0)) {}
TensorResult &TensorResult::operator=(TensorResult &&other) noexcept {
    if (this != &other) {
        Release();
        owner_ = std::move(other.owner_);
        storage_ = std::move(other.storage_);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}
void TensorResult::Release() noexcept {
    if (owner_)
        owner_->Return(std::move(storage_));
    owner_.reset();
    size_ = 0;
}
void TensorResult::Crop(std::size_t count) {
    if (count > size_)
        throw std::invalid_argument("cannot grow a result lease");
    size_ = count;
}
std::vector<float> TensorResult::TakeVector() && {
    storage_.resize(size_);
    if (owner_)
        owner_->Detach(storage_.capacity());
    owner_.reset();
    size_ = 0;
    return std::move(storage_);
}
namespace detail {
HostBufferPool::HostBufferPool(std::size_t idle_limit) : idle_limit_(idle_limit) {
    if (idle_limit > (1ull << 30))
        throw std::invalid_argument("host pool limit exceeds 1 GiB");
    // Returning a lease never allocates metadata and cannot throw.
    idle_.reserve(64);
}
TensorResult HostBufferPool::Acquire(std::size_t count, const char *allocation_event,
                                     const char *reuse_event) {
    if (closed_)
        throw std::runtime_error("host buffer pool is closed");
    if (!count || count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::invalid_argument("invalid host buffer size");
    auto owner = shared_from_this();
    std::size_t match = idle_.size();
    for (std::size_t i = 0; i < idle_.size(); ++i) {
        if (idle_[i].capacity() >= count &&
            (match == idle_.size() || idle_[i].capacity() < idle_[match].capacity()))
            match = i;
    }
    std::vector<float> storage;
    const bool reused = match != idle_.size();
    if (reused) {
        storage = std::move(idle_[match]);
        stats_.idle_bytes -= storage.capacity() * sizeof(float);
        idle_.erase(idle_.begin() + match);
    }
    const auto previous_size = storage.size();
    storage.resize(count);
    // Every checkout initializes its full logical range. In particular a
    // smaller M cannot inherit a previous padding tail or partial output.
    // resize already initializes newly added elements.
    std::fill(storage.begin(), storage.begin() + std::min(previous_size, count), 0.0f);
    const auto bytes = storage.capacity() * sizeof(float);
    ++stats_.requests;
    if (reused)
        ++stats_.reuses;
    else
        ++stats_.allocations;
    stats_.leased_bytes += bytes;
    stats_.leased_peak_bytes = std::max(stats_.leased_peak_bytes, stats_.leased_bytes);
    memory::Event(reused ? reuse_event : allocation_event, count * sizeof(float));
    return TensorResult(std::move(owner), std::move(storage), count);
}
void HostBufferPool::Return(std::vector<float> storage) noexcept {
    const auto bytes = storage.capacity() * sizeof(float);
    stats_.leased_bytes -= bytes;
    if (closed_ || !bytes || bytes > idle_limit_)
        return;
    while (!idle_.empty() && (stats_.idle_bytes + bytes > idle_limit_ || idle_.size() == 64)) {
        stats_.idle_bytes -= idle_.front().capacity() * sizeof(float);
        idle_.erase(idle_.begin());
    }
    stats_.idle_bytes += bytes;
    stats_.idle_peak_bytes = std::max(stats_.idle_peak_bytes, stats_.idle_bytes);
    idle_.push_back(std::move(storage));
}
void HostBufferPool::Detach(std::size_t capacity) noexcept {
    stats_.leased_bytes -= capacity * sizeof(float);
    ++stats_.detached;
}
void HostBufferPool::Close() noexcept {
    closed_ = true;
    idle_.clear();
    stats_.idle_bytes = 0;
}
} // namespace detail
} // namespace coral::runtime
