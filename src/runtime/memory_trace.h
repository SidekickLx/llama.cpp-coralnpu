// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>
struct iree_hal_allocator_t;
struct iree_hal_buffer_view_t;
struct iree_vm_list_t;

namespace coral::runtime::memory {
// Diagnostic-only, single-host-thread tracing. No host addresses or tensor
// values are written. IDs are process-local, not persistent cache keys.
#ifdef CORAL_MEMORY_TRACE
void Residency(const char *reason, std::uint64_t owner, std::uint64_t identity, std::uint64_t current,
               std::uint64_t peak, std::uint64_t budget) noexcept;
bool Enabled() noexcept;
void Event(const char *kind, std::size_t bytes) noexcept;
void BeginOutputSync(const void *data, std::size_t bytes) noexcept;
void EndOutputSync() noexcept;
void Device(const void *identity) noexcept;
void Label(const char *name, std::size_t length) noexcept;
class Call {
  public:
    Call(const char *kind, std::size_t rows, std::size_t cols,
         iree_vm_list_t *inputs, iree_hal_allocator_t *allocator, const void *owner) noexcept;
    ~Call();
    void Output(iree_hal_buffer_view_t *view) noexcept;
    void Complete() noexcept { completed_ = true; }
  private:
    iree_hal_allocator_t *allocator_;
    bool completed_ = false;
};
#else
inline void Residency(const char *, std::uint64_t, std::uint64_t, std::uint64_t,
                      std::uint64_t, std::uint64_t) noexcept {}
inline bool Enabled() noexcept { return false; }
inline void Event(const char *, std::size_t) noexcept {}
inline void BeginOutputSync(const void *, std::size_t) noexcept {}
inline void EndOutputSync() noexcept {}
inline void Device(const void *) noexcept {}
inline void Label(const char *, std::size_t) noexcept {}
class Call {
  public:
    Call(const char *, std::size_t, std::size_t,
         iree_vm_list_t *, iree_hal_allocator_t *, const void *) noexcept {}
    void Output(iree_hal_buffer_view_t *) noexcept {}
    void Complete() noexcept {}
};
#endif
} // namespace coral::runtime::memory
