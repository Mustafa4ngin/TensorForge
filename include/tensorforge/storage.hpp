#pragma once

#include "tensorforge/dtype.hpp"
#include <cstddef>
#include <memory>
#include <cstring>
#include <stdexcept>

namespace tf {

class Storage {
public:
    Storage() : size_bytes_(0), dtype_(DType::Float32) {}
    Storage(size_t num_elements, DType dtype);

    void* raw();
    const void* raw() const;

    template <typename T>
    T* data() {
        return static_cast<T*>(raw());
    }

    template <typename T>
    const T* data() const {
        return static_cast<const T*>(raw());
    }

    size_t size_bytes() const;
    size_t num_elements() const;
    DType dtype() const;

    Storage clone() const;
    void fill_zero();

    bool is_valid() const;

private:
    std::shared_ptr<uint8_t> data_;
    size_t size_bytes_;
    DType dtype_;
};

} // namespace tf
