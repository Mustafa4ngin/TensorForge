#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <ostream>

namespace tf {

enum class DType : uint8_t {
    Float32 = 0,
    Float64 = 1,
    Int32   = 2,
    Int64   = 3,
};

inline size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::Float32: return 4;
        case DType::Float64: return 8;
        case DType::Int32:   return 4;
        case DType::Int64:   return 8;
    }
    throw std::invalid_argument("Unknown dtype");
}

inline std::string dtype_name(DType dt) {
    switch (dt) {
        case DType::Float32: return "float32";
        case DType::Float64: return "float64";
        case DType::Int32:   return "int32";
        case DType::Int64:   return "int64";
    }
    return "unknown";
}

inline bool dtype_is_floating(DType dt) {
    return dt == DType::Float32 || dt == DType::Float64;
}

inline bool dtype_is_integer(DType dt) {
    return dt == DType::Int32 || dt == DType::Int64;
}

inline std::ostream& operator<<(std::ostream& os, DType dt) {
    return os << dtype_name(dt);
}

} // namespace tf
