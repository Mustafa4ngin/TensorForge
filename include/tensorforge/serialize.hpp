#pragma once

#include "tensorforge/tensor.hpp"
#include <string>
#include <fstream>
#include <vector>
#include <map>

namespace tf {

// Binary serialization format:
// Header: "TFRG" (4 bytes magic)
// Version: uint32 (4 bytes)
// DType: uint8 (1 byte)
// NDim: uint32 (4 bytes)
// Dims: uint64 * NDim
// Data: float * numel

void save_tensor(const Tensor& tensor, const std::string& path);
Tensor load_tensor(const std::string& path);

// Save/load multiple tensors as a dictionary
void save_tensors(const std::map<std::string, Tensor>& tensors,
                  const std::string& path);
std::map<std::string, Tensor> load_tensors(const std::string& path);

// CSV export for debugging
void to_csv(const Tensor& tensor, const std::string& path);

// Human-readable text dump
std::string tensor_info(const Tensor& tensor);

} // namespace tf
