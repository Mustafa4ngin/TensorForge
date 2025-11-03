#include "test_framework.hpp"
#include "tensorforge/tensor_ops.hpp"
#include "tensorforge/ops.hpp"

using namespace tf;

// ============== cat ==============

TEST(cat_axis0) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor b = Tensor::from_vector({5, 6, 7, 8}, {2, 2});
    Tensor c = cat({a, b}, 0);
    ASSERT_EQ(c.dim(0), size_t(4));
    ASSERT_EQ(c.dim(1), size_t(2));
    ASSERT_NEAR(c.at({0,0}), 1.0f, 1e-5);
    ASSERT_NEAR(c.at({2,0}), 5.0f, 1e-5);
    ASSERT_NEAR(c.at({3,1}), 8.0f, 1e-5);
}

TEST(cat_axis1) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor b = Tensor::from_vector({5, 6, 7, 8}, {2, 2});
    Tensor c = cat({a, b}, 1);
    ASSERT_EQ(c.dim(0), size_t(2));
    ASSERT_EQ(c.dim(1), size_t(4));
    ASSERT_NEAR(c.at({0,2}), 5.0f, 1e-5);
    ASSERT_NEAR(c.at({1,3}), 8.0f, 1e-5);
}

TEST(cat_three_tensors) {
    Tensor a = Tensor::ones({2, 3});
    Tensor b = Tensor::full({1, 3}, 2.0f);
    Tensor c = Tensor::full({3, 3}, 3.0f);
    Tensor r = cat({a, b, c}, 0);
    ASSERT_EQ(r.dim(0), size_t(6));
    ASSERT_NEAR(r.at({0,0}), 1.0f, 1e-5);
    ASSERT_NEAR(r.at({2,0}), 2.0f, 1e-5);
    ASSERT_NEAR(r.at({3,0}), 3.0f, 1e-5);
}

TEST(cat_1d) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({4, 5}, {2});
    Tensor c = cat({a, b}, 0);
    ASSERT_EQ(c.numel(), size_t(5));
    ASSERT_NEAR(c.at_flat(3), 4.0f, 1e-5);
}

// ============== stack ==============

TEST(stack_axis0) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({4, 5, 6}, {3});
    Tensor c = stack({a, b}, 0);
    ASSERT_EQ(c.ndim(), size_t(2));
    ASSERT_EQ(c.dim(0), size_t(2));
    ASSERT_EQ(c.dim(1), size_t(3));
    ASSERT_NEAR(c.at({0,0}), 1.0f, 1e-5);
    ASSERT_NEAR(c.at({1,2}), 6.0f, 1e-5);
}

TEST(stack_axis1) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = Tensor::from_vector({4, 5, 6}, {3});
    Tensor c = stack({a, b}, 1);
    ASSERT_EQ(c.dim(0), size_t(3));
    ASSERT_EQ(c.dim(1), size_t(2));
    ASSERT_NEAR(c.at({0,0}), 1.0f, 1e-5);
    ASSERT_NEAR(c.at({0,1}), 4.0f, 1e-5);
}

// ============== split / chunk ==============

TEST(split_equal) {
    Tensor a = Tensor::from_vector({1,2,3,4,5,6}, {6});
    auto parts = split(a, size_t(3), 0);
    ASSERT_EQ(parts.size(), size_t(3));
    ASSERT_EQ(parts[0].numel(), size_t(2));
    ASSERT_NEAR(parts[0].at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(parts[1].at_flat(0), 3.0f, 1e-5);
    ASSERT_NEAR(parts[2].at_flat(0), 5.0f, 1e-5);
}

TEST(split_sizes) {
    Tensor a = Tensor::from_vector({1,2,3,4,5,6}, {6});
    auto parts = split(a, std::vector<size_t>{1, 2, 3}, 0);
    ASSERT_EQ(parts.size(), size_t(3));
    ASSERT_EQ(parts[0].numel(), size_t(1));
    ASSERT_EQ(parts[1].numel(), size_t(2));
    ASSERT_EQ(parts[2].numel(), size_t(3));
}

TEST(chunk_even) {
    Tensor a = Tensor::from_vector({1,2,3,4,5,6}, {6});
    auto parts = chunk(a, 3, 0);
    ASSERT_EQ(parts.size(), size_t(3));
    ASSERT_EQ(parts[0].numel(), size_t(2));
}

TEST(chunk_uneven) {
    Tensor a = Tensor::from_vector({1,2,3,4,5}, {5});
    auto parts = chunk(a, 3, 0);
    ASSERT_EQ(parts.size(), size_t(3));
    ASSERT_EQ(parts[0].numel(), size_t(2));
    ASSERT_EQ(parts[1].numel(), size_t(2));
    ASSERT_EQ(parts[2].numel(), size_t(1));
}

// ============== narrow ==============

TEST(narrow_basic) {
    Tensor a = Tensor::from_vector({1,2,3,4,5,6}, {2, 3});
    Tensor b = narrow(a, 1, 1, 2);
    ASSERT_EQ(b.dim(0), size_t(2));
    ASSERT_EQ(b.dim(1), size_t(2));
    ASSERT_NEAR(b.at({0,0}), 2.0f, 1e-5);
    ASSERT_NEAR(b.at({0,1}), 3.0f, 1e-5);
    ASSERT_NEAR(b.at({1,0}), 5.0f, 1e-5);
}

// ============== gather / scatter ==============

TEST(gather_basic) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor idx = Tensor::from_vector({0, 0, 1, 0}, {2, 2});
    Tensor result = gather(a, 1, idx);
    ASSERT_NEAR(result.at({0,0}), 1.0f, 1e-5); // row0, col0
    ASSERT_NEAR(result.at({0,1}), 1.0f, 1e-5); // row0, col0
    ASSERT_NEAR(result.at({1,0}), 4.0f, 1e-5); // row1, col1
    ASSERT_NEAR(result.at({1,1}), 3.0f, 1e-5); // row1, col0
}

TEST(index_select_basic) {
    Tensor a = Tensor::from_vector({1,2,3,4,5,6,7,8,9}, {3, 3});
    Tensor idx = Tensor::from_vector({0, 2}, {2});
    Tensor result = index_select(a, 0, idx);
    ASSERT_EQ(result.dim(0), size_t(2));
    ASSERT_EQ(result.dim(1), size_t(3));
    ASSERT_NEAR(result.at({0,0}), 1.0f, 1e-5);
    ASSERT_NEAR(result.at({1,0}), 7.0f, 1e-5);
}

// ============== masked_select / masked_fill ==============

TEST(masked_select_basic) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5}, {5});
    Tensor mask = Tensor::from_vector({1, 0, 1, 0, 1}, {5});
    Tensor result = masked_select(a, mask);
    ASSERT_EQ(result.numel(), size_t(3));
    ASSERT_NEAR(result.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(result.at_flat(1), 3.0f, 1e-5);
    ASSERT_NEAR(result.at_flat(2), 5.0f, 1e-5);
}

TEST(masked_fill_basic) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5}, {5});
    Tensor mask = Tensor::from_vector({0, 1, 0, 1, 0}, {5});
    Tensor result = masked_fill(a, mask, -1.0f);
    ASSERT_NEAR(result.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(result.at_flat(1), -1.0f, 1e-5);
    ASSERT_NEAR(result.at_flat(3), -1.0f, 1e-5);
}

// ============== repeat / tile ==============

TEST(repeat_basic) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = repeat(a, {3});
    ASSERT_EQ(b.numel(), size_t(9));
    ASSERT_NEAR(b.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(b.at_flat(3), 1.0f, 1e-5);
    ASSERT_NEAR(b.at_flat(6), 1.0f, 1e-5);
}

TEST(repeat_2d) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor b = repeat(a, {2, 3});
    ASSERT_EQ(b.dim(0), size_t(4));
    ASSERT_EQ(b.dim(1), size_t(6));
}

// ============== pad ==============

TEST(pad_1d) {
    Tensor a = Tensor::from_vector({1, 2, 3}, {3});
    Tensor b = pad(a, {1, 2});
    ASSERT_EQ(b.numel(), size_t(6));
    ASSERT_NEAR(b.at_flat(0), 0.0f, 1e-5);
    ASSERT_NEAR(b.at_flat(1), 1.0f, 1e-5);
    ASSERT_NEAR(b.at_flat(3), 3.0f, 1e-5);
    ASSERT_NEAR(b.at_flat(4), 0.0f, 1e-5);
}

TEST(pad_2d) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
    Tensor b = pad(a, {1, 1, 1, 1});
    ASSERT_EQ(b.dim(0), size_t(4));
    ASSERT_EQ(b.dim(1), size_t(4));
    ASSERT_NEAR(b.at({0,0}), 0.0f, 1e-5);
    ASSERT_NEAR(b.at({1,1}), 1.0f, 1e-5);
}

// ============== flip / roll ==============

TEST(flip_basic) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5}, {5});
    Tensor b = flip(a, 0);
    ASSERT_NEAR(b.at_flat(0), 5.0f, 1e-5);
    ASSERT_NEAR(b.at_flat(4), 1.0f, 1e-5);
}

TEST(flip_2d_axis1) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});
    Tensor b = flip(a, 1);
    ASSERT_NEAR(b.at({0,0}), 3.0f, 1e-5);
    ASSERT_NEAR(b.at({1,0}), 6.0f, 1e-5);
}

TEST(roll_basic) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5}, {5});
    Tensor b = roll(a, 2, 0);
    ASSERT_NEAR(b.at_flat(0), 4.0f, 1e-5);
    ASSERT_NEAR(b.at_flat(2), 1.0f, 1e-5);
}

TEST(roll_negative) {
    Tensor a = Tensor::from_vector({1, 2, 3, 4, 5}, {5});
    Tensor b = roll(a, -1, 0);
    ASSERT_NEAR(b.at_flat(0), 2.0f, 1e-5);
    ASSERT_NEAR(b.at_flat(4), 1.0f, 1e-5);
}

// ============== scatter ==============

TEST(scatter_basic) {
    Tensor a = Tensor::zeros({3, 3});
    Tensor idx = Tensor::from_vector({0, 1, 2}, {3, 1});
    Tensor src = Tensor::from_vector({1, 2, 3}, {3, 1});
    Tensor result = scatter(a, 1, idx, src);
    ASSERT_NEAR(result.at({0,0}), 1.0f, 1e-5);
    ASSERT_NEAR(result.at({1,1}), 2.0f, 1e-5);
    ASSERT_NEAR(result.at({2,2}), 3.0f, 1e-5);
}

RUN_TESTS()
