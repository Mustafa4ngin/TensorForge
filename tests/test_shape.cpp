#include "test_framework.hpp"
#include "tensorforge/shape.hpp"

using namespace tf;

TEST(shape_basic_construction) {
    Shape s({2, 3, 4});
    ASSERT_EQ(s.ndim(), size_t(3));
    ASSERT_EQ(s.numel(), size_t(24));
    ASSERT_EQ(s[0], size_t(2));
    ASSERT_EQ(s[1], size_t(3));
    ASSERT_EQ(s[2], size_t(4));
}

TEST(shape_strides_row_major) {
    Shape s({2, 3, 4});
    auto st = s.strides();
    ASSERT_EQ(st[0], size_t(12));
    ASSERT_EQ(st[1], size_t(4));
    ASSERT_EQ(st[2], size_t(1));
}

TEST(shape_scalar) {
    Shape s({});
    ASSERT_EQ(s.ndim(), size_t(0));
    ASSERT_EQ(s.numel(), size_t(1));
    ASSERT_TRUE(s.is_scalar());
    ASSERT_TRUE(s.is_contiguous());
}

TEST(shape_1d) {
    Shape s({5});
    ASSERT_EQ(s.ndim(), size_t(1));
    ASSERT_EQ(s.numel(), size_t(5));
    ASSERT_EQ(s[0], size_t(5));
    ASSERT_EQ(s.strides()[0], size_t(1));
}

TEST(shape_negative_axis) {
    Shape s({2, 3, 4});
    ASSERT_EQ(s[-1], size_t(4));
    ASSERT_EQ(s[-2], size_t(3));
    ASSERT_EQ(s[-3], size_t(2));
}

TEST(shape_squeeze_all) {
    Shape s({1, 3, 1, 4, 1});
    Shape sq = s.squeeze();
    ASSERT_EQ(sq.ndim(), size_t(2));
    ASSERT_EQ(sq[0], size_t(3));
    ASSERT_EQ(sq[1], size_t(4));
}

TEST(shape_squeeze_axis) {
    Shape s({1, 3, 1, 4});
    Shape sq = s.squeeze(0);
    ASSERT_EQ(sq.ndim(), size_t(3));
    ASSERT_EQ(sq[0], size_t(3));
    ASSERT_EQ(sq[1], size_t(1));
    ASSERT_EQ(sq[2], size_t(4));
}

TEST(shape_squeeze_invalid) {
    Shape s({2, 3});
    ASSERT_THROW(s.squeeze(0), std::invalid_argument);
}

TEST(shape_unsqueeze) {
    Shape s({3, 4});
    Shape u = s.unsqueeze(0);
    ASSERT_EQ(u.ndim(), size_t(3));
    ASSERT_EQ(u[0], size_t(1));
    ASSERT_EQ(u[1], size_t(3));
    ASSERT_EQ(u[2], size_t(4));

    Shape u2 = s.unsqueeze(-1);
    ASSERT_EQ(u2.ndim(), size_t(3));
    ASSERT_EQ(u2[2], size_t(1));
}

TEST(shape_reshape_basic) {
    Shape s({2, 3, 4});
    Shape r = s.reshape({6, 4});
    ASSERT_EQ(r.ndim(), size_t(2));
    ASSERT_EQ(r[0], size_t(6));
    ASSERT_EQ(r[1], size_t(4));
    ASSERT_EQ(r.numel(), size_t(24));
}

TEST(shape_reshape_infer) {
    Shape s({2, 3, 4});
    Shape r = s.reshape({static_cast<size_t>(-1), 4});
    ASSERT_EQ(r[0], size_t(6));
    ASSERT_EQ(r[1], size_t(4));
}

TEST(shape_reshape_incompatible) {
    Shape s({2, 3});
    ASSERT_THROW(s.reshape({7}), std::invalid_argument);
}

TEST(shape_transpose) {
    Shape s({2, 3, 4});
    Shape t = s.transpose(0, 2);
    ASSERT_EQ(t[0], size_t(4));
    ASSERT_EQ(t[1], size_t(3));
    ASSERT_EQ(t[2], size_t(2));
}

TEST(shape_permute) {
    Shape s({2, 3, 4});
    Shape p = s.permute({2, 0, 1});
    ASSERT_EQ(p[0], size_t(4));
    ASSERT_EQ(p[1], size_t(2));
    ASSERT_EQ(p[2], size_t(3));
}

TEST(shape_broadcast_same) {
    Shape a({3, 4});
    Shape b({3, 4});
    Shape r = Shape::broadcast_shapes(a, b);
    ASSERT_EQ(r, Shape({3, 4}));
}

TEST(shape_broadcast_expand) {
    Shape a({3, 1});
    Shape b({1, 4});
    Shape r = Shape::broadcast_shapes(a, b);
    ASSERT_EQ(r, Shape({3, 4}));
}

TEST(shape_broadcast_prepend) {
    Shape a({4});
    Shape b({3, 4});
    Shape r = Shape::broadcast_shapes(a, b);
    ASSERT_EQ(r, Shape({3, 4}));
}

TEST(shape_broadcast_complex) {
    Shape a({2, 1, 4});
    Shape b({3, 1});
    Shape r = Shape::broadcast_shapes(a, b);
    ASSERT_EQ(r, Shape({2, 3, 4}));
}

TEST(shape_broadcast_incompatible) {
    Shape a({3, 4});
    Shape b({3, 5});
    ASSERT_FALSE(Shape::are_broadcastable(a, b));
    ASSERT_THROW(Shape::broadcast_shapes(a, b), std::invalid_argument);
}

TEST(shape_equality) {
    Shape a({2, 3});
    Shape b({2, 3});
    Shape c({3, 2});
    ASSERT_TRUE(a == b);
    ASSERT_TRUE(a != c);
}

TEST(shape_to_string) {
    Shape s({2, 3, 4});
    std::string str = s.to_string();
    ASSERT_TRUE(str.find("2") != std::string::npos);
    ASSERT_TRUE(str.find("3") != std::string::npos);
    ASSERT_TRUE(str.find("4") != std::string::npos);
}

TEST(shape_contiguous) {
    Shape s({2, 3, 4});
    ASSERT_TRUE(s.is_contiguous());
}

TEST(shape_axis_out_of_range) {
    Shape s({2, 3});
    ASSERT_THROW(s[5], std::out_of_range);
    ASSERT_THROW(s[-5], std::out_of_range);
}

RUN_TESTS()
