#include "test_framework.hpp"
#include "tensorforge/storage.hpp"

using namespace tf;

TEST(storage_construction) {
    Storage s(100, DType::Float32);
    ASSERT_EQ(s.size_bytes(), size_t(400));
    ASSERT_EQ(s.num_elements(), size_t(100));
    ASSERT_EQ(s.dtype(), DType::Float32);
    ASSERT_TRUE(s.is_valid());
}

TEST(storage_float64) {
    Storage s(50, DType::Float64);
    ASSERT_EQ(s.size_bytes(), size_t(400));
    ASSERT_EQ(s.num_elements(), size_t(50));
}

TEST(storage_int32) {
    Storage s(10, DType::Int32);
    ASSERT_EQ(s.size_bytes(), size_t(40));
    ASSERT_EQ(s.num_elements(), size_t(10));
}

TEST(storage_fill_zero) {
    Storage s(10, DType::Float32);
    float* p = s.data<float>();
    p[0] = 42.0f;
    s.fill_zero();
    ASSERT_NEAR(p[0], 0.0f, 1e-9);
}

TEST(storage_clone) {
    Storage s(5, DType::Float32);
    float* p = s.data<float>();
    for (int i = 0; i < 5; ++i) p[i] = static_cast<float>(i);

    Storage c = s.clone();
    float* cp = c.data<float>();
    ASSERT_TRUE(p != cp);
    for (int i = 0; i < 5; ++i) {
        ASSERT_NEAR(cp[i], static_cast<float>(i), 1e-9);
    }
}

TEST(storage_clone_independence) {
    Storage s(3, DType::Float32);
    float* p = s.data<float>();
    p[0] = 1.0f; p[1] = 2.0f; p[2] = 3.0f;

    Storage c = s.clone();
    c.data<float>()[0] = 99.0f;
    ASSERT_NEAR(p[0], 1.0f, 1e-9);
}

TEST(storage_empty) {
    Storage s(0, DType::Float32);
    ASSERT_EQ(s.size_bytes(), size_t(0));
    ASSERT_EQ(s.num_elements(), size_t(0));
    ASSERT_TRUE(s.is_valid());
}

TEST(storage_alignment) {
    Storage s(16, DType::Float32);
    uintptr_t addr = reinterpret_cast<uintptr_t>(s.raw());
    ASSERT_EQ(addr % 64, uintptr_t(0));
}

TEST(storage_write_read) {
    Storage s(4, DType::Float32);
    float* p = s.data<float>();
    p[0] = 3.14f;
    p[1] = 2.72f;
    p[2] = 1.41f;
    p[3] = 1.73f;
    ASSERT_NEAR(p[0], 3.14f, 1e-5);
    ASSERT_NEAR(p[1], 2.72f, 1e-5);
    ASSERT_NEAR(p[2], 1.41f, 1e-5);
    ASSERT_NEAR(p[3], 1.73f, 1e-5);
}

TEST(storage_large_allocation) {
    Storage s(1000000, DType::Float32);
    ASSERT_EQ(s.num_elements(), size_t(1000000));
    float* p = s.data<float>();
    p[999999] = 42.0f;
    ASSERT_NEAR(p[999999], 42.0f, 1e-9);
}

RUN_TESTS()
