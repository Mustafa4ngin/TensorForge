#include "test_framework.hpp"
#include "tensorforge/memory_pool.hpp"

using namespace tf;

// ====== MemoryPool tests ======

TEST(pool_size_class_small) {
    ASSERT_EQ(MemoryPool::size_class(1), size_t(0));
    ASSERT_EQ(MemoryPool::size_class(32), size_t(0));
    ASSERT_EQ(MemoryPool::size_class(64), size_t(0));
}

TEST(pool_size_class_medium) {
    ASSERT_EQ(MemoryPool::size_class(65), size_t(1));
    ASSERT_EQ(MemoryPool::size_class(128), size_t(1));
    ASSERT_EQ(MemoryPool::size_class(129), size_t(2));
    ASSERT_EQ(MemoryPool::size_class(256), size_t(2));
}

TEST(pool_class_size_roundtrip) {
    ASSERT_EQ(MemoryPool::class_size(0), size_t(64));
    ASSERT_EQ(MemoryPool::class_size(1), size_t(128));
    ASSERT_EQ(MemoryPool::class_size(2), size_t(256));
    ASSERT_EQ(MemoryPool::class_size(3), size_t(512));
    ASSERT_EQ(MemoryPool::class_size(4), size_t(1024));
}

TEST(pool_allocate_deallocate) {
    MemoryPool& pool = MemoryPool::instance();
    pool.clear();

    void* p1 = pool.allocate(100);
    ASSERT_TRUE(p1 != nullptr);

    void* p2 = pool.allocate(100);
    ASSERT_TRUE(p2 != nullptr);
    ASSERT_TRUE(p1 != p2);

    pool.deallocate(p1, 100);
    pool.deallocate(p2, 100);
}

TEST(pool_cache_reuse) {
    MemoryPool& pool = MemoryPool::instance();
    pool.clear();

    void* p1 = pool.allocate(64);
    pool.deallocate(p1, 64);

    size_t hits_before = pool.num_cache_hits();
    void* p2 = pool.allocate(64);
    size_t hits_after = pool.num_cache_hits();

    ASSERT_TRUE(p2 == p1);
    ASSERT_EQ(hits_after, hits_before + 1);
    pool.deallocate(p2, 64);
}

TEST(pool_stats) {
    MemoryPool& pool = MemoryPool::instance();
    pool.clear();

    size_t alloc_before = pool.num_allocations();
    void* p = pool.allocate(256);
    ASSERT_EQ(pool.num_allocations(), alloc_before + 1);
    ASSERT_TRUE(pool.allocated_bytes() > size_t(0));
    pool.deallocate(p, 256);
    ASSERT_TRUE(pool.cached_bytes() > size_t(0));
}

TEST(pool_clear) {
    MemoryPool& pool = MemoryPool::instance();
    void* p = pool.allocate(128);
    pool.deallocate(p, 128);
    pool.clear();
    ASSERT_EQ(pool.cached_bytes(), size_t(0));
}

TEST(pool_large_allocation) {
    MemoryPool& pool = MemoryPool::instance();
    size_t large = MemoryPool::MAX_POOLED_SIZE + 1;
    void* p = pool.allocate(large);
    ASSERT_TRUE(p != nullptr);
    pool.deallocate(p, large);
}

TEST(pool_alignment) {
    MemoryPool& pool = MemoryPool::instance();
    pool.clear();
    void* p = pool.allocate(100);
    uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    ASSERT_EQ(addr % 64, uintptr_t(0));
    pool.deallocate(p, 100);
}

TEST(pool_multiple_sizes) {
    MemoryPool& pool = MemoryPool::instance();
    pool.clear();
    void* p1 = pool.allocate(64);
    void* p2 = pool.allocate(256);
    void* p3 = pool.allocate(1024);
    ASSERT_TRUE(p1 != nullptr);
    ASSERT_TRUE(p2 != nullptr);
    ASSERT_TRUE(p3 != nullptr);
    pool.deallocate(p1, 64);
    pool.deallocate(p2, 256);
    pool.deallocate(p3, 1024);
}

TEST(pool_zero_size) {
    MemoryPool& pool = MemoryPool::instance();
    void* p = pool.allocate(0);
    ASSERT_TRUE(p == nullptr);
    pool.deallocate(nullptr, 0);
}

// ====== Arena tests ======

TEST(arena_basic) {
    Arena arena(4096);
    void* p1 = arena.allocate(100);
    ASSERT_TRUE(p1 != nullptr);
    ASSERT_TRUE(arena.used_bytes() >= size_t(100));
    ASSERT_EQ(arena.num_blocks(), size_t(1));
}

TEST(arena_multiple_allocs) {
    Arena arena(4096);
    void* p1 = arena.allocate(100);
    void* p2 = arena.allocate(200);
    void* p3 = arena.allocate(300);
    ASSERT_TRUE(p1 != nullptr);
    ASSERT_TRUE(p2 != nullptr);
    ASSERT_TRUE(p3 != nullptr);
    ASSERT_TRUE(p1 != p2);
    ASSERT_TRUE(p2 != p3);
    ASSERT_TRUE(arena.used_bytes() >= size_t(600));
}

TEST(arena_alignment) {
    Arena arena(4096);
    void* p = arena.allocate(100, 64);
    uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    ASSERT_EQ(addr % 64, uintptr_t(0));
}

TEST(arena_reset) {
    Arena arena(4096);
    arena.allocate(100);
    arena.allocate(200);
    ASSERT_TRUE(arena.used_bytes() > size_t(0));

    arena.reset();
    ASSERT_EQ(arena.used_bytes(), size_t(0));
    ASSERT_TRUE(arena.total_bytes() > size_t(0)); // blocks preserved
}

TEST(arena_reuse_after_reset) {
    Arena arena(4096);
    void* p1 = arena.allocate(100);
    arena.reset();
    void* p2 = arena.allocate(100);
    ASSERT_TRUE(p2 != nullptr);
    // After reset, should reuse same block
    ASSERT_EQ(arena.num_blocks(), size_t(1));
}

TEST(arena_large_alloc_new_block) {
    Arena arena(256);
    arena.allocate(100);
    arena.allocate(512); // larger than block_size
    ASSERT_EQ(arena.num_blocks(), size_t(2));
}

TEST(arena_utilization) {
    Arena arena(1024);
    ASSERT_NEAR(arena.utilization(), 0.0f, 1e-5);
    arena.allocate(512);
    float util = arena.utilization();
    ASSERT_TRUE(util > 0.0f);
    ASSERT_TRUE(util <= 1.0f);
}

TEST(arena_move_construct) {
    Arena a1(4096);
    a1.allocate(100);
    size_t used = a1.used_bytes();
    Arena a2(std::move(a1));
    ASSERT_EQ(a2.used_bytes(), used);
    ASSERT_EQ(a1.used_bytes(), size_t(0));
}

TEST(arena_move_assign) {
    Arena a1(4096);
    a1.allocate(200);
    size_t used = a1.used_bytes();
    Arena a2(2048);
    a2 = std::move(a1);
    ASSERT_EQ(a2.used_bytes(), used);
}

TEST(arena_zero_alloc) {
    Arena arena(4096);
    void* p = arena.allocate(0);
    ASSERT_TRUE(p == nullptr);
    ASSERT_EQ(arena.used_bytes(), size_t(0));
}

TEST(arena_many_small_allocs) {
    Arena arena(4096);
    for (int i = 0; i < 100; ++i) {
        void* p = arena.allocate(32);
        ASSERT_TRUE(p != nullptr);
    }
    ASSERT_TRUE(arena.used_bytes() >= size_t(3200));
}

TEST(arena_write_read) {
    Arena arena(4096);
    float* data = static_cast<float*>(arena.allocate(sizeof(float) * 10));
    for (int i = 0; i < 10; ++i) {
        data[i] = static_cast<float>(i * i);
    }
    for (int i = 0; i < 10; ++i) {
        ASSERT_NEAR(data[i], static_cast<float>(i * i), 1e-9);
    }
}

RUN_TESTS()
