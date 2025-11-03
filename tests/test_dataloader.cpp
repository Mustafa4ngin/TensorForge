#include "test_framework.hpp"
#include "tensorforge/dataloader.hpp"
#include "tensorforge/random.hpp"
#include "tensorforge/ops.hpp"
#include <cmath>

using namespace tf;
using namespace tf::data;

TEST(dataloader_iteration) {
    manual_seed(42);
    Tensor data = Tensor::from_vector(
        {1,2,3, 4,5,6, 7,8,9, 10,11,12}, {4, 3});
    Tensor targets = Tensor::from_vector({0,1,0,1}, {4});

    DataLoader loader(data, targets, 2, false);

    int batch_count = 0;
    while (loader.has_next()) {
        Batch batch = loader.next();
        batch_count++;
    }
    ASSERT_EQ(batch_count, 2);
}

TEST(dataloader_batch_sizes) {
    manual_seed(42);
    Tensor data = Tensor::from_vector(
        {1,2, 3,4, 5,6, 7,8, 9,10}, {5, 2});
    Tensor targets = Tensor::from_vector({0,1,0,1,0}, {5});

    DataLoader loader(data, targets, 3, false);

    Batch b1 = loader.next();
    ASSERT_EQ(b1.data.dim(0), size_t(3));
    ASSERT_EQ(b1.data.dim(1), size_t(2));
    ASSERT_EQ(b1.target.dim(0), size_t(3));

    Batch b2 = loader.next();
    ASSERT_EQ(b2.data.dim(0), size_t(2)); // last partial batch
    ASSERT_EQ(b2.target.dim(0), size_t(2));
}

TEST(dataloader_num_batches) {
    Tensor data = Tensor::from_vector(
        {1,2, 3,4, 5,6, 7,8, 9,10, 11,12, 13,14}, {7, 2});
    Tensor targets = Tensor::from_vector({0,1,0,1,0,1,0}, {7});

    DataLoader loader(data, targets, 3, false);
    ASSERT_EQ(loader.num_batches(), size_t(3)); // ceil(7/3) = 3
}

TEST(dataloader_shuffle) {
    manual_seed(42);
    // Create 20 sequential samples
    std::vector<float> vals(20);
    for (int i = 0; i < 20; ++i) vals[i] = static_cast<float>(i);
    Tensor data = Tensor::from_vector(vals, {20, 1});
    Tensor targets = Tensor::from_vector(vals, {20});

    DataLoader loader(data, targets, 20, true);
    Batch b = loader.next();

    // Check that order is different from sequential
    bool different = false;
    for (size_t i = 0; i < 20; ++i) {
        if (std::abs(b.data.at({i, 0}) - static_cast<float>(i)) > 1e-5) {
            different = true;
            break;
        }
    }
    ASSERT_TRUE(different);
}

TEST(dataloader_dataset_size) {
    Tensor data = Tensor::zeros({100, 5});
    Tensor targets = Tensor::zeros({100});

    DataLoader loader(data, targets, 10, false);
    ASSERT_EQ(loader.dataset_size(), size_t(100));
}

// New high-quality tests for expanded API (Dataset, Sampler, Transforms, DataLoader2)
TEST(dataset_tensor) {
    Tensor d = Tensor::from_vector({1,2,3,4}, {4,1});
    Tensor t = Tensor::from_vector({0,1,0,1}, {4});
    TensorDataset ds(d, t);
    ASSERT_EQ(ds.size(), size_t(4));
    auto [x,y] = ds.get(1);
    ASSERT_NEAR(x.data_ptr()[0], 2.0f, 1e-6f);
}

TEST(sampler_sequential_random) {
    SequentialSampler seq(5);
    int c=0; while (seq.has_next()) { seq.next_index(); c++; } ASSERT_EQ(c,5);
    RandomSampler rnd(10, true);
    int seen=0; while (rnd.has_next()) { rnd.next_index(); seen++; } ASSERT_EQ(seen,10);
}

TEST(transforms_compose_normalize) {
    Normalize norm(0.0f, 1.0f);
    Tensor x = Tensor::from_vector({1,2,3}, {3});
    Tensor y = norm(x);
    ASSERT_NEAR(y.data_ptr()[0], 1.0f, 1e-6f);
    std::vector<std::shared_ptr<Transform>> ts = {std::make_shared<Normalize>(0.0f, 2.0f)};
    Compose comp(ts);
    Tensor z = comp(x);
    ASSERT_NEAR(z.data_ptr()[0], 0.5f, 1e-6f);
}

TEST(dataloader2_basic) {
    Tensor d = Tensor::from_vector({1,2,3,4,5,6}, {6,1});
    Tensor tg = Tensor::from_vector({0,1,0,1,0,1}, {6});
    auto ds = std::make_shared<TensorDataset>(d, tg);
    auto samp = std::make_shared<SequentialSampler>(6);
    DataLoader2 ld(ds, samp, 2, false);
    int bc=0; while (ld.has_next()) { ld.next(); bc++; }
    ASSERT_EQ(bc, 3);
}

TEST(train_test_split_still_works) {
    Tensor data = Tensor::zeros({10, 3});
    Tensor tg = Tensor::zeros({10});
    auto sp = train_test_split(data, tg, 0.3f);
    ASSERT_EQ(sp.train_data.dim(0) + sp.test_data.dim(0), size_t(10));
}

TEST(dataloader_reset) {
    manual_seed(42);
    Tensor data = Tensor::from_vector({1,2, 3,4, 5,6}, {3, 2});
    Tensor targets = Tensor::from_vector({0,1,0}, {3});

    DataLoader loader(data, targets, 2, false);

    // Exhaust iterator
    while (loader.has_next()) loader.next();
    ASSERT_FALSE(loader.has_next());

    // Reset
    loader.reset();
    ASSERT_TRUE(loader.has_next());

    // Can iterate again
    int count = 0;
    while (loader.has_next()) {
        loader.next();
        count++;
    }
    ASSERT_EQ(count, 2); // ceil(3/2) = 2
}

TEST(train_test_split_ratio) {
    manual_seed(42);
    Tensor data = Tensor::zeros({100, 5});
    Tensor targets = Tensor::zeros({100});

    SplitResult split = train_test_split(data, targets, 0.2f);

    ASSERT_EQ(split.train_data.dim(0), size_t(80));
    ASSERT_EQ(split.test_data.dim(0), size_t(20));
    ASSERT_EQ(split.train_targets.dim(0), size_t(80));
    ASSERT_EQ(split.test_targets.dim(0), size_t(20));
}

TEST(train_test_split_preserves_features) {
    manual_seed(42);
    Tensor data = randn({50, 3});
    Tensor targets = randn({50});

    SplitResult split = train_test_split(data, targets, 0.3f);

    ASSERT_EQ(split.train_data.dim(1), size_t(3));
    ASSERT_EQ(split.test_data.dim(1), size_t(3));
}

TEST(dataloader_no_shuffle_preserves_order) {
    Tensor data = Tensor::from_vector({10,20, 30,40, 50,60}, {3, 2});
    Tensor targets = Tensor::from_vector({1, 2, 3}, {3});

    DataLoader loader(data, targets, 2, false);

    Batch b1 = loader.next();
    // First batch should be first two rows
    ASSERT_NEAR(b1.data.at({0, 0}), 10.0f, 1e-5);
    ASSERT_NEAR(b1.data.at({1, 0}), 30.0f, 1e-5);
    ASSERT_NEAR(b1.target.at_flat(0), 1.0f, 1e-5);
    ASSERT_NEAR(b1.target.at_flat(1), 2.0f, 1e-5);
}

TEST(dataloader_has_next_initially) {
    Tensor data = Tensor::zeros({5, 2});
    Tensor targets = Tensor::zeros({5});
    DataLoader loader(data, targets, 3, false);
    ASSERT_TRUE(loader.has_next());
}

RUN_TESTS()
