#pragma once

#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <functional>
#include <sstream>
#include <chrono>

namespace tf_test {

struct TestEntry {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestEntry>& registry() {
    static std::vector<TestEntry> entries;
    return entries;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) {
        registry().push_back({name, std::move(fn)});
    }
};

inline int& current_assertions() {
    static int n = 0;
    return n;
}

inline bool& current_failed() {
    static bool f = false;
    return f;
}

} // namespace tf_test

#define TEST(name) \
    static void tf_test_fn_##name(); \
    static tf_test::Registrar tf_test_reg_##name(#name, tf_test_fn_##name); \
    static void tf_test_fn_##name()

#define ASSERT_TRUE(expr) \
    do { \
        tf_test::current_assertions()++; \
        if (!(expr)) { \
            std::cerr << "    FAIL: " << #expr \
                      << " [" << __FILE__ << ":" << __LINE__ << "]\n"; \
            tf_test::current_failed() = true; \
            return; \
        } \
    } while (0)

#define ASSERT_FALSE(expr) ASSERT_TRUE(!(expr))

#define ASSERT_EQ(a, b) \
    do { \
        tf_test::current_assertions()++; \
        auto _a = (a); auto _b = (b); \
        if (_a != _b) { \
            std::cerr << "    FAIL: " << #a << " == " << #b \
                      << " (got " << _a << " vs " << _b << ")" \
                      << " [" << __FILE__ << ":" << __LINE__ << "]\n"; \
            tf_test::current_failed() = true; \
            return; \
        } \
    } while (0)

#define ASSERT_NE(a, b) \
    do { \
        tf_test::current_assertions()++; \
        auto _a = (a); auto _b = (b); \
        if (_a == _b) { \
            std::cerr << "    FAIL: " << #a << " != " << #b \
                      << " (both " << _a << ")" \
                      << " [" << __FILE__ << ":" << __LINE__ << "]\n"; \
            tf_test::current_failed() = true; \
            return; \
        } \
    } while (0)

#define ASSERT_NEAR(a, b, eps) \
    do { \
        tf_test::current_assertions()++; \
        double _a = static_cast<double>(a); \
        double _b = static_cast<double>(b); \
        double _d = std::abs(_a - _b); \
        if (_d > (eps)) { \
            std::cerr << "    FAIL: |" << #a << " - " << #b \
                      << "| <= " << (eps) << " (delta=" << _d << ")" \
                      << " [" << __FILE__ << ":" << __LINE__ << "]\n"; \
            tf_test::current_failed() = true; \
            return; \
        } \
    } while (0)

#define ASSERT_GT(a, b) \
    do { \
        tf_test::current_assertions()++; \
        auto _a = (a); auto _b = (b); \
        if (!(_a > _b)) { \
            std::cerr << "    FAIL: " << #a << " > " << #b \
                      << " (got " << _a << " vs " << _b << ")" \
                      << " [" << __FILE__ << ":" << __LINE__ << "]\n"; \
            tf_test::current_failed() = true; \
            return; \
        } \
    } while (0)

#define ASSERT_LT(a, b) \
    do { \
        tf_test::current_assertions()++; \
        auto _a = (a); auto _b = (b); \
        if (!(_a < _b)) { \
            std::cerr << "    FAIL: " << #a << " < " << #b \
                      << " (got " << _a << " vs " << _b << ")" \
                      << " [" << __FILE__ << ":" << __LINE__ << "]\n"; \
            tf_test::current_failed() = true; \
            return; \
        } \
    } while (0)

#define ASSERT_GE(a, b) \
    do { \
        tf_test::current_assertions()++; \
        auto _a = (a); auto _b = (b); \
        if (!(_a >= _b)) { \
            std::cerr << "    FAIL: " << #a << " >= " << #b \
                      << " (got " << _a << " vs " << _b << ")" \
                      << " [" << __FILE__ << ":" << __LINE__ << "]\n"; \
            tf_test::current_failed() = true; \
            return; \
        } \
    } while (0)

#define ASSERT_THROW(expr, exc_type) \
    do { \
        tf_test::current_assertions()++; \
        bool _caught = false; \
        try { expr; } \
        catch (const exc_type&) { _caught = true; } \
        catch (...) {} \
        if (!_caught) { \
            std::cerr << "    FAIL: expected " << #exc_type \
                      << " from: " << #expr \
                      << " [" << __FILE__ << ":" << __LINE__ << "]\n"; \
            tf_test::current_failed() = true; \
            return; \
        } \
    } while (0)

#define RUN_TESTS() \
    int main() { \
        int _passed = 0, _failed = 0; \
        int _total_asserts = 0; \
        auto _t0 = std::chrono::steady_clock::now(); \
        for (auto& _e : tf_test::registry()) { \
            tf_test::current_assertions() = 0; \
            tf_test::current_failed() = false; \
            _e.fn(); \
            _total_asserts += tf_test::current_assertions(); \
            if (tf_test::current_failed()) { \
                std::cout << "  FAIL  " << _e.name << "\n"; \
                _failed++; \
            } else { \
                std::cout << "  PASS  " << _e.name \
                          << " (" << tf_test::current_assertions() << " assertions)\n"; \
                _passed++; \
            } \
        } \
        auto _t1 = std::chrono::steady_clock::now(); \
        double _ms = std::chrono::duration<double, std::milli>(_t1 - _t0).count(); \
        std::cout << "\n" << _passed << " passed, " << _failed << " failed, " \
                  << _total_asserts << " assertions (" << _ms << " ms)\n"; \
        return _failed > 0 ? 1 : 0; \
    }
