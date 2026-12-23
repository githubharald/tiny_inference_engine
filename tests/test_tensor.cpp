#include "check.hpp"
#include "tensor.h"
#include "utils.h"
#include <limits>

using namespace inference_engine;

void test_num_elements_1d() {
    CHECK(num_elements({5}) == 5);
}

void test_num_elements_2d() {
    CHECK(num_elements({2, 3}) == 6);
}

void test_num_elements_3d() {
    CHECK(num_elements({2, 3, 4}) == 24);
}

void test_num_elements_4d() {
    CHECK(num_elements({2, 3, 4, 5}) == 120);
}

void test_num_elements_empty() {
    try {
        num_elements({});
        // Should have thrown
    } catch (...) {
        // Expected
    }
}

void test_zeros_1d() {
    auto t = zeros({5});
    CHECK(t.shape == std::vector<int>{5});
    CHECK(t.data.size() == 5);
    for (const auto v: t.data) {
        CHECK(v == 0);
    }
}

void test_zeros_2d() {
    auto t = zeros({3, 4});
    CHECK(t.shape == std::vector<int>{3, 4});
    CHECK(t.num_elements() == 12);
    for (const auto v: t.data) {
        CHECK(v == 0);
    }
}

void test_zeros_3d() {
    auto t = zeros({2, 3, 4});
    CHECK(t.shape == std::vector<int>{2, 3, 4});
    CHECK(t.num_elements() == 24);
    for (const auto v: t.data) {
        CHECK(v == 0);
    }
}

void test_ones_1d() {
    auto t = ones({5});
    CHECK(t.shape == std::vector<int>{5});
    CHECK(t.data.size() == 5);
    for (const auto v: t.data) {
        CHECK(v == 1);
    }
}

void test_ones_2d() {
    auto t = ones({3, 4});
    CHECK(t.shape == std::vector<int>{3, 4});
    CHECK(t.num_elements() == 12);
    for (const auto v: t.data) {
        CHECK(v == 1);
    }
}

void test_ones_3d() {
    auto t = ones({2, 3, 4});
    CHECK(t.shape == std::vector<int>{2, 3, 4});
    CHECK(t.num_elements() == 24);
    for (const auto v: t.data) {
        CHECK(v == 1);
    }
}

void test_to_string() {
    Tensor t = zeros({2, 3});
    t.get_2d(0, 0) = 1.5f;
    t.get_2d(1, 2) = 2.5f;
    std::string res = to_string(t);
    CHECK(res.find("shape: 2 3 ") != std::string::npos);
    CHECK(res.find("data: ") != std::string::npos);
    CHECK(res.find("1.5") != std::string::npos);
    CHECK(res.find("2.5") != std::string::npos);
}

void test_empty() {
    Tensor t;
    CHECK(t.empty() == true);
}

void test_non_empty() {
    Tensor t = zeros({5});
    CHECK(t.empty() == false);
}

void test_clear() {
    Tensor t = ones({5});
    t.clear();
    for (const auto v: t.data) {
        CHECK(v == 0);
    }
}

void test_clear_empty() {
    Tensor t;
    CHECK(t.empty());
}

void test_has_invalid_elements_no_nan() {
    Tensor t = zeros({5});
    CHECK(t.has_invalid_elements() == false);
}

void test_has_invalid_elements_no_inf() {
    Tensor t = zeros({5});
    CHECK(t.has_invalid_elements() == false);
}

void test_has_invalid_elements_nan() {
    Tensor t = zeros({5});
    t.data[0] = std::nanf("");
    CHECK(t.has_invalid_elements() == true);
}

void test_has_invalid_elements_inf() {
    Tensor t = zeros({5});
    t.data[0] = std::numeric_limits<float>::infinity();
    CHECK(t.has_invalid_elements() == true);
}

void test_has_invalid_elements_neg_inf() {
    Tensor t = zeros({5});
    t.data[0] = -std::numeric_limits<float>::infinity();
    CHECK(t.has_invalid_elements() == true);
}

void test_get_1d() {
    Tensor t = zeros({5});
    t.get_1d(0) = 1.0f;
    t.get_1d(2) = 2.0f;
    t.get_1d(4) = 4.0f;
    CHECK(t.get_1d(0) == 1.0f);
    CHECK(t.get_1d(2) == 2.0f);
    CHECK(t.get_1d(4) == 4.0f);
}

void test_get_2d() {
    Tensor t = zeros({3, 4});
    t.get_2d(0, 0) = 1.0f;
    t.get_2d(1, 2) = 2.0f;
    t.get_2d(2, 3) = 4.0f;
    CHECK(t.get_2d(0, 0) == 1.0f);
    CHECK(t.get_2d(1, 2) == 2.0f);
    CHECK(t.get_2d(2, 3) == 4.0f);
}

void test_get_3d() {
    Tensor t = zeros({2, 3, 4});
    t.get_3d(0, 0, 0) = 1.0f;
    t.get_3d(1, 2, 3) = 2.0f;
    CHECK(t.get_3d(0, 0, 0) == 1.0f);
    CHECK(t.get_3d(1, 2, 3) == 2.0f);
}

void test_get_4d() {
    Tensor t = zeros({2, 3, 4, 5});
    t.get_4d(0, 0, 0, 0) = 1.0f;
    t.get_4d(1, 2, 3, 4) = 2.0f;
    CHECK(t.get_4d(0, 0, 0, 0) == 1.0f);
    CHECK(t.get_4d(1, 2, 3, 4) == 2.0f);
}

void test_data_ptr() {
    Tensor t = zeros({5});
    t.data_ptr()[0] = 1.0f;
    t.data_ptr()[2] = 2.0f;
    CHECK(t.get_1d(0) == 1.0f);
    CHECK(t.get_1d(2) == 2.0f);
}

void test_data_ptr_const() {
    Tensor t = zeros({5});
    const DataElement *ptr = t.data_ptr();
    CHECK(ptr[0] == 0);
    CHECK(ptr[4] == 0);
}

void test_load_tensor() {
    // Load tensor from file
    Tensor t = load_tensor("data/tensor/tensor.bin");

    // Check shape
    CHECK(t.shape == std::vector<int>{5});

    // Check data
    CHECK(t.num_elements() == 5);
    CHECK(t.data.size() == 5);
    CHECK(t.get_1d(0) == 1.0f);
    CHECK(t.get_1d(1) == 2.0f);
    CHECK(t.get_1d(2) == 3.0f);
    CHECK(t.get_1d(3) == 4.0f);
    CHECK(t.get_1d(4) == 5.0f);
}

int main() {
    test_num_elements_1d();
    test_num_elements_2d();
    test_num_elements_3d();
    test_num_elements_4d();
    test_num_elements_empty();
    test_zeros_1d();
    test_zeros_2d();
    test_zeros_3d();
    test_ones_1d();
    test_ones_2d();
    test_ones_3d();
    test_to_string();
    test_empty();
    test_non_empty();
    test_clear();
    test_clear_empty();
    test_has_invalid_elements_no_nan();
    test_has_invalid_elements_no_inf();
    test_has_invalid_elements_nan();
    test_has_invalid_elements_inf();
    test_has_invalid_elements_neg_inf();
    test_get_1d();
    test_get_2d();
    test_get_3d();
    test_get_4d();
    test_data_ptr();
    test_data_ptr_const();
    test_load_tensor();

    return 0;
}