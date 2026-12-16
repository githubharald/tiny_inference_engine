#include "check.hpp"
#include "core.h"
#include "tensor.h"
#include <cmath>


using namespace inference_engine;

void test_softmax() {
    Tensor in_tensor{zeros({2})};
    in_tensor.data[0] = 0;
    in_tensor.data[1] = std::log(3.0f);
    auto res = softmax(in_tensor);

    CHECK(is_close(res.data[0],0.25));
    CHECK(is_close(res.data[1],0.75));
}

void test_softmax_overflow() {
    Tensor in_tensor{zeros({2})};
    float bias = 100; // this overflows exp when not taking care of
    in_tensor.data[0] = bias;
    in_tensor.data[1] = bias + std::log(3.0f);
    auto res = softmax(in_tensor);

    CHECK(is_close(res.data[0],0.25));
    CHECK(is_close(res.data[1],0.75));
}

void test_argmax() {
    Tensor t{zeros({5})};
    t.data[0] = 1.0f;
    t.data[1] = 3.0f;
    t.data[2] = 2.0f;
    t.data[3] = 5.0f; // max
    t.data[4] = 4.0f;

    int idx = argmax(t);
    CHECK(idx == 3);
}

void test_argmax_single() {
    Tensor t{zeros({1})};
    t.data[0] = 42.0f;

    int idx = argmax(t);
    CHECK(idx == 0);
}

void test_softmax_log() {
    Tensor in{zeros({3})};
    in.data[0] = 0.0f;
    in.data[1] = 1.0f;
    in.data[2] = 2.0f;

    auto log_softmax = softmax(in, true);

    // apply_log=true returns log(p_i), not p_i
    // p[0] ≈ 0.09003, so log(p[0]) ≈ -2.4076
    CHECK(is_close(log_softmax.data[0], -2.4076f));
    // p[1] ≈ 0.2447, so log(p[1]) ≈ -1.4076
    CHECK(is_close(log_softmax.data[1], -1.4076f));
    // p[2] ≈ 0.6652, so log(p[2]) ≈ -0.4076
    CHECK(is_close(log_softmax.data[2], -0.4076f));
}

void test_mat_vec_mul() {
    Tensor mat{zeros({2, 2})};
    mat.get_2d(0, 0) = 1.0f;
    mat.get_2d(0, 1) = 2.0f;
    mat.get_2d(1, 0) = 3.0f;
    mat.get_2d(1, 1) = 4.0f;

    Tensor in_tensor{zeros({2})};
    in_tensor.data[0] = 5.0f;
    in_tensor.data[1] = 6.0f;

    Tensor out_tensor{zeros({2})};
    mat_vec_mul(out_tensor, mat, in_tensor, Tensor{zeros({2})});

    CHECK(is_close(out_tensor.data[0], 17.0f)); // 1*5 + 2*6 = 17
    CHECK(is_close(out_tensor.data[1], 39.0f)); // 3*5 + 4*6 = 39
}

void test_mat_mat_mul() {
    Tensor mat1{zeros({2, 2})};
    mat1.get_2d(0, 0) = 1.0f;
    mat1.get_2d(0, 1) = 2.0f;
    mat1.get_2d(1, 0) = 3.0f;
    mat1.get_2d(1, 1) = 4.0f;

    Tensor mat2{zeros({2, 2})};
    mat2.get_2d(0, 0) = 5.0f;
    mat2.get_2d(0, 1) = 6.0f;
    mat2.get_2d(1, 0) = 7.0f;
    mat2.get_2d(1, 1) = 8.0f;

    Tensor out_tensor{zeros({2, 2})};
    mat_mat_mul(out_tensor, mat1, false, mat2, false, Tensor{zeros({2, 2})});

    CHECK(is_close(out_tensor.get_2d(0, 0), 19.0f)); // 1*5 + 2*7 = 19
    CHECK(is_close(out_tensor.get_2d(0, 1), 22.0f)); // 1*6 + 2*8 = 22
    CHECK(is_close(out_tensor.get_2d(1, 0), 43.0f)); // 3*5 + 4*7 = 43
    CHECK(is_close(out_tensor.get_2d(1, 1), 50.0f)); // 3*6 + 4*8 = 50
}

void test_mat_mat_mul_transpose() {
    Tensor mat1{zeros({2, 2})};
    mat1.get_2d(0, 0) = 1.0f;
    mat1.get_2d(0, 1) = 2.0f;
    mat1.get_2d(1, 0) = 3.0f;
    mat1.get_2d(1, 1) = 4.0f;

    Tensor mat2{zeros({2, 2})};
    mat2.get_2d(0, 0) = 5.0f;
    mat2.get_2d(1, 0) = 6.0f;
    mat2.get_2d(0, 1) = 7.0f;
    mat2.get_2d(1, 1) = 8.0f;

    Tensor out_tensor{zeros({2, 2})};
    mat_mat_mul(out_tensor, mat1, false, mat2, true, Tensor{zeros({2, 2})}, false);

    CHECK(is_close(out_tensor.get_2d(0, 0), 19.0f)); // 1*5 + 2*7 = 19
    CHECK(is_close(out_tensor.get_2d(0, 1), 22.0f)); // 1*6 + 2*8 = 22
    CHECK(is_close(out_tensor.get_2d(1, 0), 43.0f)); // 3*5 + 4*7 = 43
    CHECK(is_close(out_tensor.get_2d(1, 1), 50.0f)); // 3*6 + 4*8 = 50
}

int main() {
    test_softmax();
    test_softmax_overflow();
    test_argmax();
    test_argmax_single();
    test_softmax_log();
    test_mat_vec_mul();
    test_mat_mat_mul();
    test_mat_mat_mul_transpose();
    return 0;
}
