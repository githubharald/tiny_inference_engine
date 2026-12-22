#include "conv2d.h"
#include "tensor.h"
#include "check.hpp"

using namespace inference_engine;

void test_conv2d_3x3_same() {
    Tensor out_tensor{zeros({1, 3, 3})};
    Tensor kernel{ones({1, 1, 3, 3})};
    Tensor img{zeros({1, 3, 3})};
    img.get_3d(0, 1, 1) = 1;
    Tensor bias{zeros({1})};

    Tensor img_patch_mat;
    Tensor kernel_mat;
    conv2d(out_tensor,
           img_patch_mat,
           kernel_mat,
           kernel,
           img,
           bias,
           1,
           1, // padding=1 for same padding
           false,
           1);

    CHECK(out_tensor.data == std::vector<float>(9, 1));
}

void test_conv2d_3x3_same_relu() {
    Tensor out_tensor{zeros({1, 3, 3})};
    Tensor kernel{ones({1, 1, 3, 3})};
    Tensor img{zeros({1, 3, 3})};
    img.get_3d(0, 1, 1) = -1;
    Tensor bias{zeros({1})};

    Tensor img_patch_mat;
    Tensor kernel_mat;
    conv2d(out_tensor,
           img_patch_mat,
           kernel_mat,
           kernel,
           img,
           bias,
           1,
           1, // padding=1 for same padding
           true,
           1);

    CHECK(out_tensor.data == std::vector<float>(9, 0));
}

void test_conv2d_3x3_stride2() {
    // input: 1x5x5, kernel: 3x3, stride=2, padding=1 -> output: 1x3x3
    Tensor out_tensor{zeros({1, 3, 3})};
    Tensor kernel{ones({1, 1, 3, 3})};
    Tensor img{zeros({1, 5, 5})};
    img.get_3d(0, 2, 2) = 1;
    Tensor bias{zeros({1})};

    Tensor img_patch_mat;
    Tensor kernel_mat;
    conv2d(out_tensor,
           img_patch_mat,
           kernel_mat,
           kernel,
           img,
           bias,
           2,
           1,
           false,
           1);

    std::vector<float> expected = {0, 0, 0, 0, 1, 0, 0, 0, 0};
    CHECK(out_tensor.data == expected);
}

void test_conv2d_3x3_valid() {
    // input: 1x5x5, kernel: 3x3, stride=1, padding=0 (valid) -> output: 1x3x3
    Tensor out_tensor{zeros({1, 3, 3})};
    Tensor kernel{ones({1, 1, 3, 3})};
    Tensor img{zeros({1, 5, 5})};

    img.get_3d(0, 2, 2) = 2;

    img.get_3d(0, 2, 1) = 1;
    img.get_3d(0, 2, 3) = 1;

    img.get_3d(0, 1, 2) = 1;
    img.get_3d(0, 3, 2) = 1;

    Tensor bias{zeros({1})};

    Tensor img_patch_mat;
    Tensor kernel_mat;
    conv2d(out_tensor,
           img_patch_mat,
           kernel_mat,
           kernel,
           img,
           bias,
           1,
           0, // padding=0 for valid padding
           false,
           1);

    std::vector<float> expected = {4, 5, 4, 5, 6, 5, 4, 5, 4};
    CHECK(out_tensor.data == expected);
}


int main() {
    test_conv2d_3x3_same();
    test_conv2d_3x3_same_relu();
    test_conv2d_3x3_stride2();
    test_conv2d_3x3_valid();
    return 0;
}
