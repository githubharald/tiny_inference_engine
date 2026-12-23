#include "check.hpp"
#include "operation.h"
#include "tensor.h"

using namespace inference_engine;

void test_identity() {
    Tensor input{zeros({3, 2, 4})};
    input.get_3d(0, 0, 0) = 1.0f;
    Identity op("output", "input");
    VariableStore store;
    store["input"] = input;
    op.compute(store);
    CHECK(store["output"].shape == input.shape);
    CHECK(store["output"].data == input.data);
}

void test_logsoftmax() {
    Tensor input{zeros({3})};
    input.data[0] = 0.0f;
    input.data[1] = 1.0f;
    input.data[2] = 2.0f;
    LogSoftmax op("output", "input");
    VariableStore store;
    store["input"] = input;
    op.compute(store);
    CHECK(store.count("output") == 1);
    CHECK(store["output"].shape == input.shape);
}

void test_relu() {
    Tensor input{zeros({4})};
    input.data[0] = -1.0f;
    input.data[1] = 0.0f;
    input.data[2] = 1.0f;
    input.data[3] = -0.5f;
    Relu op("output", "input");
    VariableStore store;
    store["input"] = input;
    op.compute(store);
    CHECK(is_close(store["output"].data[0], 0.0f));
    CHECK(is_close(store["output"].data[1], 0.0f));
    CHECK(is_close(store["output"].data[2], 1.0f));
    CHECK(is_close(store["output"].data[3], 0.0f));
}

void test_maxpool() {
    Tensor input{zeros({1, 4, 4})};
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            input.get_3d(0, y, x) = float(y * 4 + x);
        }
    }
    MaxPool op("output", "input", 2, 0, 2);
    VariableStore store;
    store["input"] = input;
    op.compute(store);
    CHECK(store["output"].shape == Shape({1, 2, 2}));
}

void test_reducemean() {
    Tensor input{zeros({1, 2, 2})};
    input.get_3d(0, 0, 0) = 1.0f;
    input.get_3d(0, 0, 1) = 2.0f;
    input.get_3d(0, 1, 0) = 3.0f;
    input.get_3d(0, 1, 1) = 4.0f;
    ReduceMean op("output", "input");
    VariableStore store;
    store["input"] = input;
    op.compute(store);
    CHECK(store["output"].shape == Shape({1, 1, 1}));
    CHECK(is_close(store["output"].get_3d(0, 0, 0), 2.5f));
}

void test_linear() {
    Tensor input{zeros({2})};
    input.data[0] = 1.0f;
    input.data[1] = 2.0f;
    Tensor weight{zeros({2, 2})};
    weight.get_2d(0, 0) = 1.0f;
    weight.get_2d(0, 1) = 0.0f;
    weight.get_2d(1, 0) = 0.0f;
    weight.get_2d(1, 1) = 1.0f;
    Tensor bias{zeros({2})};
    bias.data[0] = 0.0f;
    bias.data[1] = 0.0f;
    Linear op("output", "input", "weight", "bias");
    VariableStore store;
    store["input"] = input;
    store["weight"] = weight;
    store["bias"] = bias;
    op.compute(store);
    CHECK(store["output"].shape == Shape({2}));
    CHECK(is_close(store["output"].data[0], 1.0f));
    CHECK(is_close(store["output"].data[1], 2.0f));
}

void test_add() {
    Tensor input1{zeros({4})};
    for (int i = 0; i < 4; i++) {
        input1.data[i] = float(i);
    }
    Tensor input2{zeros({4})};
    for (int i = 0; i < 4; i++) {
        input2.data[i] = float(i + 10);
    }
    Add op("output", "input1", "input2", false);
    VariableStore store;
    store["input1"] = input1;
    store["input2"] = input2;
    op.compute(store);
    CHECK(store["output"].shape == Shape({4}));
    CHECK(is_close(store["output"].data[0], 10.0f));
    CHECK(is_close(store["output"].data[1], 12.0f));
}

void test_conv() {
    Tensor input{zeros({1, 2, 2})};
    input.get_3d(0, 0, 0) = 1.0f;
    input.get_3d(0, 0, 1) = 2.0f;
    input.get_3d(0, 1, 0) = 3.0f;
    input.get_3d(0, 1, 1) = 4.0f;
    Tensor weight{zeros({1, 1, 2, 2})};
    Tensor bias{zeros({1})};
    Conv op("output", "input", "weight", "bias", 0, 1, false);
    VariableStore store;
    store["input"] = input;
    store["weight"] = weight;
    store["bias"] = bias;
    op.compute(store);
    CHECK(store["output"].shape == Shape({1, 1, 1}));
}

void test_reshape() {
    Tensor input{zeros({1, 6})};
    for (int i = 0; i < 6; i++) {
        input.get_2d(0, i) = float(i + 1);
    }
    Reshape op("output", "input", "shape");
    Tensor shape{zeros({3})};
    shape.data[0] = 1;
    shape.data[1] = 2;
    shape.data[2] = 3;
    VariableStore store;
    store["input"] = input;
    store["shape"] = shape;
    op.compute(store);
    CHECK(store["output"].shape == Shape({2, 3}));
    CHECK(store["output"].num_elements() == 6);
}

int main() {
    test_identity();
    test_logsoftmax();
    test_relu();
    test_maxpool();
    test_reducemean();
    test_linear();
    test_add();
    test_conv();
    test_reshape();
    return 0;
}
