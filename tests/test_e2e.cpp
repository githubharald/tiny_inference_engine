#include "check.hpp"
#include "core.h"
#include "model.h"
#include "image.h"
#include "utils.h"

using namespace inference_engine;


void test_mnist_e2e() {
    // load image
    const auto img = load_image("data/mnist/image/2.jpg");
    CHECK(img.shape.size() == 3);

    // load model
    const std::string model_path = "data/mnist/model/";
    auto model = Model(model_path);
    const auto labels = load_labels(model_path);

    // run inference
    const auto prob_tensor = softmax(model.compute(img));
    const auto pred_class = argmax(prob_tensor);

    // check prediction is 2
    CHECK(labels[pred_class] == "2");
    CHECK(is_close(prob_tensor.data[2], 0.998704));
}

void test_optimization_e2e() {
    // load image
    const auto img = load_image("data/mnist/image/2.jpg");
    CHECK(img.shape.size() == 3);

    // load model (will pick up existing optimization.txt if present)
    const std::string model_path = "data/mnist/model/";
    auto model = Model(model_path);
    const auto labels = load_labels(model_path);

    // baseline inference
    const auto baseline_prob = softmax(model.compute(img));
    const auto baseline_pred = argmax(baseline_prob);
    CHECK(labels[baseline_pred] == "2");

    // run optimization
    model.optimize(img);

    // verify same result after optimization
    const auto optimized_prob = softmax(model.compute(img));
    const auto optimized_pred = argmax(optimized_prob);
    CHECK(labels[optimized_pred] == "2");
    CHECK(is_close(baseline_prob.data[baseline_pred], optimized_prob.data[optimized_pred]));
}

int main() {
    test_mnist_e2e();
    test_optimization_e2e();
    return 0;
}
