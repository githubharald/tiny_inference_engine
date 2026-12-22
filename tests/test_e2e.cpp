#include "check.hpp"
#include "core.h"
#include "model.h"
#include "image.h"
#include "utils.h"

using namespace inference_engine;


void test_mnist_e2e() {
    // load image
    std::string img_path = "data/mnist/image/2.jpg";
    const auto img = load_image(img_path);
    CHECK(img.shape.size() == 3);

    // load model
    std::string model_path = "data/mnist/model/";
    auto model = Model(model_path);
    const auto labels = load_labels(model_path);

    // run inference
    const auto prob_tensor = softmax(model.compute(img));
    const auto pred_class = argmax(prob_tensor);

    // check prediction is 2
    CHECK(labels[pred_class] == "2");
    CHECK(is_close(prob_tensor.data[2], 0.998704));
}

int main() {
    test_mnist_e2e();
    return 0;
}
