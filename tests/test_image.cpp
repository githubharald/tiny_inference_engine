#include "check.hpp"
#include "image.h"
#include <vector>

using namespace inference_engine;

void test_load_fly_image() {
    std::string fn = "data/imagenet/fly_224x224.jpg";
    auto img = load_image(fn);
    CHECK(img.shape == std::vector<int>{3, 224, 224});
}

int main() {
    test_load_fly_image();
    return 0;
}
