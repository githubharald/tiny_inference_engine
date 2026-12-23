#ifndef CPP_CONV2D_H
#define CPP_CONV2D_H

#include "tensor.h"

namespace inference_engine {
    /// convolution gets converted to matrix multiplication, fastest option here
    void conv2d(Tensor &out_tensor,
                Tensor &img_patch_mat,
                Tensor &kernel_mat,
                const Tensor &kernel,
                const Tensor &in_tensor,
                const Tensor &bias,
                int stride,
                int padding,
                bool apply_relu,
                int max_num_shards
    );

    /// compute output shape for conv2d given input shape, kernel, stride, and padding
    std::vector<int> conv2d_output_shape(const Tensor &in_tensor,
                                         const Tensor &kernel,
                                         int stride,
                                         int padding
    );
}

#endif //CPP_CONV2D_H
