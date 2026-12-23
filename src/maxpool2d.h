#ifndef CPP_MAXPOOL2D_H
#define CPP_MAXPOOL2D_H

#include "tensor.h"

namespace inference_engine {
    /// applies max pooling over input tensor
    void maxpool2d(const Tensor &in_tensor,
                   Tensor &out_tensor,
                   int kernel,
                   int pad,
                   int stride,
                   int max_num_shards);
}

#endif //CPP_MAXPOOL2D_H
