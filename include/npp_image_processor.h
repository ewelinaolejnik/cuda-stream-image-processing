#ifndef CUDA_STREAM_IMAGE_PROCESSOR_INCLUDE_NPP_IMAGE_PROCESSOR_H_
#define CUDA_STREAM_IMAGE_PROCESSOR_INCLUDE_NPP_IMAGE_PROCESSOR_H_

#include <cstdint>
#include <string>
#include <vector>

#include "options.h"

struct ProcessingResult {
  std::vector<std::uint8_t> filtered_images;
  float elapsed_milliseconds = 0.0f;
  std::string gpu_name;
};

ProcessingResult processImagesWithNpp(
    const std::vector<std::uint8_t>& input_images, const Options& options);

#endif  // CUDA_STREAM_IMAGE_PROCESSOR_INCLUDE_NPP_IMAGE_PROCESSOR_H_
