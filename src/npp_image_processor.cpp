#include "npp_image_processor.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <npp.h>
#include <nppi_filtering_functions.h>

namespace {

constexpr int kFilterWidth = 5;
constexpr int kFilterRadius = kFilterWidth / 2;

void checkCuda(cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
  }
}

void checkNpp(NppStatus result, const char* operation) {
  if (result != NPP_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed with NPP status " +
                             std::to_string(static_cast<int>(result)) + ".");
  }
}

}  // namespace

ProcessingResult processImagesWithNpp(
    const std::vector<std::uint8_t>& input_images, const Options& options) {
  checkCuda(cudaSetDevice(0), "cudaSetDevice");

  cudaDeviceProp device_properties{};
  checkCuda(cudaGetDeviceProperties(&device_properties, 0),
            "cudaGetDeviceProperties");
  const std::size_t pixels_per_image =
      static_cast<std::size_t>(options.image_width) * options.image_height;
  if (input_images.size() != options.image_count * pixels_per_image) {
    throw std::runtime_error("Input image data does not match the dimensions.");
  }

  ProcessingResult result;
  result.gpu_name = device_properties.name;
  result.filtered_images.resize(input_images.size());
  const int images_per_stream =
      (options.image_count + options.stream_count - 1) / options.stream_count;
  const std::size_t chunk_bytes = images_per_stream * pixels_per_image;
  const int image_step = options.image_width * sizeof(std::uint8_t);
  const NppiSize filter_size{kFilterWidth, kFilterWidth};
  const NppiPoint filter_anchor{kFilterRadius, kFilterRadius};
  const NppiSize roi_size{options.image_width - 2 * kFilterRadius,
                          options.image_height - 2 * kFilterRadius};

  std::vector<cudaStream_t> streams(options.stream_count);
  std::vector<Npp8u*> device_inputs(options.stream_count);
  std::vector<Npp8u*> device_outputs(options.stream_count);
  for (int stream_index = 0; stream_index < options.stream_count;
       ++stream_index) {
    checkCuda(cudaStreamCreateWithFlags(&streams[stream_index],
                                        cudaStreamNonBlocking),
              "cudaStreamCreateWithFlags");
    checkCuda(cudaMalloc(&device_inputs[stream_index], chunk_bytes),
              "cudaMalloc input images");
    checkCuda(cudaMalloc(&device_outputs[stream_index], chunk_bytes),
              "cudaMalloc output images");
  }

  cudaEvent_t start_event;
  cudaEvent_t end_event;
  checkCuda(cudaEventCreate(&start_event), "cudaEventCreate start");
  checkCuda(cudaEventCreate(&end_event), "cudaEventCreate end");
  checkCuda(cudaEventRecord(start_event), "cudaEventRecord start");

  for (int stream_index = 0; stream_index < options.stream_count;
       ++stream_index) {
    const int first_image = stream_index * images_per_stream;
    const int image_count =
        std::min(images_per_stream, options.image_count - first_image);
    if (image_count <= 0) {
      continue;
    }
    const std::size_t transfer_bytes = image_count * pixels_per_image;
      checkCuda(cudaMemcpyAsync(device_inputs[stream_index],
                              input_images.data() +
                                  first_image * pixels_per_image,
                              transfer_bytes, cudaMemcpyHostToDevice,
                              streams[stream_index]),
              "cudaMemcpyAsync host-to-device");

    // Preserve the original border pixels, which the valid-region filter
    // intentionally does not overwrite.
    checkCuda(cudaMemcpyAsync(device_outputs[stream_index],
                              device_inputs[stream_index], transfer_bytes,
                              cudaMemcpyDeviceToDevice, streams[stream_index]),
              "cudaMemcpyAsync device-to-device");

    // One NPP GPU image-processing kernel call per image: a 5x5 box filter.
    checkNpp(nppSetStream(streams[stream_index]), "nppSetStream");
    for (int image_index = 0; image_index < image_count; ++image_index) {
      const std::size_t offset = image_index * pixels_per_image;
      const Npp8u* source = device_inputs[stream_index] + offset;
      Npp8u* destination = device_outputs[stream_index] + offset +
                          kFilterRadius * image_step + kFilterRadius;
      checkNpp(nppiFilterBox_8u_C1R(source, image_step, destination,
                                    image_step, roi_size, filter_size,
                                    filter_anchor),
               "nppiFilterBox_8u_C1R");
    }

    checkCuda(cudaMemcpyAsync(result.filtered_images.data() +
                                  first_image * pixels_per_image,
                              device_outputs[stream_index], transfer_bytes,
                              cudaMemcpyDeviceToHost, streams[stream_index]),
              "cudaMemcpyAsync device-to-host");
  }

  for (cudaStream_t stream : streams) {
    checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  }
  checkCuda(cudaEventRecord(end_event), "cudaEventRecord end");
  checkCuda(cudaEventSynchronize(end_event), "cudaEventSynchronize end");
  checkCuda(cudaEventElapsedTime(&result.elapsed_milliseconds, start_event,
                                 end_event),
            "cudaEventElapsedTime");

  for (int stream_index = 0; stream_index < options.stream_count;
       ++stream_index) {
    cudaFree(device_inputs[stream_index]);
    cudaFree(device_outputs[stream_index]);
    cudaStreamDestroy(streams[stream_index]);
  }
  cudaEventDestroy(start_event);
  cudaEventDestroy(end_event);
  return result;
}
