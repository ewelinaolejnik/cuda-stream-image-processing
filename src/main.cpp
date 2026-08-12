#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "image_data.h"
#include "npp_image_processor.h"
#include "options.h"

namespace {

constexpr char kOutputDirectory[] = "data/results";

void writePgmImage(const std::string& filename,
                   const std::vector<std::uint8_t>& pixels, int image_width,
                   int image_height) {
  std::ofstream image_file(filename, std::ios::binary);
  if (!image_file) {
    throw std::runtime_error("Could not open image output file.");
  }
  image_file << "P5\n" << image_width << ' ' << image_height << "\n255\n";
  image_file.write(reinterpret_cast<const char*>(pixels.data()),
                   static_cast<std::streamsize>(pixels.size()));
}

void writeResults(const std::vector<std::uint8_t>& input_images,
                  const ProcessingResult& result, const Options& options) {
  std::filesystem::create_directories(kOutputDirectory);
  const std::size_t pixels_per_image =
      static_cast<std::size_t>(options.image_width) * options.image_height;
  std::vector<std::uint8_t> input_image(input_images.begin(),
                                        input_images.begin() + pixels_per_image);
  std::vector<std::uint8_t> filtered_image(result.filtered_images.begin(),
                                           result.filtered_images.begin() +
                                               pixels_per_image);
  writePgmImage(std::string(kOutputDirectory) + "/input_0000.pgm", input_image,
                options.image_width, options.image_height);
  writePgmImage(std::string(kOutputDirectory) + "/filtered_0000.pgm",
                filtered_image, options.image_width, options.image_height);
}

}  // namespace

int main(int argument_count, char** arguments) {
  try {
    const Options options = parseOptions(argument_count, arguments);
    const std::vector<std::uint8_t> input_images =
        generateImages(options.image_count, options.image_width,
                       options.image_height);
    const ProcessingResult result = processImagesWithNpp(input_images, options);
    writeResults(input_images, result, options);

    std::cout << std::fixed << std::setprecision(3)
              << "GPU: " << result.gpu_name << "\n"
              << "Dataset: " << options.image_count << " grayscale images x "
              << options.image_width << " x " << options.image_height << " pixels\n"
              << "CUDA streams: " << options.stream_count << "\n"
              << "GPU operation: NPP 5x5 box filter\n"
              << "GPU pipeline time: " << result.elapsed_milliseconds << " ms\n"
              << "Wrote data/results/input_0000.pgm and "
                 "data/results/filtered_0000.pgm\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 1;
  }
}
