#include "image_data.h"

#include <cstddef>
#include <random>

std::vector<std::uint8_t> generateImages(int image_count, int image_width,
                                         int image_height) {
  const std::size_t pixels_per_image =
      static_cast<std::size_t>(image_width) * image_height;
  std::vector<std::uint8_t> images(image_count * pixels_per_image);
  std::mt19937 generator(20260812);
  std::normal_distribution<float> noise(0.0f, 20.0f);

  for (int image_index = 0; image_index < image_count; ++image_index) {
    for (int y = 0; y < image_height; ++y) {
      for (int x = 0; x < image_width; ++x) {
        const int checkerboard = ((x / 32) + (y / 32) + image_index) % 2;
        const int gradient = (x * 160) / image_width +
                             (y * 50) / image_height;
        const int intensity = gradient + checkerboard * 35 +
                              static_cast<int>(noise(generator));
        images[static_cast<std::size_t>(image_index) * pixels_per_image +
               static_cast<std::size_t>(y) * image_width + x] =
            static_cast<std::uint8_t>(intensity < 0 ? 0 :
                                      (intensity > 255 ? 255 : intensity));
      }
    }
  }
  return images;
}
