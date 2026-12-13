#include "image.hh"
#include "pipeline.hh"
#include "fix_cpu.cuh"
#include "gpu/fix_gpu.cuh"
#include "gpu/fix_gpu_industrial.cuh"

#include <vector>
#include <iostream>
#include <algorithm>
#include <filesystem>
#include <numeric>
#include <optional>
#include <string>
#include <cstdlib>
#include <cstring>
#include <chrono>

#include <nvtx3/nvtx3.hpp>
#include <cuda/buffer>

enum class Mode { Cpu, Gpu, Industrial, Check, CheckIndustrial };

static Mode parse_mode(int argc, char* argv[])
{
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--mode")
        {
            const std::string m = argv[i + 1];
            if (m == "cpu")   return Mode::Cpu;
            if (m == "gpu")   return Mode::Gpu;
            if (m == "industrial")   return Mode::Industrial;
            if (m == "check") return Mode::Check;
            if (m == "check-industrial") return Mode::CheckIndustrial;
            std::cerr << "Unknown mode: " << m << " (cpu|gpu|industrial|check|check-industrial)" << std::endl;
            std::exit(1);
        }
    return Mode::Cpu;
}

static bool parse_stats(int argc, char* argv[])
{
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--stats")
            return true;
    return false;
}

static std::string parse_input(int argc, char* argv[])
{
    for (int i = 1; i < argc; ++i)
    {
        if (std::string(argv[i]) == "--input")
        {
            if (i + 1 < argc)
                return argv[i + 1];

            std::cerr << "Missing path after --input\n";
            std::exit(1);
        }
    }

    std::cerr << "Usage: " << argv[0]
              << " --input <file|directory> --mode <cpu|gpu|industrial|check|check-industrial>\n";
    std::exit(1);
}


int main(int argc, char* argv[])
{
    const Mode mode = parse_mode(argc, argv);
    const bool stats = parse_stats(argc, argv);

    // -- Pipeline initialization

    std::cout << "File loading..." << std::endl;

    // - Get file paths

    namespace fs = std::filesystem;

    const fs::path input = parse_input(argc, argv);
    std::vector<std::string> filepaths;

    if (fs::is_regular_file(input))
    {
        // Single file
        filepaths.push_back(input.string());
    }
    else if (fs::is_directory(input))
    {
        // Directory (recursive)
        for (const auto& entry : fs::recursive_directory_iterator(input))
        {
            if (entry.is_regular_file())
                filepaths.push_back(entry.path().string());
        }
    }
    else
    {
        std::cerr << "Invalid input: " << input << std::endl;
        return 1;
    }

    std::sort(filepaths.begin(), filepaths.end());

    if (filepaths.empty())
    {
        std::cerr << "No files found!" << std::endl;
        return 1;
    }

    std::cout << "Found " << filepaths.size() << " files\n";

    // - Init pipeline object

    Pipeline pipeline(filepaths);

    const int nb_images = pipeline.images.size();
    std::vector<Image> images(nb_images);

    constexpr int max_gpu_streams = 8;
    std::vector<cuda::stream> gpu_streams;
    std::optional<cuda::device_memory_pool_ref> gpu_memory_pool;

    if (mode == Mode::Gpu || mode == Mode::Check)
    {
        const cuda::device_ref device{0};
        const int stream_count = std::min(max_gpu_streams, nb_images);
        gpu_streams.reserve(stream_count);
        for (int i = 0; i < stream_count; ++i)
            gpu_streams.emplace_back(device);
        gpu_memory_pool.emplace(cuda::device_default_memory_pool(device));

        nvtx3::scoped_range range("GPU memory pool warmup");
        auto& warmup_stream = gpu_streams.front();
        {
            const auto size = pipeline.images.front().size();
            cuda::device_buffer<int> warmup_buffer(warmup_stream, *gpu_memory_pool, size, cuda::no_init);
        }
        warmup_stream.sync();
    }

    std::cout << "Done, starting compute" << std::endl;

    std::vector<Image> refs;
    const bool is_check = (mode == Mode::Check || mode == Mode::CheckIndustrial);
    if (is_check)
        refs.resize(nb_images);

    const auto compute_start = std::chrono::steady_clock::now();

    {
        nvtx3::scoped_range range("fix and compute total images");

        #pragma omp parallel for
        for (int i = 0; i < nb_images; ++i)
        {
            auto& image = images[i];
            image = pipeline.get_image(i);

            // Keep a CPU-fixed copy of the image to compare with
            if (is_check)
            {
                refs[i] = image;
                const std::size_t bytes = image.size() * sizeof(*image.buffer);
                refs[i].buffer = static_cast<decltype(refs[i].buffer)>(std::malloc(bytes));
                std::memcpy(refs[i].buffer, image.buffer, bytes);
                fix_image_cpu(refs[i]);
            }

            switch (mode)
            {
                case Mode::Cpu:
                {
                    fix_image_cpu(image);
                    const int image_size = image.width * image.height;
                    image.to_sort.total = std::reduce(image.buffer, image.buffer + image_size, 0);
                    break;
                }
                case Mode::Gpu:
                case Mode::Check:
                {
                    auto& stream = gpu_streams[i % gpu_streams.size()];

                    const int image_size = image.width * image.height;
                    const int size = image.size();

                    cuda::device_buffer<int> buffer(
                        stream,
                        *gpu_memory_pool,
                        size,
                        cuda::no_init
                    );

                    cudaMemcpyAsync(
                        buffer.data(),
                        image.buffer,
                        size * sizeof(int),
                        cudaMemcpyHostToDevice,
                        stream.get()
                    );

                    cuda::std::span<int> input_pixels(buffer.data(), size);
                    auto fixed_pixels = fix_image_gpu(input_pixels, stream, *gpu_memory_pool, image_size);

                    int total;
                    compute_total_gpu({fixed_pixels.data(), fixed_pixels.size()}, input_pixels,
                                      total, stream, *gpu_memory_pool);

                    cudaMemcpyAsync(
                        image.buffer,
                        fixed_pixels.data(),
                        fixed_pixels.size() * sizeof(int),
                        cudaMemcpyDeviceToHost,
                        stream.get()
                    );
                    stream.sync();

                    image.to_sort.total = total;
                    break;
                }
                case Mode::Industrial:
                case Mode::CheckIndustrial:
                    // Also computes image.to_sort.total
                    fix_image_industrial(image);
                    break;
            }
        }

        if (mode != Mode::Cpu)
            cudaDeviceSynchronize();
    }

    if (stats)
    {
        const double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - compute_start).count();
        std::cout << "[STATS] " << nb_images << " images, total compute : " << total_ms
                  << " ms, average per image : " << total_ms / nb_images << " ms" << std::endl;
    }
    
    if (is_check)
    {
        int nb_errors = 0;
        for (int i = 0; i < nb_images; ++i)
        {
            const int image_size = images[i].width * images[i].height;
            const int ref_total = std::reduce(refs[i].buffer, refs[i].buffer + image_size, 0);

            if (!std::equal(images[i].buffer, images[i].buffer + image_size, refs[i].buffer))
            {
                std::cerr << "[CHECK] Image #" << i << " : pixels differ" << std::endl;
                ++nb_errors;
            }
            if (images[i].to_sort.total != ref_total)
            {
                std::cerr << "[CHECK] Image #" << i << " : total differs (gpu="
                          << images[i].to_sort.total << ", cpu=" << ref_total << ")" << std::endl;
                ++nb_errors;
            }
        }
        const char* ok_msg = (mode == Mode::CheckIndustrial) ? "[CHECK] OK, INDUSTRIAL == CPU"
                                                             : "[CHECK] OK, GPU == CPU";
        std::cout << (nb_errors == 0 ? ok_msg : "[CHECK] FAILED") << std::endl;

        for (int i = 0; i < nb_images; ++i)
            free(refs[i].buffer);
    }

    // Sort vector positions by total. File IDs are used for output.
    std::vector<std::size_t> sorted_indices(images.size());
    std::iota(sorted_indices.begin(), sorted_indices.end(), std::size_t{0});

    // TODO OPTIONAL : make it GPU compatible (aka faster)
    std::sort(sorted_indices.begin(), sorted_indices.end(), [&images](std::size_t a, std::size_t b) {
        return images[a].to_sort.total < images[b].to_sort.total;
    });

    for (const auto index : sorted_indices)
    {
        const auto& image = images[index];
        const auto id = image.to_sort.id;
        std::cout << "Image #" << id << " total : " << image.to_sort.total << std::endl;
        image.write("Image#" + std::to_string(id) + ".pgm");
    }

    std::cout << "Done, the internet is safe now :)" << std::endl;

    // Cleaning
    // TODO : Don't forget to update this if you change allocation style
    for (int i = 0; i < nb_images; ++i)
        //free(images[i].buffer);
        cudaFreeHost(images[i].buffer);
    return 0;
}
