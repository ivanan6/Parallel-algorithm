"""Image filters implemented as CUDA kernels (PyCUDA).

Kernels:
    grayscale          one thread per pixel
    channel_sums       parallel tree reduction in shared memory + atomicAdd,
                       used to compute the mean of each colour channel
    scale_from_mean    brightness/contrast adjustment around the channel mean
    gaussian_blur      2D convolution with the filter kept in constant memory

Each filter is compared with a NumPy/SciPy CPU implementation (time and maximum
difference). Requires an NVIDIA GPU, e.g. Google Colab with a GPU runtime:

    pip install pycuda imageio scipy
    python cuda_image_filters.py photo.jpg
"""
import argparse
import math
import time

import imageio.v2 as imageio
import numpy as np
import pycuda.autoinit  # noqa: F401  (initialises the CUDA context)
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from scipy.ndimage import convolve

FILTER_SIZE = 15
SIGMA = 7.0
BRIGHTNESS_FACTOR = 5.0

KERNELS = SourceModule(r"""
#include <stdint.h>

__constant__ float gauss[225];   // FILTER_SIZE x FILTER_SIZE

__global__ void grayscale(const uint8_t *image, uint8_t *out, int height, int width)
{
    int x = threadIdx.x + blockDim.x * blockIdx.x;
    int y = threadIdx.y + blockDim.y * blockIdx.y;
    if (x < width && y < height) {
        long idx = (x + (long)y * width) * 3;
        float gray = image[idx] * 0.299f + image[idx + 1] * 0.587f + image[idx + 2] * 0.114f;
        out[x + (long)y * width] = (uint8_t)gray;
    }
}

__global__ void channel_sums(const float *image, float *sums, long n_pixels)
{
    __shared__ float r[1024];
    __shared__ float g[1024];
    __shared__ float b[1024];

    long i = threadIdx.x + (long)blockDim.x * blockIdx.x;
    unsigned int t = threadIdx.x;
    r[t] = i < n_pixels ? image[i * 3] : 0.0f;
    g[t] = i < n_pixels ? image[i * 3 + 1] : 0.0f;
    b[t] = i < n_pixels ? image[i * 3 + 2] : 0.0f;
    __syncthreads();

    for (unsigned int s = 1; s < blockDim.x; s *= 2) {
        if (t % (2 * s) == 0) {
            r[t] += r[t + s];
            g[t] += g[t + s];
            b[t] += b[t + s];
        }
        __syncthreads();
    }

    if (t == 0) {
        atomicAdd(&sums[0], r[0]);
        atomicAdd(&sums[1], g[0]);
        atomicAdd(&sums[2], b[0]);
    }
}

__global__ void scale_from_mean(const float *mean, const float *image, float *out,
                                int height, int width, float factor)
{
    int x = threadIdx.x + blockDim.x * blockIdx.x;
    int y = threadIdx.y + blockDim.y * blockIdx.y;
    if (x < width && y < height) {
        long idx = (x + (long)y * width) * 3;
        for (int c = 0; c < 3; c++) {
            float v = (image[idx + c] - mean[c]) * factor + mean[c];
            out[idx + c] = fminf(fmaxf(v, 0.0f), 255.0f);
        }
    }
}

// `padded` is the image padded by FILTER_SIZE/2 pixels on every side (edge mode).
__global__ void gaussian_blur(const float *padded, float *out, int height, int width, int filter_size)
{
    int x = threadIdx.x + blockDim.x * blockIdx.x;
    int y = threadIdx.y + blockDim.y * blockIdx.y;
    int c = threadIdx.z;
    if (x < width && y < height && c < 3) {
        int padded_width = width + filter_size - 1;
        float sum = 0.0f;
        for (int j = 0; j < filter_size; j++)
            for (int i = 0; i < filter_size; i++)
                sum += padded[((x + i) + (long)padded_width * (y + j)) * 3 + c] * gauss[i + filter_size * j];
        out[(x + (long)y * width) * 3 + c] = fminf(fmaxf(sum, 0.0f), 255.0f);
    }
}
""")

grayscale_kernel = KERNELS.get_function('grayscale')
channel_sums_kernel = KERNELS.get_function('channel_sums')
scale_kernel = KERNELS.get_function('scale_from_mean')
blur_kernel = KERNELS.get_function('gaussian_blur')


def to_gpu(*arrays):
    pointers = []
    for array in arrays:
        pointer = cuda.mem_alloc(array.nbytes)
        cuda.memcpy_htod(pointer, array)
        pointers.append(pointer)
    return pointers


def grid_2d(width, height, block=32):
    return (math.ceil(width / block), math.ceil(height / block), 1)


# ---------------------------------------------------------------- GPU filters (return result, kernel time in ms)

def grayscale_gpu(image):
    height, width, _ = image.shape
    out = np.zeros((height, width), dtype=np.uint8)
    image_gpu, out_gpu = to_gpu(np.ascontiguousarray(image), out)
    ms = grayscale_kernel(image_gpu, out_gpu, np.int32(height), np.int32(width),
                          block=(32, 32, 1), grid=grid_2d(width, height), time_kernel=True) * 1000
    cuda.memcpy_dtoh(out, out_gpu)
    return out, ms


def brightness_gpu(image, factor=BRIGHTNESS_FACTOR):
    height, width, _ = image.shape
    image = np.ascontiguousarray(image, dtype=np.float32)
    n_pixels = height * width
    sums = np.zeros(3, dtype=np.float32)
    image_gpu, sums_gpu = to_gpu(image, sums)
    ms = channel_sums_kernel(image_gpu, sums_gpu, np.int64(n_pixels),
                             block=(1024, 1, 1), grid=(math.ceil(n_pixels / 1024), 1), time_kernel=True) * 1000
    cuda.memcpy_dtoh(sums, sums_gpu)

    mean = (sums / n_pixels).astype(np.float32)
    out = np.zeros_like(image)
    mean_gpu, out_gpu = to_gpu(mean, out)
    ms += scale_kernel(mean_gpu, image_gpu, out_gpu, np.int32(height), np.int32(width), np.float32(factor),
                       block=(32, 32, 1), grid=grid_2d(width, height), time_kernel=True) * 1000
    cuda.memcpy_dtoh(out, out_gpu)
    return out.astype(np.uint8), ms


def gaussian_kernel(sigma=SIGMA, size=FILTER_SIZE):
    centre = size // 2
    y, x = np.mgrid[0:size, 0:size] - centre
    kernel = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2)).astype(np.float32)
    return kernel / kernel.sum()


def gaussian_blur_gpu(image, sigma=SIGMA, size=FILTER_SIZE):
    height, width, _ = image.shape
    cuda.memcpy_htod(KERNELS.get_global('gauss')[0], gaussian_kernel(sigma, size))
    p = size // 2
    padded = np.pad(image[..., :3], ((p, p), (p, p), (0, 0)), mode='edge').astype(np.float32)
    out = np.zeros((height, width, 3), dtype=np.float32)
    padded_gpu, out_gpu = to_gpu(padded, out)
    ms = blur_kernel(padded_gpu, out_gpu, np.int32(height), np.int32(width), np.int32(size),
                     block=(16, 16, 3), grid=grid_2d(width, height, 16), time_kernel=True) * 1000
    cuda.memcpy_dtoh(out, out_gpu)
    return out.astype(np.uint8), ms


# ---------------------------------------------------------------- CPU reference implementations

def grayscale_cpu(image):
    return (image[..., 0] * 0.299 + image[..., 1] * 0.587 + image[..., 2] * 0.114).astype(np.uint8)


def brightness_cpu(image, factor=BRIGHTNESS_FACTOR):
    image = image.astype(np.float32)
    mean = image.mean(axis=(0, 1), keepdims=True)
    return np.clip((image - mean) * factor + mean, 0, 255).astype(np.uint8)


def gaussian_blur_cpu(image, sigma=SIGMA, size=FILTER_SIZE):
    kernel = gaussian_kernel(sigma, size)
    channels = [convolve(image[..., c].astype(np.float32), kernel, mode='nearest') for c in range(3)]
    return np.clip(np.stack(channels, axis=-1), 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('image', help='input image (RGB)')
    args = parser.parse_args()

    image = np.asarray(imageio.imread(args.image), dtype=np.uint8)[..., :3]
    print(f'Image: {image.shape[1]}x{image.shape[0]}')

    filters = [('grayscale', grayscale_gpu, grayscale_cpu),
               ('brightness', brightness_gpu, brightness_cpu),
               ('gaussian_blur', gaussian_blur_gpu, gaussian_blur_cpu)]
    for name, gpu_filter, cpu_filter in filters:
        gpu_result, gpu_ms = gpu_filter(image)
        start = time.perf_counter()
        cpu_result = cpu_filter(image)
        cpu_ms = (time.perf_counter() - start) * 1000
        diff = np.abs(gpu_result.astype(int) - cpu_result.astype(int)).max()
        print(f'{name:<14} GPU kernel {gpu_ms:8.2f} ms | CPU {cpu_ms:8.2f} ms | max difference {diff}')
        imageio.imwrite(f'{name}.png', gpu_result)


if __name__ == '__main__':
    main()
