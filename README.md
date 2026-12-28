# Parallel Algorithms: Image Processing

Three projects from the Parallel Algorithms course, each showing a different model of parallelism on image-processing tasks.

| Project | Parallelism | What it does |
|---|---|---|
| [`1_parallel_image_processing`](1_parallel_image_processing/image_processing_system.py) | multithreading + multiprocessing | Interactive system that applies filters (grayscale, Gaussian blur, brightness) to registered images |
| [`2_histogram_classifier`](2_histogram_classifier/histogram_classifier.py) | functional map/reduce | CIFAR-10 classification by colour histograms and cosine similarity |
| [`3_cuda_image_filters`](3_cuda_image_filters/cuda_image_filters.py) | GPU (CUDA, PyCUDA) | The same filters as CUDA kernels, compared with CPU implementations |

## 1. Parallel image processing system

Every command runs in its own thread, so the prompt never blocks; the filters run in a pool of worker processes (one per CPU core). Images form a dependency graph: a task whose input is the output of a pending task waits for it (`threading.Event`), and deleting an image waits for all tasks that produce it.

```bash
cd 1_parallel_image_processing
python image_processing_system.py
> add photo.jpg
> process task.json      # {"image_id": 0, "type": "gaussian_blur", "processed_path": "images/blur.png"}
> describe 1
> list
> exit
```

Filter types: `grayscale`, `gaussian_blur` (optional `sigma`), `adjust_brightness` (optional `factor`). Each task has an artificial 5-second delay so that concurrent processing and waiting on dependencies can be observed.

## 2. Colour-histogram classifier

Each CIFAR-10 class is represented by the average normalised 16-bin RGB histogram of 100 training images; a test image is assigned to the class with the most similar histogram (cosine similarity). All computation is written with `map`/`reduce` and pure functions instead of loops.

```bash
cd 2_histogram_classifier
python histogram_classifier.py    # downloads CIFAR-10 (~170 MB) on first run
```

Result: **18.5%** accuracy on 200 test images (random guessing: 10%). Colour alone separates some classes (airplane, ship, frog) but not others (cat, dog, horse).

## 3. CUDA image filters

- `grayscale`: one thread per pixel.
- `channel_sums` + `scale_from_mean`: brightness/contrast adjustment; the channel means are computed with a parallel tree reduction in shared memory and `atomicAdd`.
- `gaussian_blur`: 15×15 convolution with the filter in constant memory and one thread per pixel and channel.

Each filter is timed and compared with a NumPy/SciPy CPU implementation. Requires an NVIDIA GPU, e.g. Google Colab with a GPU runtime:

```bash
pip install pycuda imageio scipy
python 3_cuda_image_filters/cuda_image_filters.py photo.jpg
```
