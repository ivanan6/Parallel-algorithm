"""Image classification with colour histograms, written in a functional style.

Every CIFAR-10 class is represented by the average normalised RGB histogram of
its training images. A new image is assigned to the class whose histogram is
most similar to its own (cosine similarity). The computation is expressed with
map/reduce instead of loops.
"""
import os
import pickle
import tarfile
from collections import defaultdict
from functools import reduce
from urllib.request import urlretrieve

import numpy as np

BINS = 16
BIN_WIDTH = 256 // BINS
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']


# ---------------------------------------------------------------- CIFAR-10 loading

def download_and_extract_cifar10(root='./data'):
    """Downloads and extracts CIFAR-10 if it is not present yet."""
    url = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz'
    os.makedirs(root, exist_ok=True)
    archive = os.path.join(root, 'cifar-10-python.tar.gz')
    if not os.path.exists(archive):
        print('Downloading CIFAR-10...')
        urlretrieve(url, archive)
    extract_path = os.path.join(root, 'cifar-10-batches-py')
    if not os.path.exists(extract_path):
        print('Extracting files...')
        with tarfile.open(archive, 'r:gz') as tar:
            tar.extractall(path=root)
    return extract_path


def load_balanced_cifar10(samples_per_class=100, root='./data', train=True):
    """Returns {class name: list of 32x32x3 uint8 images} with `samples_per_class` images per class."""
    data_path = download_and_extract_cifar10(root)
    batch_files = [f'data_batch_{i}' for i in range(1, 6)] if train else ['test_batch']
    class_images = defaultdict(list)

    for batch_file in batch_files:
        with open(os.path.join(data_path, batch_file), 'rb') as f:
            batch = pickle.load(f, encoding='bytes')
        for img, label in zip(batch[b'data'], batch[b'labels']):
            name = CLASS_NAMES[label]
            if len(class_images[name]) < samples_per_class:
                class_images[name].append(img.reshape(3, 32, 32).transpose(1, 2, 0))
        if all(len(class_images[n]) >= samples_per_class for n in CLASS_NAMES):
            break
    return dict(class_images)


# ---------------------------------------------------------------- histograms (map/reduce)

def add_to_bin(counts, value):
    """Reducer: increments the bin that `value` falls into (returns a new tuple)."""
    b = int(value) // BIN_WIDTH
    return counts[:b] + (counts[b] + 1,) + counts[b + 1:]


def channel_histogram(channel):
    """Normalised histogram of one colour channel."""
    counts = reduce(add_to_bin, channel.flatten(), (0,) * BINS)
    return list(map(lambda c: c / channel.size, counts))


def image_histogram(image):
    """[R histogram, G histogram, B histogram] of an image."""
    return list(map(lambda c: channel_histogram(image[..., c]), range(3)))


def add_histograms(h1, h2):
    return list(map(lambda row1, row2: list(map(lambda a, b: a + b, row1, row2)), h1, h2))


def average_histogram(images):
    """Average histogram of a list of images."""
    total = reduce(add_histograms, map(image_histogram, images))
    return list(map(lambda row: list(map(lambda v: v / len(images), row)), total))


# ---------------------------------------------------------------- classification

def flatten(histogram):
    return reduce(lambda acc, row: acc + row, histogram, [])


def cosine_similarity(h1, h2):
    """Cosine similarity of two histograms, computed with map/reduce."""
    v1, v2 = flatten(h1), flatten(h2)
    dot = reduce(lambda acc, x: acc + x, map(lambda a, b: a * b, v1, v2), 0.0)
    norm1 = reduce(lambda acc, x: acc + x * x, v1, 0.0) ** 0.5
    norm2 = reduce(lambda acc, x: acc + x * x, v2, 0.0) ** 0.5
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def classify(image, class_histograms):
    """Returns (predicted class, similarity) for one image."""
    histogram = image_histogram(image)
    best = reduce(lambda best, item: max(best, (cosine_similarity(item[1], histogram), item[0])),
                  class_histograms.items(), (-1.0, None))
    return best[1], best[0]


def main():
    train = load_balanced_cifar10(samples_per_class=100, train=True)
    class_histograms = dict(map(lambda item: (item[0], average_histogram(item[1])), train.items()))
    print('Class histograms computed from 100 training images per class.')

    test = load_balanced_cifar10(samples_per_class=20, train=False)
    samples = [(img, name) for name, images in test.items() for img in images]
    predictions = list(map(lambda s: classify(s[0], class_histograms)[0], samples))
    correct = sum(map(lambda p, s: p == s[1], predictions, samples))
    print(f'Test accuracy on {len(samples)} images: {correct / len(samples):.3f} '
          f'(random guessing: {1 / len(CLASS_NAMES):.3f})')

    for name in CLASS_NAMES:
        class_preds = [p for p, s in zip(predictions, samples) if s[1] == name]
        print(f'  {name:<10} {sum(p == name for p in class_preds) / len(class_preds):.2f}')


if __name__ == '__main__':
    main()
