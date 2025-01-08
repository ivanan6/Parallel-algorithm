from functools import reduce
from math import sqrt

from PIL import Image
import numpy as np
from numpy.ma.core import array
import pickle
import numpy as np
import os
from urllib.request import urlretrieve
import tarfile
from collections import defaultdict
import matplotlib.pyplot as plt


def plot_histograms(histograms, bins_num):
    colors = ['red', 'green', 'blue']  # boje za svaku komponentu
    labels = ['Red', 'Green', 'Blue']  # oznake za komponente

    # petlja kroz tri komponente(R, G, B)
    for i in range(3):
        plt.plot(histograms[i], color=colors[i], label=f'{labels[i]} Component')

    # plt.ylim(0, 1)  #Y-osa od 0 do 1
    # plt.title('Normalized Color Histograms')
    # plt.xlabel('Bins')
    # plt.ylabel('Frequency')
    # plt.legend()
    # plt.show()

    print(f"BINS: ")
    bin_width = 256 // bins_num
    for i in range(bins_num):
        start = i * bin_width
        end = (i + 1) * bin_width
        print(f"\t Bin {i}: {start}-{end}")

    print("Normalized Histograms (RGB):")
    for i in range(3):
        print(f"\t {labels[i]} histogram:  {histograms[i]}")


def download_and_extract_cifar10(root='./data'):
    """
    Download and extract CIFAR-10 dataset if it doesn't exist.
    """
    url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    filename = "cifar-10-python.tar.gz"
    if not os.path.exists(root):
        os.makedirs(root)

    filepath = os.path.join(root, filename)

    if not os.path.exists(filepath):
        print("Downloading CIFAR-10...")
        urlretrieve(url, filepath)

    extract_path = os.path.join(root, 'cifar-10-batches-py')
    if not os.path.exists(extract_path):
        print("Extracting files...")
        with tarfile.open(filepath, 'r:gz') as tar:
            tar.extractall(path=root)

    return extract_path


def load_batch(file_path):
    """
    Load a single CIFAR-10 batch file.
    """
    with open(file_path, 'rb') as f:
        batch = pickle.load(f, encoding='bytes')
    return batch


def load_balanced_cifar10(samples_per_class=100, root='./data', train=True):
    """
    Load a balanced subset of CIFAR-10 images into a dictionary.

    Args:
        samples_per_class (int): Number of samples to load per class
        root (str): Root directory to store/load CIFAR-10 data
        train (bool): Whether to load from training or test set

    Returns:
        dict: Dictionary with class names as keys and lists of numpy arrays (3x32x32) as values
    """
    # Define the class names
    class_names = [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]

    # Download and extract the dataset if needed
    data_path = download_and_extract_cifar10(root)

    # Initialize dictionary to store images by class
    class_images = defaultdict(list)
    class_counts = {name: 0 for name in class_names}

    if train:
        # Load training batches (1-5)
        batch_files = [f'data_batch_{i}' for i in range(1, 6)]
    else:
        # Load test batch
        batch_files = ['test_batch']

    # Process each batch file
    for batch_file in batch_files:
        batch_path = os.path.join(data_path, batch_file)
        batch = load_batch(batch_path)

        # Get images and labels
        images = batch[b'data']
        labels = batch[b'labels']

        # Process each image
        for img, label in zip(images, labels):
            class_name = class_names[label]

            # If we haven't collected enough samples for this class
            if class_counts[class_name] < samples_per_class:
                # Reshape from (3072,) to (32, 32, 3)
                img_reshaped = img.reshape(3, 32, 32).transpose(1, 2, 0)

                # Add to our collection
                class_images[class_name].append(img_reshaped)
                class_counts[class_name] += 1

            # Check if we've collected enough samples for all classes
            if all(count >= samples_per_class for count in class_counts.values()):
                break

        # If we have enough samples, stop processing batches
        if all(count >= samples_per_class for count in class_counts.values()):
            break

    # Convert defaultdict to regular dict
    return dict(class_images)


# Example usage:
"""
# Load 100 images per class from the training set
balanced_cifar = load_balanced_cifar10(samples_per_class=100)

# Access images for a specific class
airplanes = balanced_cifar['airplane']  # List of 100 numpy arrays (3x32x32)

# Print shapes to verify
for class_name, images in balanced_cifar.items():
    print(f"{class_name}: {len(images)} images, shape: {images[0].shape}")
"""

# Display the image
# plt.figure(figsize=(3, 3))
# plt.imshow(airplane)
# plt.axis('off')
# plt.show()


balanced_cifar = load_balanced_cifar10(samples_per_class=100)
airplane = balanced_cifar['airplane'][1]
airplanes = balanced_cifar['airplane']


bins = 16
br_pixela = 0
zero_matrix = np.zeros((3, 16), dtype=int)


def ucitavanjeIzDict(a):
    key, val = a
    return key, prosecniHistogramKlase(val)


def prosecniHistogramKlase(data):
    d = list(map(izracunajHistogram, data))
    sabrani = reduce(izdvojRed, d, zero_matrix)
    prosek = list(map(podeli, sabrani))
    return prosek


def izracunajHistogram(i):
    # image = Image.open("image1.jpg")
    # i = np.array(image)
    r = i[:, :, 0].flatten()
    g = i[..., 1].flatten()
    b = i[..., 2].flatten()

    global br_pixela
    br_pixela = 32 * 32

    array = [0] * 16
    r_bins = list(map(normalizuj, reduce(smestiUBin, r, array)))
    g_bins = list(map(normalizuj, reduce(smestiUBin, g, array)))
    b_bins = list(map(normalizuj, reduce(smestiUBin, b, array)))

    return [r_bins, g_bins, b_bins]


def smestiUBin(array, x):
    bin = x // 16
    array[bin] += 1
    return array


def normalizuj(x):
    return x / br_pixela


def izdvojRed(k, a):
    return list(map(izdvojElement, k, a))


def izdvojElement(a, b):
    return list(map(saberi, a, b))


def saberi(a, b):
    return a + b


def podeli(a):
    return list(map(podeliElement, a))


def podeliElement(a):
    return a / 100


def klasifikator(a):
    histogramSlike = izracunajHistogram(a)
    rez = reduce(uporedi, histogramiKlasa, (histogramSlike, 0, ''))
    # print(rez)
    return rez[2], rez[1]


def uporedi(akumulator, element):
    slika, max, klasa = akumulator
    print(element[0])
    print(kosinusnaSlicnost(element[1], slika))
    print(slika)
    if (max < kosinusnaSlicnost(element[1], slika)):
        max = kosinusnaSlicnost(element[1], slika)
        klasa = element[0]

    print(max)
    return slika, max, klasa



def kosinusnaSlicnost(hist1, hist2):
    flat_hist1 = np.array(hist1)
    flat_hist2 = np.array(hist2)

    flat_hist1 = flat_hist1.flatten()
    flat_hist2 = flat_hist2.flatten()

    dot_product = np.dot(flat_hist1, flat_hist2)
    norm1 = np.linalg.norm(flat_hist1)  # duzina prvog vektora
    norm2 = np.linalg.norm(flat_hist2)  # duzina drugog vektora

    # provera zbog deljenja s nulom
    if norm1 == 0 or norm2 == 0:
        # ako je jedan vektor nula, slicnost je 0
        return 0.0

    # kosinusna slicnost
    similarity = dot_product / (norm1 * norm2)
    return similarity



def kosinusnaSlicnostMapReduce(hist1, hist2):
    def spoji(acc, x):
        return acc + x

    oneD = reduce(spoji, hist1, [])
    print(oneD)
    oneD1 = reduce(spoji, hist2, [])
    niz = [oneD1,oneD]

    def saberi(acc, e):
        return acc + e

    def pomnozi(acc, elem):
        return acc * elem

    def skalarni(acc, elem):
        # x,y = elem
        print(acc, elem)
        return list(map(pomnozi, acc, elem))

    dot_product = reduce(saberi, reduce(skalarni, niz, [1]*16), 0)

    def norma(x):
        return x * x

    norm1 =  sqrt(reduce(saberi,map(norma,oneD),0))
    norm2 =sqrt(reduce(saberi,map(norma,oneD),0))

    #provera zbog deljenja s nulom
    if norm1 == 0 or norm2 == 0:
        #ako je jedan vektor nula, slicnost je 0
        return 0.0

    #kosinusna slicnost
    similarity = dot_product / (norm1 * norm2)
    return similarity




#main

automobile = balanced_cifar['automobile']
bird = balanced_cifar['bird']
cat = balanced_cifar['cat']
deer = balanced_cifar['deer']
dog = balanced_cifar['dog']
frog = balanced_cifar['frog']
horse = balanced_cifar['horse']
ship = balanced_cifar['ship']
truck = balanced_cifar['truck']

histogramiKlasa = list(map(ucitavanjeIzDict, balanced_cifar.items()))
print((histogramiKlasa))

test_slike = [horse[0], horse[15], automobile[5], frog[2], automobile[15], truck[87], ship[31], bird[40],deer[32], frog[22]]
test = list(map(klasifikator, test_slike))
print(test)