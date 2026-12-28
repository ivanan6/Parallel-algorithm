"""Parallel image processing system (multithreading + multiprocessing).

An interactive command-line system that keeps a registry of images and applies
filters (grayscale, Gaussian blur, brightness/contrast adjustment) to them.

- Every command runs in its own thread, so the prompt never blocks.
- The filters themselves run in a pool of worker processes (one per CPU core).
- Images form a dependency graph: processing an image that is itself the result
  of a pending task waits until that task is finished, and deleting an image
  waits for all tasks that produce it.

Commands:
    add <path>          copy an image into the registry
    process <json>      run a task described by a JSON file, e.g.
                        {"image_id": 0, "type": "grayscale", "processed_path": "images/gray.png"}
                        type: grayscale | gaussian_blur | adjust_brightness
                        optional: "sigma" (blur), "factor" (brightness)
    delete <id>         delete an image (after its pending tasks finish)
    list                list all images
    describe <id>       show the tasks and source images of an image
    exit                wait for all running work and quit
"""
import json
import multiprocessing as mp
import os
import shutil
import threading
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

IMAGES_DIR = 'images'
PROCESSING_DELAY = 5  # seconds; artificial delay that makes the concurrent behaviour observable


# ---------------------------------------------------------------- filters

def grayscale(image_array):
    """Luminance-weighted grayscale (ITU-R BT.601 weights)."""
    gray = image_array[..., 0] * 0.299 + image_array[..., 1] * 0.587 + image_array[..., 2] * 0.114
    return gray.astype(np.uint8)


def gaussian_blur(image_array, sigma=5):
    """Gaussian blur applied to each colour channel; an alpha channel is kept unchanged."""
    blurred = np.zeros_like(image_array)
    for channel in range(3):
        blurred[..., channel] = gaussian_filter(image_array[..., channel], sigma=sigma)
    if image_array.shape[-1] == 4:
        blurred[..., 3] = image_array[..., 3]
    return blurred


def adjust_brightness(image_array, factor=1.5):
    """Scales every pixel's distance from the per-channel mean by `factor` (clipped to 0-255)."""
    image_array = image_array.astype(np.float32)
    mean = np.mean(image_array, axis=(0, 1), keepdims=True)
    adjusted = (image_array - mean) * factor + mean
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def apply_filter(task_id, source_path, output_path, filter_type, params):
    """Runs in a worker process."""
    image = Image.open(source_path)
    if image.mode not in ('RGB', 'RGBA'):
        image = image.convert('RGB')
    array = np.array(image)

    if filter_type == 'grayscale':
        result = grayscale(array)
    elif filter_type == 'adjust_brightness':
        result = adjust_brightness(array, params.get('factor', 1.5))
    else:
        result = gaussian_blur(array, params.get('sigma', 5))

    Image.fromarray(result).save(output_path)
    time.sleep(PROCESSING_DELAY)
    return task_id


# ---------------------------------------------------------------- registry

class ImageRecord:
    def __init__(self, image_id, path, task_id=None):
        self.image_id = image_id
        self.path = path
        self.task_id = task_id      # task that produces this image (None for added images)
        self.tasks = []             # tasks that produce this image
        self.parents = []           # source images this image was derived from
        self.deleted = False


class Task:
    def __init__(self, task_id, image_id, filter_type):
        self.task_id = task_id
        self.image_id = image_id
        self.filter_type = filter_type
        self.status = 'waiting'
        self.done = threading.Event()


class ImageProcessingSystem:
    def __init__(self, pool):
        self.pool = pool
        self.images = {}
        self.tasks = {}
        self.lock = threading.Lock()
        self.print_lock = threading.Lock()
        self.threads = []
        self.next_image_id = 0
        self.next_task_id = 0

    def log(self, message):
        with self.print_lock:
            print(message)

    def _new_image(self, path, task_id=None):
        with self.lock:
            record = ImageRecord(self.next_image_id, path, task_id)
            self.images[record.image_id] = record
            self.next_image_id += 1
        return record

    # -- commands

    def add(self, path):
        destination = os.path.join(IMAGES_DIR, os.path.basename(path))
        shutil.copy(path, destination)
        record = self._new_image(destination)
        self.log(f'Added image {record.image_id}: {destination}')

    def process(self, json_path):
        with open(json_path) as f:
            params = json.load(f)
        source = self.images.get(params['image_id'])
        if source is None or source.deleted:
            self.log(f"Image {params['image_id']} does not exist")
            return

        with self.lock:
            task = Task(self.next_task_id, source.image_id, params['type'])
            self.tasks[task.task_id] = task
            self.next_task_id += 1

        result = self._new_image(params['processed_path'], task.task_id)
        result.tasks.append(task)
        result.parents = [source] + source.parents

        # The source may itself still be in production: wait for that task first.
        if source.task_id is not None:
            self.tasks[source.task_id].done.wait()

        task.status = 'processing'
        self.log(f'Task {task.task_id} started: {task.filter_type} on image {source.image_id}')
        self.pool.apply_async(apply_filter,
                              args=(task.task_id, source.path, result.path, task.filter_type, params),
                              callback=self._task_finished)

    def _task_finished(self, task_id):
        task = self.tasks[task_id]
        task.status = 'finished'
        task.done.set()
        self.log(f'Task {task_id} finished')

    def delete(self, image_id):
        record = self.images.get(int(image_id))
        if record is None or record.deleted:
            self.log(f'Image {image_id} does not exist')
            return
        for task in record.tasks:
            task.done.wait()
        record.deleted = True
        os.remove(record.path)
        self.log(f'Deleted image {record.image_id}')

    def list(self):
        lines = [f'{i} - {r.path}' for i, r in self.images.items() if not r.deleted]
        self.log('\n'.join(lines) or 'No images')

    def describe(self, image_id):
        record = self.images.get(int(image_id))
        if record is None:
            self.log(f'Image {image_id} does not exist')
            return
        lines = [f'Task: {t.task_id} ({t.filter_type}, {t.status})' for t in record.tasks]
        lines += [f'Source image: {p.image_id}' for p in record.parents]
        self.log('\n'.join(lines) or 'Original image, no tasks')

    # -- command loop

    def run_command(self, command):
        parts = command.split()
        if not parts:
            return
        handlers = {'add': self.add, 'process': self.process, 'delete': self.delete,
                    'list': self.list, 'describe': self.describe}
        handler = handlers.get(parts[0])
        if handler is None:
            self.log(f'Unknown command: {parts[0]}')
            return
        thread = threading.Thread(target=self._safe_call, args=(handler, *parts[1:]))
        self.threads.append(thread)
        thread.start()

    def _safe_call(self, handler, *args):
        try:
            handler(*args)
        except Exception as e:
            self.log(f'Error: {e}')

    def shutdown(self):
        for thread in self.threads:
            thread.join()
        self.pool.close()
        self.pool.join()


def main():
    os.makedirs(IMAGES_DIR, exist_ok=True)
    with mp.Pool(mp.cpu_count()) as pool:
        system = ImageProcessingSystem(pool)
        while True:
            command = input('> ').strip()
            if command == 'exit':
                break
            system.run_command(command)
        system.log('Waiting for running tasks...')
        system.shutdown()


if __name__ == '__main__':
    main()
