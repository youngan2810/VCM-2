import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


class VimeoSeptuplet(Dataset):
    """Vimeo-90K septuplet loader for 1 reference + N loss-bearing P frames.

    Training crop/window randomness is deterministic from (seed, epoch, index).
    This makes epoch-boundary resume reproducible regardless of DataLoader worker
    scheduling. Call set_epoch(epoch) before creating each epoch iterator.
    """

    def __init__(
        self,
        root,
        crop_size=256,
        p_frames=5,
        list_name="sep_trainlist.txt",
        random_crop=True,
        random_temporal_window=True,
        indices=None,
        seed=0,
    ):
        self.root = Path(root)
        self.sequence_root = self.root / "sequences"
        list_path = self.root / list_name
        if not self.sequence_root.is_dir() or not list_path.is_file():
            raise FileNotFoundError(
                f"{self.root} must contain sequences/ and {list_name}"
            )
        sequences = [x.strip() for x in list_path.read_text().splitlines() if x.strip()]
        if indices is not None:
            sequences = [sequences[i] for i in indices]
        if not sequences:
            raise ValueError("No Vimeo sequences selected")
        self.sequences = sequences
        self.crop_size = int(crop_size)
        self.p_frames = int(p_frames)
        self.random_crop = bool(random_crop)
        self.random_temporal_window = bool(random_temporal_window)
        self.seed = int(seed)
        self.epoch = 0
        frame_count = 1 + self.p_frames
        if not 2 <= frame_count <= 7:
            raise ValueError("1 reference + p_frames must fit in a 7-frame septuplet")

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def _rng(self, index: int):
        # Stable integer mix; do not use Python hash() because it is process-salted.
        seed = (
            (self.seed & 0xFFFFFFFF) * 1_000_003
            + (self.epoch & 0xFFFFFFFF) * 97_409
            + (int(index) & 0xFFFFFFFF) * 65_537
        ) & 0xFFFFFFFFFFFFFFFF
        return random.Random(seed)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        rng = self._rng(index)
        needed = 1 + self.p_frames
        max_start = 8 - needed
        start = rng.randint(1, max_start) if self.random_temporal_window else 1
        folder = self.sequence_root / self.sequences[index]
        frames = []
        for frame_idx in range(start, start + needed):
            path = folder / f"im{frame_idx}.png"
            with Image.open(path) as image:
                frames.append(to_tensor(image.convert("RGB")))

        h, w = frames[0].shape[-2:]
        if any(x.shape[-2:] != (h, w) for x in frames):
            raise ValueError(f"Frame dimensions differ in {folder}")
        if h < self.crop_size or w < self.crop_size:
            raise ValueError(f"{folder} is smaller than crop {self.crop_size}")

        if self.random_crop:
            top = rng.randint(0, h - self.crop_size)
            left = rng.randint(0, w - self.crop_size)
        else:
            top = (h - self.crop_size) // 2
            left = (w - self.crop_size) // 2

        return torch.stack([
            x[:, top:top + self.crop_size, left:left + self.crop_size]
            for x in frames
        ])


def deterministic_subset_indices(length: int, max_items: int, seed: int):
    if max_items <= 0 or max_items >= length:
        return list(range(length))
    rng = random.Random(seed)
    values = list(range(length))
    rng.shuffle(values)
    return sorted(values[:max_items])


def seed_worker(worker_id):
    # Kept for third-party transforms/libraries. Vimeo crop/window sampling itself
    # does not depend on this worker RNG anymore.
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
