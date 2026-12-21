"""Post-selection sensitivity checks. Keep data and augmentation fixed."""
from concurrent.futures import ProcessPoolExecutor
import torch
import train


def repeat(pair):
    key, seed = pair
    label = f"{key}_seed{seed}"
    train.runs[label] = train.runs[key] | {"seed": seed}
    return train.fit(label)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        print(list(pool.map(repeat, [(k, s) for k in ("E6", "E9") for s in (43, 44)])))
