import os
import csv
import math
import argparse

import cv2
import numpy as np
from PIL import Image


# =========================================================
# CONFIGURATION
# =========================================================

SEARCH_SIZE = 1000
REFERENCE_SIZE = 100

TRAIN_DIR = "data/train"
REFERENCE_DIR = os.path.join(
    TRAIN_DIR,
    "reference"
)
SEARCH_DIR = os.path.join(
    TRAIN_DIR,
    "search"
)
LABEL_FILE = os.path.join(
    TRAIN_DIR,
    "labels.csv"
)

os.makedirs(
    REFERENCE_DIR,
    exist_ok=True
)

os.makedirs(
    SEARCH_DIR,
    exist_ok=True
)


# =========================================================
# NORMALIZATION
# =========================================================

def normalize_uint8(img):

    img = img.astype(
        np.float32
    )

    lo = np.percentile(
        img,
        1
    )

    hi = np.percentile(
        img,
        99
    )

    if hi <= lo:
        return np.clip(
            img,
            0,
            255
        ).astype(
            np.uint8
        )

    img = (
        img - lo
    ) / (
        hi - lo
    )

    img = np.clip(
        img,
        0,
        1
    )

    return (
        img * 255
    ).astype(
        np.uint8
    )


# =========================================================
# FINGERPRINT
# =========================================================

def add_fingerprint(
    img,
    x,
    y,
    style,
    rng
):

    patch_size = REFERENCE_SIZE

    x1 = int(x)
    y1 = int(y)

    x2 = min(
        x1 + patch_size,
        img.shape[1]
    )

    y2 = min(
        y1 + patch_size,
        img.shape[0]
    )

    roi = img[
        y1:y2,
        x1:x2
    ]

    h, w = roi.shape

    fp_x = int(
        rng.integers(
            20,
            max(21, w - 20)
        )
    )

    fp_y = int(
        rng.integers(
            20,
            max(21, h - 20)
        )
    )

    fp_type = int(
        rng.integers(
            0,
            5
        )
    )

    # -----------------------------------------------------
    # Bright contact
    # -----------------------------------------------------

    if fp_type == 0:

        cv2.circle(
            roi,
            (fp_x, fp_y),
            int(rng.integers(2, 5)),
            245,
            -1
        )

    # -----------------------------------------------------
    # Dark defect
    # -----------------------------------------------------

    elif fp_type == 1:

        cv2.circle(
            roi,
            (fp_x, fp_y),
            int(rng.integers(2, 4)),
            65,
            -1
        )

    # -----------------------------------------------------
    # Horizontal feature
    # -----------------------------------------------------

    elif fp_type == 2:

        length = int(
            rng.integers(
                10,
                22
            )
        )

        cv2.line(
            roi,
            (
                max(
                    1,
                    fp_x - length // 2
                ),
                fp_y
            ),
            (
                min(
                    w - 2,
                    fp_x + length // 2
                ),
                fp_y
            ),
            220,
            int(
                rng.integers(
                    1,
                    3
                )
            )
        )

    # -----------------------------------------------------
    # Vertical feature
    # -----------------------------------------------------

    elif fp_type == 3:

        length = int(
            rng.integers(
                10,
                22
            )
        )

        cv2.line(
            roi,
            (
                fp_x,
                max(
                    1,
                    fp_y - length // 2
                )
            ),
            (
                fp_x,
                min(
                    h - 2,
                    fp_y + length // 2
                )
            ),
            220,
            int(
                rng.integers(
                    1,
                    3
                )
            )
        )

    # -----------------------------------------------------
    # L-shaped feature
    # -----------------------------------------------------

    else:

        length = int(
            rng.integers(
                8,
                18
            )
        )

        thickness = int(
            rng.integers(
                1,
                3
            )
        )

        cv2.line(
            roi,
            (
                fp_x,
                fp_y
            ),
            (
                min(
                    w - 2,
                    fp_x + length
                ),
                fp_y
            ),
            225,
            thickness
        )

        cv2.line(
            roi,
            (
                fp_x,
                fp_y
            ),
            (
                fp_x,
                min(
                    h - 2,
                    fp_y + length
                )
            ),
            225,
            thickness
        )

    return img


# =========================================================
# DRAM
# =========================================================

def generate_dram(
    size,
    rng
):

    img = np.ones(
        (size, size),
        dtype=np.float32
    ) * 35.0

    pitch_x = int(
        rng.integers(
            8,
            13
        )
    )

    pitch_y = int(
        rng.integers(
            8,
            13
        )
    )

    line_x = int(
        rng.integers(
            1,
            3
        )
    )

    line_y = int(
        rng.integers(
            1,
            3
        )
    )

    radius = int(
        rng.integers(
            1,
            3
        )
    )

    phase_x = int(
        rng.integers(
            0,
            pitch_x
        )
    )

    phase_y = int(
        rng.integers(
            0,
            pitch_y
        )
    )

    # Horizontal lines

    for y in range(
        phase_y,
        size,
        pitch_y
    ):

        y1 = max(
            0,
            y - line_y // 2
        )

        y2 = min(
            size,
            y + line_y // 2 + 1
        )

        img[
            y1:y2,
            :
        ] = 180

    # Vertical lines

    for x in range(
        phase_x,
        size,
        pitch_x
    ):

        x1 = max(
            0,
            x - line_x // 2
        )

        x2 = min(
            size,
            x + line_x // 2 + 1
        )

        img[
            :,
            x1:x2
        ] = 155

    # Contacts

    for y in range(
        phase_y,
        size,
        pitch_y
    ):

        for x in range(
            phase_x,
            size,
            pitch_x
        ):

            cv2.circle(
                img,
                (
                    int(x),
                    int(y)
                ),
                radius,
                235,
                -1
            )

    img += rng.normal(
        0,
        0.8,
        img.shape
    )

    return np.clip(
        img,
        0,
        255
    )


# =========================================================
# FINFET
# =========================================================

def generate_finfet(
    size,
    rng
):

    img = np.ones(
        (size, size),
        dtype=np.float32
    ) * 35.0

    fin_pitch = int(
        rng.integers(
            7,
            12
        )
    )

    fin_width = int(
        rng.integers(
            1,
            3
        )
    )

    gate_width = int(
        rng.integers(
            2,
            5
        )
    )

    phase = int(
        rng.integers(
            0,
            fin_pitch
        )
    )

    # Vertical fins

    for x in range(
        phase,
        size,
        fin_pitch
    ):

        x1 = max(
            0,
            x - fin_width // 2
        )

        x2 = min(
            size,
            x + fin_width // 2 + 1
        )

        img[
            :,
            x1:x2
        ] = 190

    # Gates

    gate_count = int(
        rng.choice(
            [1, 2]
        )
    )

    gates = rng.integers(
        int(size * 0.30),
        int(size * 0.70),
        size=gate_count
    )

    for gy in gates:

        gy = int(gy)

        y1 = max(
            0,
            gy - gate_width // 2
        )

        y2 = min(
            size,
            gy + gate_width // 2 + 1
        )

        img[
            y1:y2,
            :
        ] = 230

    # Intersections

    for gy in gates:

        for x in range(
            phase,
            size,
            fin_pitch
        ):

            cv2.circle(
                img,
                (
                    int(x),
                    int(gy)
                ),
                1,
                250,
                -1
            )

    img += rng.normal(
        0,
        0.8,
        img.shape
    )

    return np.clip(
        img,
        0,
        255
    )


# =========================================================
# EDGE BRIGHTENING
# =========================================================

def edge_brightening(
    img,
    strength
):

    img = img.astype(
        np.float32
    )

    gx = cv2.Sobel(
        img,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gy = cv2.Sobel(
        img,
        cv2.CV_32F,
        0,
        1,
        ksize=3
    )

    magnitude = cv2.magnitude(
        gx,
        gy
    )

    magnitude = cv2.normalize(
        magnitude,
        None,
        0,
        1,
        cv2.NORM_MINMAX
    )

    img += (
        strength *
        255.0 *
        magnitude
    )

    return np.clip(
        img,
        0,
        255
    )


# =========================================================
# SEM DEGRADATION
# =========================================================

def degrade_sem(
    img,
    rng,
    noise_level,
    blur_sigma,
    rotation,
    scale
):

    img = img.astype(
        np.float32
    )

    img = edge_brightening(
        img,
        rng.uniform(
            0.15,
            0.30
        )
    )

    img = cv2.GaussianBlur(
        img,
        (0, 0),
        blur_sigma
    )

    photons = np.clip(
        img / 255.0,
        0,
        1
    )

    photon_scale = rng.uniform(
        40,
        150
    )

    poisson = rng.poisson(
        photons * photon_scale
    ) / photon_scale

    img = poisson * 255.0

    img += rng.normal(
        0,
        noise_level,
        img.shape
    )

    img = np.clip(
        img,
        0,
        255
    )

    h, w = img.shape

    matrix = cv2.getRotationMatrix2D(
        (
            w / 2.0,
            h / 2.0
        ),
        rotation,
        scale
    )

    img = cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )

    return normalize_uint8(
        img
    )


# =========================================================
# ONE SAMPLE
# =========================================================

def generate_pair(
    index,
    style,
    rng
):

    patch_size = REFERENCE_SIZE

    margin = 140

    # Base scene

    if style == "dram":

        base = generate_dram(
            SEARCH_SIZE,
            rng
        )

    else:

        base = generate_finfet(
            SEARCH_SIZE,
            rng
        )

    # Target top-left

    x = int(
        rng.integers(
            margin,
            SEARCH_SIZE -
            margin -
            patch_size
        )
    )

    y = int(
        rng.integers(
            margin,
            SEARCH_SIZE -
            margin -
            patch_size
        )
    )

    # Fingerprint is inserted BEFORE crop.

    base = add_fingerprint(
        base,
        x,
        y,
        style,
        rng
    )

    search_clean = base.copy()

    # Reference crop

    target_patch = base[
        y:y + patch_size,
        x:x + patch_size
    ]

    reference_clean = cv2.resize(
        target_patch,
        (
            REFERENCE_SIZE,
            REFERENCE_SIZE
        ),
        interpolation=cv2.INTER_AREA
    )

    # Independent reference transform

    ref_rotation = rng.uniform(
        -2.0,
        2.0
    )

    ref_scale = rng.uniform(
        0.98,
        1.02
    )

    # Independent search transform

    search_rotation = rng.uniform(
        -2.0,
        2.0
    )

    search_scale = rng.uniform(
        0.99,
        1.01
    )

    reference = degrade_sem(
        reference_clean,
        rng,
        noise_level=rng.uniform(
            2.0,
            5.0
        ),
        blur_sigma=rng.uniform(
            0.15,
            0.60
        ),
        rotation=ref_rotation,
        scale=ref_scale
    )

    search = degrade_sem(
        search_clean,
        rng,
        noise_level=rng.uniform(
            4.0,
            10.0
        ),
        blur_sigma=rng.uniform(
            0.40,
            1.20
        ),
        rotation=search_rotation,
        scale=search_scale
    )

    # =====================================================
    # GROUND TRUTH CENTER
    # =====================================================

    center_x = (
        x +
        patch_size / 2.0
    )

    center_y = (
        y +
        patch_size / 2.0
    )

    cx = SEARCH_SIZE / 2.0
    cy = SEARCH_SIZE / 2.0

    angle = math.radians(
        search_rotation
    )

    dx = center_x - cx
    dy = center_y - cy

    tx = search_scale * (
        math.cos(angle) * dx -
        math.sin(angle) * dy
    )

    ty = search_scale * (
        math.sin(angle) * dx +
        math.cos(angle) * dy
    )

    gt_x = cx + tx
    gt_y = cy + ty

    # Save

    ref_path = os.path.join(
        REFERENCE_DIR,
        f"{index:05d}.png"
    )

    search_path = os.path.join(
        SEARCH_DIR,
        f"{index:05d}.png"
    )

    Image.fromarray(
        reference
    ).save(
        ref_path
    )

    Image.fromarray(
        search
    ).save(
        search_path
    )

    return {
        "id": index,
        "reference": ref_path,
        "search": search_path,
        "x": float(gt_x),
        "y": float(gt_y),
        "style": style
    }


# =========================================================
# DATASET
# =========================================================

def generate_dataset(
    num_samples,
    seed
):

    rng = np.random.default_rng(
        seed
    )

    rows = []

    dram_count = 0
    finfet_count = 0

    for i in range(
        num_samples
    ):

        if i % 2 == 0:

            style = "dram"
            dram_count += 1

        else:

            style = "finfet"
            finfet_count += 1

        row = generate_pair(
            i,
            style,
            rng
        )

        rows.append(
            row
        )

        print(
            f"[{i + 1:03d}/{num_samples}] "
            f"{style:<6} "
            f"GT=("
            f"{row['x']:.2f},"
            f"{row['y']:.2f})"
        )

    with open(
        LABEL_FILE,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "reference",
                "search",
                "x",
                "y",
                "style"
            ]
        )

        writer.writeheader()

        writer.writerows(
            rows
        )

    print()
    print("=" * 60)
    print("DATASET GENERATED")
    print("=" * 60)
    print(
        f"Samples       : {num_samples}"
    )
    print(
        f"DRAM          : {dram_count}"
    )
    print(
        f"FinFET        : {finfet_count}"
    )
    print(
        f"Search size   : "
        f"{SEARCH_SIZE} x {SEARCH_SIZE}"
    )
    print(
        f"Reference     : "
        f"{REFERENCE_SIZE} x {REFERENCE_SIZE}"
    )
    print(
        "Linear ratio  : 10:1"
    )
    print(
        f"Labels        : {LABEL_FILE}"
    )
    print("=" * 60)


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "DRIFT-SENSE synthetic SEM "
            "localization dataset generator."
        )
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=100
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.samples < 30:

        raise ValueError(
            "At least 30 samples are required."
        )

    generate_dataset(
        num_samples=args.samples,
        seed=args.seed
    )