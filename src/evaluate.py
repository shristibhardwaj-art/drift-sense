import os
import time
import platform

import cv2
import pandas as pd
import numpy as np

from tqdm import tqdm

from localizer import locate


# =========================================================
# CONFIG
# =========================================================

LABEL_FILE = "data/train/labels.csv"
RESULT_FILE = "results.csv"

FAIL_ERROR = 1000.0


# =========================================================
# METRICS
# =========================================================

def metrics(errors):

    errors = np.asarray(
        errors,
        dtype=np.float64
    )

    return {
        "samples": len(errors),

        "mean": float(
            np.mean(errors)
        ),

        "median": float(
            np.median(errors)
        ),

        "p90": float(
            np.percentile(
                errors,
                90
            )
        ),

        "p95": float(
            np.percentile(
                errors,
                95
            )
        ),

        "acc1": float(
            np.mean(
                errors < 1
            ) * 100
        ),

        "acc2": float(
            np.mean(
                errors < 2
            ) * 100
        ),

        "acc4": float(
            np.mean(
                errors < 4
            ) * 100
        ),

        "acc5": float(
            np.mean(
                errors < 5
            ) * 100
        ),

        "acc10": float(
            np.mean(
                errors < 10
            ) * 100
        ),

        "acc20": float(
            np.mean(
                errors < 20
            ) * 100
        ),

        "acc50": float(
            np.mean(
                errors < 50
            ) * 100
        )
    }


# =========================================================
# PRINT
# =========================================================

def print_metrics(
    title,
    m
):

    print()
    print("=" * 65)
    print(title)
    print("=" * 65)

    print(
        f"Samples             : "
        f"{m['samples']}"
    )

    print(
        f"Mean error          : "
        f"{m['mean']:.2f} px"
    )

    print(
        f"Median error        : "
        f"{m['median']:.2f} px"
    )

    print(
        f"90th percentile     : "
        f"{m['p90']:.2f} px"
    )

    print(
        f"95th percentile     : "
        f"{m['p95']:.2f} px"
    )

    print(
        f"Accuracy < 1 px     : "
        f"{m['acc1']:.2f}%"
    )

    print(
        f"Accuracy < 2 px     : "
        f"{m['acc2']:.2f}%"
    )

    print(
        f"Accuracy < 4 px     : "
        f"{m['acc4']:.2f}%"
    )

    print(
        f"Accuracy < 5 px     : "
        f"{m['acc5']:.2f}%"
    )

    print(
        f"Accuracy < 10 px    : "
        f"{m['acc10']:.2f}%"
    )

    print(
        f"Accuracy < 20 px    : "
        f"{m['acc20']:.2f}%"
    )

    print(
        f"Accuracy < 50 px    : "
        f"{m['acc50']:.2f}%"
    )


# =========================================================
# MAIN
# =========================================================

def evaluate():

    df = pd.read_csv(
        LABEL_FILE
    )

    if len(df) < 30:

        raise RuntimeError(
            "At least 30 cases are required."
        )

    print()
    print("=" * 65)
    print("DRIFT-SENSE FINAL EVALUATOR")
    print("=" * 65)

    print(
        f"Samples : {len(df)}"
    )

    print(
        f"Python  : "
        f"{platform.python_version()}"
    )

    print(
        f"Platform: "
        f"{platform.platform()}"
    )

    print(
        f"OpenCV  : "
        f"{cv2.__version__}"
    )

    print("=" * 65)

    rows = []

    errors = []

    start_time = time.perf_counter()

    # =====================================================
    # LOOP
    # =====================================================

    for _, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc="Evaluating",
        unit="image"
    ):

        sample_id = row["id"]

        style = str(
            row["style"]
        )

        gt_x = float(
            row["x"]
        )

        gt_y = float(
            row["y"]
        )

        reference = cv2.imread(
            str(
                row["reference"]
            ),
            cv2.IMREAD_GRAYSCALE
        )

        search = cv2.imread(
            str(
                row["search"]
            ),
            cv2.IMREAD_GRAYSCALE
        )

        # -------------------------------------------------
        # Image error
        # -------------------------------------------------

        if (
            reference is None
            or
            search is None
        ):

            error = FAIL_ERROR

            errors.append(
                error
            )

            rows.append({
                "id": sample_id,
                "style": style,

                "reference": row["reference"],
                "search": row["search"],

                "gt_x": gt_x,
                "gt_y": gt_y,

                "pred_x": np.nan,
                "pred_y": np.nan,

                "error": error,

                "score": np.nan,
                "coarse_score": np.nan,
                "score_gap": np.nan,

                "scale": np.nan,
                "angle": np.nan,

                "num_candidates": 0,

                "status": "image_error"
            })

            continue

        # -------------------------------------------------
        # Locate
        # -------------------------------------------------

        try:

            prediction = locate(
                reference,
                search
            )

        except Exception:

            prediction = None

        # -------------------------------------------------
        # No result
        # -------------------------------------------------

        if prediction is None:

            error = FAIL_ERROR

            errors.append(
                error
            )

            rows.append({
                "id": sample_id,
                "style": style,

                "reference": row["reference"],
                "search": row["search"],

                "gt_x": gt_x,
                "gt_y": gt_y,

                "pred_x": np.nan,
                "pred_y": np.nan,

                "error": error,

                "score": np.nan,
                "coarse_score": np.nan,
                "score_gap": np.nan,

                "scale": np.nan,
                "angle": np.nan,

                "num_candidates": 0,

                "status": "no_prediction"
            })

            continue

        # -------------------------------------------------
        # Prediction
        # -------------------------------------------------

        pred_x = float(
            prediction["x"]
        )

        pred_y = float(
            prediction["y"]
        )

        error = float(
            np.hypot(
                pred_x - gt_x,
                pred_y - gt_y
            )
        )

        errors.append(
            error
        )

        rows.append({
            "id": sample_id,
            "style": style,

            "reference": row["reference"],
            "search": row["search"],

            "gt_x": gt_x,
            "gt_y": gt_y,

            "pred_x": pred_x,
            "pred_y": pred_y,

            "error": error,

            "score": prediction.get(
                "score",
                np.nan
            ),

            "coarse_score": prediction.get(
                "coarse_score",
                np.nan
            ),

            "score_gap": prediction.get(
                "score_gap",
                np.nan
            ),

            "scale": prediction.get(
                "scale",
                np.nan
            ),

            "angle": prediction.get(
                "angle",
                np.nan
            ),

            "num_candidates": prediction.get(
                "num_candidates",
                0
            ),

            "status": "ok"
        })

    # =====================================================
    # END TIME
    # =====================================================

    end_time = time.perf_counter()

    total_time = (
        end_time -
        start_time
    )

    avg_time = (
        total_time /
        len(df)
    )

    images_per_second = (
        len(df) /
        total_time
    )

    # =====================================================
    # DATAFRAME
    # =====================================================

    results = pd.DataFrame(
        rows
    )

    results.to_csv(
        RESULT_FILE,
        index=False
    )

    # =====================================================
    # OVERALL
    # =====================================================

    overall = metrics(
        errors
    )

    print_metrics(
        "FINAL RESULTS",
        overall
    )

    print()
    print(
        f"Results saved       : "
        f"{RESULT_FILE}"
    )

    # =====================================================
    # STYLE
    # =====================================================

    print()
    print("=" * 65)
    print("STYLE RESULTS")
    print("=" * 65)

    for style in [
        "dram",
        "finfet"
    ]:

        subset = results[
            results["style"].str.lower()
            == style
        ]

        if len(subset) == 0:
            continue

        style_metrics = metrics(
            subset["error"].values
        )

        print()
        print(
            style.upper()
        )

        print(
            f"Samples          : "
            f"{style_metrics['samples']}"
        )

        print(
            f"Mean             : "
            f"{style_metrics['mean']:.2f}px"
        )

        print(
            f"Median           : "
            f"{style_metrics['median']:.2f}px"
        )

        print(
            f"< 1 px           : "
            f"{style_metrics['acc1']:.2f}%"
        )

        print(
            f"< 2 px           : "
            f"{style_metrics['acc2']:.2f}%"
        )

        print(
            f"< 4 px           : "
            f"{style_metrics['acc4']:.2f}%"
        )

        print(
            f"< 5 px           : "
            f"{style_metrics['acc5']:.2f}%"
        )

        print(
            f"< 10 px          : "
            f"{style_metrics['acc10']:.2f}%"
        )

        print(
            f"< 20 px          : "
            f"{style_metrics['acc20']:.2f}%"
        )

        print(
            f"< 50 px          : "
            f"{style_metrics['acc50']:.2f}%"
        )

    # =====================================================
    # RUNTIME
    # =====================================================

    print()
    print("=" * 65)
    print("RUNTIME")
    print("=" * 65)

    print(
        "Timing method      : "
        "time.perf_counter()"
    )

    print(
        f"Total runtime      : "
        f"{total_time:.3f} sec"
    )

    print(
        f"Average / image    : "
        f"{avg_time:.3f} sec"
    )

    print(
        f"Images / second    : "
        f"{images_per_second:.2f}"
    )

    print("=" * 65)

    # =====================================================
    # WORST 10
    # =====================================================

    print()
    print("=" * 65)
    print("WORST 10 CASES")
    print("=" * 65)

    worst = results.sort_values(
        "error",
        ascending=False
    ).head(10)

    for _, r in worst.iterrows():

        print(
            f"ID={int(r['id']):03d} "
            f"style={str(r['style']):<6} "
            f"error={r['error']:8.2f}px "
            f"score={r['score']}"
        )

    # =====================================================
    # BEST 10
    # =====================================================

    print()
    print("=" * 65)
    print("BEST 10 CASES")
    print("=" * 65)

    best = results.sort_values(
        "error",
        ascending=True
    ).head(10)

    for _, r in best.iterrows():

        print(
            f"ID={int(r['id']):03d} "
            f"style={str(r['style']):<6} "
            f"error={r['error']:8.2f}px "
            f"score={r['score']}"
        )

    # =====================================================
    # SUMMARY
    # =====================================================

    failures = results[
        results["status"] != "ok"
    ]

    print()
    print("=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print(
        f"Total samples       : "
        f"{len(results)}"
    )

    print(
        f"Successful          : "
        f"{len(results) - len(failures)}"
    )

    print(
        f"Failures            : "
        f"{len(failures)}"
    )

    print(
        f"Results saved       : "
        f"{RESULT_FILE}"
    )

    print("=" * 65)


if __name__ == "__main__":
    evaluate()