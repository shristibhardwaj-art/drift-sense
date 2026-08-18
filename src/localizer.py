import cv2
import numpy as np


# =========================================================
# CONFIG
# =========================================================

SEARCH_SIZE = 1000

IMAGE_CENTER_X = SEARCH_SIZE / 2.0
IMAGE_CENTER_Y = SEARCH_SIZE / 2.0


# =========================================================
# PREPROCESS
# =========================================================

def preprocess(img):

    img = img.astype(
        np.uint8
    )

    smooth = cv2.GaussianBlur(
        img,
        (3, 3),
        0.7
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    intensity = clahe.apply(
        smooth
    )

    gx = cv2.Sobel(
        intensity,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    gy = cv2.Sobel(
        intensity,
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
        255,
        cv2.NORM_MINMAX
    )

    edges = magnitude.astype(
        np.uint8
    )

    return intensity, edges


# =========================================================
# TRANSFORM
# =========================================================

def transform_template(
    template,
    scale,
    angle
):

    h, w = template.shape

    new_w = max(
        20,
        int(round(w * scale))
    )

    new_h = max(
        20,
        int(round(h * scale))
    )

    resized = cv2.resize(
        template,
        (
            new_w,
            new_h
        ),
        interpolation=cv2.INTER_LINEAR
    )

    matrix = cv2.getRotationMatrix2D(
        (
            new_w / 2.0,
            new_h / 2.0
        ),
        angle,
        1.0
    )

    return cv2.warpAffine(
        resized,
        matrix,
        (
            new_w,
            new_h
        ),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )


# =========================================================
# PEAKS
# =========================================================

def get_candidates(
    response,
    threshold=0.20,
    min_distance=25,
    max_candidates=10
):

    work = response.copy()

    candidates = []

    for _ in range(
        max_candidates
    ):

        _, max_value, _, max_location = (
            cv2.minMaxLoc(
                work
            )
        )

        if max_value < threshold:
            break

        x, y = max_location

        candidates.append(
            (
                int(x),
                int(y),
                float(max_value)
            )
        )

        x1 = max(
            0,
            x - min_distance
        )

        x2 = min(
            work.shape[1],
            x + min_distance + 1
        )

        y1 = max(
            0,
            y - min_distance
        )

        y2 = min(
            work.shape[0],
            y + min_distance + 1
        )

        work[
            y1:y2,
            x1:x2
        ] = -1

    return candidates


# =========================================================
# REFINEMENT
# =========================================================

def refine_candidate(
    search_intensity,
    search_edges,
    template_intensity,
    template_edges,
    x,
    y
):

    th, tw = template_edges.shape

    radius = 6

    x1 = max(
        0,
        x - radius
    )

    y1 = max(
        0,
        y - radius
    )

    x2 = min(
        search_edges.shape[1] - tw,
        x + radius
    )

    y2 = min(
        search_edges.shape[0] - th,
        y + radius
    )

    if x2 < x1 or y2 < y1:

        return (
            x,
            y,
            0.0
        )

    roi_x2 = x2 + tw
    roi_y2 = y2 + th

    roi_intensity = search_intensity[
        y1:roi_y2,
        x1:roi_x2
    ]

    roi_edges = search_edges[
        y1:roi_y2,
        x1:roi_x2
    ]

    intensity_result = cv2.matchTemplate(
        roi_intensity,
        template_intensity,
        cv2.TM_CCOEFF_NORMED
    )

    edge_result = cv2.matchTemplate(
        roi_edges,
        template_edges,
        cv2.TM_CCOEFF_NORMED
    )

    combined = (
        0.45 * intensity_result +
        0.55 * edge_result
    )

    _, best_score, _, best_location = (
        cv2.minMaxLoc(
            combined
        )
    )

    bx, by = best_location

    return (
        int(x1 + bx),
        int(y1 + by),
        float(best_score)
    )


# =========================================================
# DISTANCE
# =========================================================

def candidate_distance(
    a,
    b
):

    return float(
        np.hypot(
            a["x"] - b["x"],
            a["y"] - b["y"]
        )
    )


def center_distance(
    candidate
):

    return float(
        np.hypot(
            candidate["x"] -
            IMAGE_CENTER_X,

            candidate["y"] -
            IMAGE_CENTER_Y
        )
    )


# =========================================================
# LOCATE
# =========================================================

def locate(
    reference,
    search,
    scales=None,
    angles=None
):

    if reference is None:
        raise ValueError(
            "Reference image is None."
        )

    if search is None:
        raise ValueError(
            "Search image is None."
        )

    if scales is None:

        scales = [
            0.98,
            1.00,
            1.02
        ]

    if angles is None:

        angles = [
            -2.0,
            0.0,
            2.0
        ]

    search_intensity, search_edges = (
        preprocess(
            search
        )
    )

    ref_intensity, ref_edges = (
        preprocess(
            reference
        )
    )

    all_candidates = []

    # -----------------------------------------------------
    # MATCH
    # -----------------------------------------------------

    for scale in scales:

        for angle in angles:

            templ_intensity = (
                transform_template(
                    ref_intensity,
                    scale,
                    angle
                )
            )

            templ_edges = (
                transform_template(
                    ref_edges,
                    scale,
                    angle
                )
            )

            h, w = (
                templ_intensity.shape
            )

            if h >= search.shape[0]:
                continue

            if w >= search.shape[1]:
                continue

            intensity_result = (
                cv2.matchTemplate(
                    search_intensity,
                    templ_intensity,
                    cv2.TM_CCOEFF_NORMED
                )
            )

            edge_result = (
                cv2.matchTemplate(
                    search_edges,
                    templ_edges,
                    cv2.TM_CCOEFF_NORMED
                )
            )

            response = (
                0.45 *
                intensity_result
                +
                0.55 *
                edge_result
            )

            peaks = get_candidates(
                response,
                threshold=0.20,
                min_distance=25,
                max_candidates=10
            )

            for px, py, coarse_score in peaks:

                rx, ry, refined_score = (
                    refine_candidate(
                        search_intensity,
                        search_edges,
                        templ_intensity,
                        templ_edges,
                        px,
                        py
                    )
                )

                all_candidates.append({
                    "x": float(
                        rx + w / 2.0
                    ),

                    "y": float(
                        ry + h / 2.0
                    ),

                    "score": float(
                        refined_score
                    ),

                    "coarse_score": float(
                        coarse_score
                    ),

                    "scale": float(
                        scale
                    ),

                    "angle": float(
                        angle
                    ),

                    "width": int(w),
                    "height": int(h)
                })

    if not all_candidates:
        return None

    # -----------------------------------------------------
    # SCORE SORT
    # -----------------------------------------------------

    all_candidates.sort(
        key=lambda c: c["score"],
        reverse=True
    )

    # -----------------------------------------------------
    # UNIQUE
    # -----------------------------------------------------

    unique = []

    for candidate in all_candidates:

        duplicate = False

        for existing in unique:

            if candidate_distance(
                candidate,
                existing
            ) < 12:

                duplicate = True
                break

        if not duplicate:

            unique.append(
                candidate
            )

        if len(unique) >= 20:
            break

    if not unique:
        return None

    # -----------------------------------------------------
    # BEST + SECOND BEST
    # -----------------------------------------------------

    best = unique[0]

    second = (
        unique[1]
        if len(unique) > 1
        else None
    )

    if second is not None:

        score_gap = (
            best["score"] -
            second["score"]
        )

    else:

        score_gap = best["score"]

    # -----------------------------------------------------
    # CLOSE-SCORE CENTER RULE
    #
    # IMPORTANT:
    # Centre is used only for near-ties.
    # It is NOT used as unconditional winner.
    # -----------------------------------------------------

    for candidate in unique[1:]:

        score_difference = (
            best["score"] -
            candidate["score"]
        )

        if (
            score_difference >= 0
            and
            score_difference <= 0.01
        ):

            if (
                center_distance(candidate)
                <
                center_distance(best)
            ):

                best = candidate

    # -----------------------------------------------------
    # RETURN
    # -----------------------------------------------------

    return {
        "x": float(
            best["x"]
        ),

        "y": float(
            best["y"]
        ),

        "score": float(
            best["score"]
        ),

        "coarse_score": float(
            best["coarse_score"]
        ),

        "score_gap": float(
            score_gap
        ),

        "scale": float(
            best["scale"]
        ),

        "angle": float(
            best["angle"]
        ),

        "num_candidates": len(
            unique
        )
    }


# =========================================================
# VISUALIZATION
# =========================================================

def save_prediction_visual(
    search,
    prediction,
    output_path,
    gt_x=None,
    gt_y=None
):

    if search is None:
        raise ValueError(
            "Search image is None."
        )

    canvas = cv2.cvtColor(
        search,
        cv2.COLOR_GRAY2BGR
    )

    if gt_x is not None and gt_y is not None:

        cv2.drawMarker(
            canvas,
            (
                int(round(gt_x)),
                int(round(gt_y))
            ),
            (
                0,
                255,
                0
            ),
            cv2.MARKER_CROSS,
            30,
            3
        )

        cv2.putText(
            canvas,
            "GT",
            (
                int(gt_x) + 10,
                int(gt_y) - 10
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (
                0,
                255,
                0
            ),
            2
        )

    if prediction is not None:

        px = int(
            round(
                prediction["x"]
            )
        )

        py = int(
            round(
                prediction["y"]
            )
        )

        cv2.drawMarker(
            canvas,
            (
                px,
                py
            ),
            (
                0,
                0,
                255
            ),
            cv2.MARKER_CROSS,
            30,
            3
        )

        cv2.putText(
            canvas,
            "PRED",
            (
                px + 10,
                py + 25
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (
                0,
                0,
                255
            ),
            2
        )

    cv2.imwrite(
        output_path,
        canvas
    )


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    reference = cv2.imread(
        "data/train/reference/00000.png",
        cv2.IMREAD_GRAYSCALE
    )

    search = cv2.imread(
        "data/train/search/00000.png",
        cv2.IMREAD_GRAYSCALE
    )

    result = locate(
        reference,
        search
    )

    print()
    print("=" * 50)
    print("LOCALIZER TEST")
    print("=" * 50)

    print(
        result
    )