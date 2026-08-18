# Drift-Sense
## AI-Powered Navigation-Error Recovery for Wafer Inspection Tools

Hackathon 2026 – SEMICON India  
Applied Materials Problem Statement

---

## 1. Project Overview

Drift-Sense addresses the visual navigation-recovery problem for semiconductor wafer inspection.

The system uses a high-magnification reference image to locate the same structure inside a wider, lower-magnification search image and predicts the centre coordinates `(x, y)` of the target in the search image.

The project contains two main components:

1. Synthetic semiconductor image-pair generation
2. Automated target localization

The implementation is written in Python and is designed to produce reproducible synthetic data and measurable localization results.

---

## 2. Problem Definition

The input consists of two grayscale images:

### Reference Image

- 1000 × 1000 pixels
- Represents a high-magnification 100× view
- Contains the previously inspected target structure

### Search Image

- 1000 × 1000 pixels
- Represents a wider 10× view
- Contains the target structure somewhere inside the image

The nominal magnification relationship is approximately 10:1.

The localization system predicts:

```text
(x, y)