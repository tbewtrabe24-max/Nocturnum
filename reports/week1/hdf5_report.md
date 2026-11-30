# HDF5 Inspection Report
File: `hdf5_aim_july2021_expert_1.hdf5`

## 1. Key Structure

- Total keys: **4000**
- Suffix groups: ['helperarr', 'x', 'xaux', 'y']
- Frame indices range: 0 – 999
- Unique frame indices: 1000

Pattern: `frame_<i>_x`, `frame_<i>_xaux`, `frame_<i>_y`, `frame_<i>_helperarr`
where i = 0 .. 999

## 2. frame_0 Details

| Key | Shape | Dtype | Attrs |
|---|---|---|---|
| frame_0_x | (150, 280, 3) | uint8 | {} |
| frame_0_xaux | (54,) | float64 | {} |
| frame_0_y | (51,) | float64 | {} |
| frame_0_helperarr | (2,) | float64 | {} |

## 3. Frame Content (x key)

- Raw shape: (150, 280, 3), dtype: uint8
- Raw pixel array. Shape = H×W×C = (150, 280, 3)
- Assumed channel order: BGR (OpenCV standard) or RGB – inspect manually

## 4. Label Vector (y key) Analysis

- frame_0_y length: **51**
- dtype: float64
- values: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] …

Scanned 200 frames. Active (ever non-zero) indices: [11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49]
Total active indices: 36

Contiguous active index runs (start, end, length):
  [11, 11] → 1 indices
  [13, 34] → 22 indices
  [37, 49] → 13 indices

### Segment inference

Documented segment order: `[keys_pressed_onehot | Lclicks_onehot | Rclicks_onehot | mouse_x_onehot | mouse_y_onehot]`
Total vector length: 51

Max value per index across 200 frames (first 30 active):
  idx   11: max=1.000, min=0.000
  idx   13: max=1.000, min=0.000
  idx   14: max=1.000, min=0.000
  idx   15: max=1.000, min=0.000
  idx   16: max=1.000, min=0.000
  idx   17: max=1.000, min=0.000
  idx   18: max=1.000, min=0.000
  idx   19: max=1.000, min=0.000
  idx   20: max=1.000, min=0.000
  idx   21: max=1.000, min=0.000
  idx   22: max=1.000, min=0.000
  idx   23: max=1.000, min=0.000
  idx   24: max=1.000, min=0.000
  idx   25: max=1.000, min=0.000
  idx   26: max=1.000, min=0.000
  idx   27: max=1.000, min=0.000
  idx   28: max=1.000, min=0.000
  idx   29: max=1.000, min=0.000
  idx   30: max=1.000, min=0.000
  idx   31: max=1.000, min=0.000
  idx   32: max=1.000, min=0.000
  idx   33: max=1.000, min=0.000
  idx   34: max=1.000, min=0.000
  idx   37: max=1.000, min=0.000
  idx   38: max=1.000, min=0.000
  idx   39: max=1.000, min=0.000
  idx   40: max=1.000, min=0.000
  idx   41: max=1.000, min=0.000
  idx   42: max=1.000, min=0.000
  idx   43: max=1.000, min=0.000

Unique values seen in y vectors (first scan): [0.0, 1.0]
→ Binary one-hot only

Last two active runs (candidate mouse_x and mouse_y onehots):
  mouse_x_onehot candidate: indices 13–34, length 22
  mouse_y_onehot candidate: indices 37–49, length 13

Mouse binning: if the above lengths correspond to equal-spaced bins:
  mouse_x bins = 22 → ±180° range → 16.36°/bin
  mouse_y bins = 13 → ±90° range → 13.85°/bin

## 5. Sample Frames

- frame 0: saved → `frame_0.png` (280×150 px)
- frame 500: saved → `frame_500.png` (280×150 px)
- frame 999: saved → `frame_999.png` (280×150 px)

## 6. Optical Flow Adequacy

Frame resolution: **280×150**
Resolution may be too low for robust optical-flow estimation.
