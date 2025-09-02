# Color Object Tracker

A robust **real-time color-based object tracker** using OpenCV and Python.  
This project tracks objects of a selected color via webcam, highlights them with bounding boxes, and provides an interactive calibration tool for accurate detection.  

---

## Features

- Track objects by color in real-time using your webcam.  
- Supports multiple common colors: `red, green, blue, yellow, white, black, cyan, magenta, orange, purple`.  
- Robust detection using HSV thresholds + CLAHE + morphological filtering.  
- Multi-object tracking using **CSRT tracker**.  
- Interactive calibration: sample the color in real-time to adapt to lighting.  
- Toggle between raw camera feed and color mask view.  
- Friendly on-screen UI: shows tracked color, object count, and controls.  

---

## Installation

1. **Clone the repository**

```bash
git clone <your-repo-url>
cd <repo-folder>
