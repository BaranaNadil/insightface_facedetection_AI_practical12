# AI Practical 12

A simple Python project demonstrating face detection and matching using `insightface` and OpenCV.

## About the Project

This project uses:

- `insightface` for face detection, face alignment, and face embedding extraction.
- `OpenCV` for image loading, drawing bounding boxes, and displaying results.

The script in `index.py`:

1. Loads a reference image of a person and a group photo.
2. Uses `insightface` to detect faces and compute face embeddings.
3. Compares the reference face embedding to each detected face in the group photo.
4. Finds the closest match based on Euclidean distance.
5. Draws a rectangle around the best match in the group photo and displays it.

## Getting Started

1. Install Python if not already installed.
2. Install dependencies (for example with `pip`):

```bash
pip install opencv-python insightface numpy
```

3. Run the project:

```bash
python index.py
```

## Notes

- This repository currently includes only the main script `index.py`.
- Update the image file names in `index.py` to match your own photos if needed.