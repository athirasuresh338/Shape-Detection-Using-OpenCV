# Shape Detection and Classification Using OpenCV

## Overview

This project detects and classifies geometric shapes using classical OpenCV techniques.

### Shapes Detected
- Triangle
- Rectangle
- Square
- Pentagon
- Hexagon
- Circle

## Technologies Used
- Python
- OpenCV
- NumPy
- Matplotlib

## Methodology

```text
Input Image
   ↓
Grayscale Conversion
   ↓
Gaussian Blur
   ↓
Canny Edge Detection
   ↓
Morphological Closing
   ↓
Contour Detection
   ↓
Shape Classification
   ↓
Bounding Boxes & Labels
```

## Sample Output

![Shape Detection Result](results/prediction_1.png)

## OpenCV Functions Used

- cv2.imread()
- cv2.cvtColor()
- cv2.GaussianBlur()
- cv2.Canny()
- cv2.morphologyEx()
- cv2.findContours()
- cv2.approxPolyDP()
- cv2.boundingRect()
- cv2.putText()

## Learning Outcomes

- Image Preprocessing
- Edge Detection
- Contour Analysis
- Shape Classification
- Object Localization