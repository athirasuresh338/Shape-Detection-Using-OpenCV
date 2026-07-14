import cv2
import numpy as np


def detect_shapes(image):

    # Create a copy for drawing results
    result = image.copy()

    # Convert to Grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Gaussian Blur
    blur = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # Canny Edge Detection
    edges = cv2.Canny(
        blur,
        50,
        150
    )

    # Morphological Closing
    kernel = np.ones(
        (3, 3),
        np.uint8
    )

    closing = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Find Contours
    contours, _ = cv2.findContours(
        closing,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Shape Counter
    shape_count = {
        "Triangle": 0,
        "Rectangle": 0,
        "Square": 0,
        "Pentagon": 0,
        "Hexagon": 0,
        "Circle": 0
    }

    # Process Each Contour
    for contour in contours:

        area = cv2.contourArea(
            contour
        )

        # Ignore small contours
        if area < 1000:
            continue

        perimeter = cv2.arcLength(
            contour,
            True
        )

        approx = cv2.approxPolyDP(
            contour,
            0.04 * perimeter,
            True
        )

        vertices = len(
            approx
        )

        # Shape Classification

        if vertices == 3:

            shape = "Triangle"

        elif vertices == 4:

            x, y, w, h = cv2.boundingRect(
                approx
            )

            aspect_ratio = w / float(h)

            if 0.95 <= aspect_ratio <= 1.05:

                shape = "Square"

            else:

                shape = "Rectangle"

        elif vertices == 5:

            shape = "Pentagon"

        elif vertices == 6:

            shape = "Hexagon"

        else:

            shape = "Circle"

        shape_count[shape] += 1

        # Bounding Box
        x, y, w, h = cv2.boundingRect(
        contour
        )

        # Add padding
        padding = 20

        x_new = max(0, x - padding)
        y_new = max(0, y - padding)

        w_new = w + (2 * padding)
        h_new = h + (2 * padding)

        cv2.rectangle(
            result,
            (x_new, y_new),
            (x_new + w_new, y_new + h_new),
            (0, 255, 0),
            3
        )

        # Shape Label
        cv2.putText(
            result,
            shape,
            (x_new + 5, y_new + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

    return result, closing, shape_count