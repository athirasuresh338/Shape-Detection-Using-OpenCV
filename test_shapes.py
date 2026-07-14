import cv2
import matplotlib.pyplot as plt

from shape_detector import detect_shapes


# Load Image
image = cv2.imread(
    "samples/sample_5.png"
)

# Check if image exists
if image is None:

    print("Error: Image not found!")

else:

    # Detect Shapes
    result, processed, counts = detect_shapes(
        image
    )

    # Display Results
    plt.figure(figsize=(15, 5))

    # Original Image
    plt.subplot(1, 3, 1)

    plt.imshow(
        cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )
    )

    plt.title("Original")
    plt.axis("off")

    # Processed Image
    plt.subplot(1, 3, 2)

    plt.imshow(
        processed,
        cmap="gray"
    )

    plt.title("Processed")
    plt.axis("off")

    # Detected Shapes
    plt.subplot(1, 3, 3)

    plt.imshow(
        cv2.cvtColor(
            result,
            cv2.COLOR_BGR2RGB
        )
    )

    plt.title("Detected Shapes")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    # Print Shape Counts
    print("\nDetected Shapes")

    for shape, count in counts.items():

        print(
            f"{shape}: {count}"
        )