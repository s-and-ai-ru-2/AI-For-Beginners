
import math


def get_shape(batch):
    """Return the shape of a rectangular N x H x W batch."""

    if not isinstance(batch, list) or len(batch) == 0:
        raise ValueError("Batch must be a non-empty list.")

    height = None
    width = None

    for image in batch:
        if not isinstance(image, list) or len(image) == 0:
            raise ValueError("Each image must contain rows.")

        if height is None:
            height = len(image)
        elif len(image) != height:
            raise ValueError("All images must have the same height.")

        for row in image:
            if not isinstance(row, list) or len(row) == 0:
                raise ValueError("Each row must contain pixels.")

            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ValueError("All rows must have the same width.")

    return (len(batch), height, width)


def normalize_batch(batch):
    """Validate pixels and normalize them to the range 0 to 1."""

    original_shape = get_shape(batch)

    normalized = []

    for image in batch:
        normalized_image = []

        for row in image:
            normalized_row = []

            for pixel in row:
                if (
                    isinstance(pixel, bool)
                    or not isinstance(pixel, (int, float))
                    or not math.isfinite(pixel)
                ):
                    raise ValueError("Pixels must be valid numbers.")

                if pixel < 0 or pixel > 255:
                    raise ValueError("Pixels must be between 0 and 255.")

                normalized_row.append(pixel / 255)

            normalized_image.append(normalized_row)

        normalized.append(normalized_image)

    if get_shape(normalized) != original_shape:
        raise ValueError("Batch shape changed during normalization.")

    return normalized


if __name__ == "__main__":

    # Main fixture
    batch = [[[0, 255], [128, 64]]]

    print("Original batch:", batch)
    print("Original shape:", get_shape(batch))

    result = normalize_batch(batch)

    print("Normalized batch:", result)
    print("Normalized shape:", get_shape(result))

    # Compare three different input sizes
    experiments = [
        ("Small", [[[0, 255], [128, 64]]]),
        ("Medium", [
            [[0, 255], [128, 64]],
            [[10, 20], [30, 40]]
        ]),
        ("Large", [[
            [0, 25, 50, 75],
            [100, 125, 150, 175],
            [200, 225, 250, 255],
            [10, 20, 30, 40]
        ]])
    ]

    print("\nInput-size comparison:")

    for name, data in experiments:
        original_shape = get_shape(data)
        output = normalize_batch(data)
        pixel_count = (
            original_shape[0] * original_shape[1] * original_shape[2]
        )

        print(
            name,
            "| Shape:", original_shape,
            "| Pixels:", pixel_count,
            "| Shape preserved:", get_shape(output) == original_shape
        )
