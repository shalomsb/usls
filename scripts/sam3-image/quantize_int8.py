import argparse
import inspect
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def preprocess_image(path: Path, image_height: int, image_width: int) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    resized = np.array(image.resize((image_width, image_height), Image.BILINEAR))
    normalized = resized.astype(np.float32) / 127.5 - 1.0
    return normalized.transpose(2, 0, 1)


def build_calibration_data(
    image_dir: str, num_images: int, image_height: int, image_width: int
) -> np.ndarray:
    paths = sorted(
        p
        for p in Path(image_dir).iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"No images found in {image_dir}")
    paths = paths[:num_images]
    print(f"Building calibration data from {len(paths)} images "
          f"at {image_height}x{image_width}")
    return np.stack(
        [preprocess_image(p, image_height, image_width) for p in paths]
    )


def main():
    parser = argparse.ArgumentParser(
        description="Static INT8 PTQ (QDQ ONNX) for the SAM3 vision encoder "
        "using NVIDIA TensorRT Model Optimizer"
    )
    parser.add_argument(
        "--onnx", type=str, required=True, help="Path to FP32 vision-encoder.onnx"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path (default: <input>-int8.onnx)",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        required=True,
        help="Directory with representative calibration images",
    )
    parser.add_argument("--num-images", type=int, default=64)
    parser.add_argument("--image-height", type=int, default=1008)
    parser.add_argument("--image-width", type=int, default=1008)
    parser.add_argument(
        "--calibration-method", type=str, default="entropy", choices=["entropy", "max"]
    )
    parser.add_argument(
        "--calibration-eps",
        type=str,
        default="cuda:0,cpu",
        help="Comma-separated execution providers for calibration",
    )
    args = parser.parse_args()

    if args.image_height % 14 != 0 or args.image_width % 14 != 0:
        raise ValueError("image_height and image_width must be multiples of 14")

    from modelopt.onnx.quantization import quantize

    calibration_data = build_calibration_data(
        args.image_dir, args.num_images, args.image_height, args.image_width
    )

    output_path = args.output or str(
        Path(args.onnx).with_name(Path(args.onnx).stem + "-int8.onnx")
    )

    kwargs = dict(
        onnx_path=args.onnx,
        quantize_mode="int8",
        calibration_data={"images": calibration_data},
        calibration_method=args.calibration_method,
        calibration_eps=[ep.strip() for ep in args.calibration_eps.split(",")],
        output_path=output_path,
        verbose=True,
    )
    # Keep compatibility across modelopt versions with differing signatures
    supported = inspect.signature(quantize).parameters
    quantize(**{k: v for k, v in kwargs.items() if k in supported})

    print(f"Saved INT8 QDQ model to {output_path}")


if __name__ == "__main__":
    main()
