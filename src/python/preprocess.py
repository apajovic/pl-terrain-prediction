import os
import numpy as np
from skimage.transform import resize
from skimage.io import imread, imsave
from PIL import Image

from scipy.interpolate import RegularGridInterpolator
from joblib import Parallel, delayed
from tqdm import tqdm

import argparse


def preprocess_data(config):
    output_size = (
        int(config.get('data.polar_height', config.get('data.num_radii', 256))),
        int(config.get('data.polar_width', config.get('data.num_angles', 256))),
    )
    unwrap_img(
        config.get('data.wrap_dir'),
        config.get('data.unwrap_dir'),
        output_size[1],
        output_size[0],
        output_size,
        config.get('data.make_static', False),
        config.get(
            'data.base_img_path',
            "data/base/out_unwrapped/no_obstacle_unwrapped.png",
        ),
        n_jobs=int(config.get('data.preprocess_jobs', -1)),
        method=config.get('data.unwrap_method', 'nearest'),
        overwrite=bool(config.get('data.overwrite_preprocessed', False)),
    )


def normalize_img(img):
    return (img - np.min(img)) / (np.max(img) - np.min(img)) * 255


def make_static(image, base):
    return np.clip(normalize_img(image) - normalize_img(base), a_min=0, a_max=255)


def make_static_default(image, base):
    return np.clip(image - base, a_min=0, a_max=255)


def _has_expected_size(path, expected_size):
    if not os.path.exists(path):
        return False
    try:
        with Image.open(path) as image:
            return (image.height, image.width) == tuple(expected_size)
    except (OSError, ValueError):
        return False


def process_single_image(
    file_name,
    input_dir,
    output_dir,
    num_angles,
    num_radii,
    img_size,
    statify,
    base_img_path,
    method='nearest',
    overwrite=False,
):
    output_size = tuple(img_size or (num_radii, num_angles))
    out_img_name = f"{os.path.splitext(file_name)[0]}_unwrap.png"
    output_path = os.path.join(output_dir, out_img_name)
    if not overwrite and _has_expected_size(output_path, output_size):
        return "skipped"

    full_path = os.path.join(input_dir, file_name)
    img = imread(full_path)

    center = (img.shape[0] / 2, img.shape[1] / 2)
    if statify:
        base_img = imread(base_img_path)
        if base_img.shape != img.shape:
            base_img = resize(
                base_img,
                img.shape,
                order=1,
                preserve_range=True,
            ).astype(np.uint8)
        img = make_static_default(img, base_img)

    unwrap_img_ = radial_unwrap(
        img,
        num_angles,
        num_radii,
        center,
        method=method,
    )
    img_out = unwrap_img_.astype(np.uint8)
    if img_out.shape != output_size:
        img_out = resize(
            img_out,
            output_size,
            order=1,
            preserve_range=True,
        ).astype(np.uint8)
    temporary_path = f"{output_path}.tmp.png"
    imsave(temporary_path, img_out, check_contrast=False)
    os.replace(temporary_path, output_path)
    return "generated"


def unwrap_img(
    input_dir,
    output_dir,
    num_angles,
    num_radii,
    img_size=None,
    statify=False,
    base_img_path="data/base/out_unwrapped/no_obstacle_unwrapped.png",
    n_jobs=-1,
    method='nearest',
    overwrite=False,
):
    """
    Generate polar PNGs with shape (num_radii, num_angles).

    ``img_size`` remains available for backward-compatible resampling, but
    high-resolution datasets should pass ``(num_radii, num_angles)`` so no
    information is discarded. Existing correctly sized files are skipped
    unless ``overwrite`` is enabled.
    """
    output_size = tuple(img_size or (num_radii, num_angles))
    os.makedirs(output_dir, exist_ok=True)
    file_list = sorted([f for f in os.listdir(input_dir) if f.endswith('.png')])
    results = Parallel(n_jobs=n_jobs)(
        delayed(process_single_image)(
            file_name, input_dir, output_dir, num_angles,
            num_radii, output_size, statify,
            base_img_path=(
                base_img_path
                if os.path.isfile(base_img_path)
                else os.path.join(base_img_path, file_name)
            ),
            method=method,
            overwrite=overwrite,
        ) for file_name in tqdm(file_list)
    )
    return {
        "input_count": len(file_list),
        "generated": results.count("generated"),
        "skipped": results.count("skipped"),
        "output_size": output_size,
    }


def apply_circular_mask(img):
    """
    Primeni kružnu masku na sliku
    Ulaz:
        img - Ulazna slika (matrica, grayscale)
    Izlaz:
        masked_img - Slika sa NaN pikselima van kruga
    """
    height, width = img.shape
    center = (round(height / 2), round(width / 2))
    max_r = min(center[0], center[1], height - center[0], width - center[1])
    XX, YY = np.meshgrid(np.arange(width), np.arange(height))
    dist_from_center = np.sqrt((XX - center[1]) ** 2 + (YY - center[0]) ** 2)
    circle_mask = dist_from_center <= max_r
    masked_img = img.copy()
    masked_img[~circle_mask] = np.nan
    return masked_img


def radial_unwrap(img, num_angles, num_radii, center, method='nearest'):
    """
    Transform image from polar coordinates to rectangular form.
    Uses selectable nearest-neighbor or linear sampling.
    """
    theta = np.linspace(0, 2 * np.pi, num_angles, endpoint=False)
    max_r = min(
        center[0], center[1], img.shape[0] - center[0],
        img.shape[1] - center[1]
    )
    r = np.linspace(0, max_r, num_radii)
    img = img.astype(float)
    y = np.arange(img.shape[0])
    x = np.arange(img.shape[1])
    interpolator = RegularGridInterpolator(
        (y, x), img, method=method, bounds_error=False, fill_value=0
    )

    # Vectorized meshgrid for all (r, theta) pairs
    rr, tt = np.meshgrid(r, theta, indexing='ij')
    xq = center[1] + rr * np.cos(tt)
    yq = center[0] + rr * np.sin(tt)
    coords = np.stack([yq, xq], axis=-1).reshape(-1, 2)
    transformed_img = interpolator(coords).reshape(num_radii, num_angles)
    return transformed_img

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess data for image unwrapping.')

    parser.add_argument('--input_dir', type=str, default='./data/PL_wrap_orig',
                        help='Directory containing input images for unwrapping')
    parser.add_argument('--output_dir', type=str, default='./data/PL_preprocessed',
                        help='Directory to save unwrapped images')
    parser.add_argument('--num_angles', type=int, default=256,
                        help='Number of angles for unwrapping')
    parser.add_argument('--num_radii', type=int, default=256,
                        help='Number of radii for unwrapping')
    parser.add_argument(
        '--img_size',
        nargs=2,
        type=int,
        default=None,
        metavar=('HEIGHT', 'WIDTH'),
        help='Optional output size; defaults to num_radii x num_angles',
    )
    parser.add_argument('--statify', action="store_true",
                        help='Subtract the configured Cartesian base image')
    parser.add_argument('--base_img_path', type=str, default="data/base/out_unwrapped/no_obstacle_unwrapped.png",
                        help='Path to the base image for making static images')
    parser.add_argument(
        '--method',
        choices=('nearest', 'linear'),
        default='nearest',
        help='Cartesian sampling interpolation',
    )
    parser.add_argument('--n_jobs', type=int, default=-1)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    summary = unwrap_img(
        args.input_dir,
        args.output_dir,
        args.num_angles,
        args.num_radii,
        tuple(args.img_size) if args.img_size else None,
        args.statify,
        args.base_img_path,
        n_jobs=args.n_jobs,
        method=args.method,
        overwrite=args.overwrite,
    )
    print(summary)
