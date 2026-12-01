import os
import argparse
from pathlib import Path
import numpy as np
import cv2
from tqdm import tqdm
import math

IMAGE_SIZE_METERS = 50
DEBUG_IMAGE_NAME = "img_0036_png.rf.80cd3442ea08e1bfa1ae08797dfa17ba.jpg"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Path to the dataset directory.")
    parser.add_argument("--radius-cm", type=int, default=150,
                        help="Buffer radius in centimeters (default: 150).")
    parser.add_argument(
        "--mode",
        type=str,
        default="polygon_buffer",
        choices=["polygon_buffer", "no_buffer", "polygon_center", "grid_center"],
        help="Tipo de máscara a ser gerada (default: polygon_buffer)."
    )
    parser.add_argument(
        "--no-buffer",
        action="store_true",
        help="Atalho para gerar máscaras sem buffer (--mode no_buffer)."
    )
    parser.add_argument(
        "--masks-dirname",
        type=str,
        default="masks",
        help="Nome da pasta de saída dentro de cada split (ex.: masks_buffer, "
             "masks_no_buffer), para que as variantes não se sobrescrevam.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help=f"Exibe o debug somente para a imagem {DEBUG_IMAGE_NAME}."
    )
    return parser.parse_args()


def create_spray_zone_buffer(
    image_path: Path,
    label_path: Path,
    radius_cm: float,
    mode: str = "polygon_buffer",
    debug: bool = False
) -> np.ndarray:

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Não foi possível ler a imagem: {image_path}")

    height, width = image.shape[:2]

    # Todo tile cobre IMAGE_SIZE_METERS no lado maior. Os tiles de borda não
    # quadrados (ex.: 1014 x 3428 px) mantêm 50 m no lado maior e são cortados
    # no menor, então a GSD real sai do lado maior, e não da largura.
    image_gsd = IMAGE_SIZE_METERS * 100 / max(width, height)
    radius_px = int(radius_cm / image_gsd)

    cell_size = max(1, round(radius_px * math.sqrt(2)))

    num_cols = math.ceil(width / cell_size)
    num_rows = math.ceil(height / cell_size)

    grid_width = num_cols * cell_size
    grid_height = num_rows * cell_size

    start_x = (width - grid_width) / 2
    start_y = (height - grid_height) / 2

    # ---------------------------------------------------------
    # Debug
    # ---------------------------------------------------------

    is_debug = debug and image_path.name == DEBUG_IMAGE_NAME

    show_image = image.copy() if is_debug else None

    # ---------------------------------------------------------
    # Máscaras
    # ---------------------------------------------------------

    # 1. Círculo com radius_cm no centro de cada polígono
    mask_center = np.zeros((height, width), dtype=np.uint8)

    # 2. Círculo com radius_cm no centro de cada célula ocupada
    mask_grid = np.zeros((height, width), dtype=np.uint8)

    # União de todos os polígonos.
    #
    # Substitui a criação de um poly_mask gigante para cada label.
    all_polygons_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    # ---------------------------------------------------------
    # Coordenadas da grid
    #
    # Calculadas uma única vez.
    # ---------------------------------------------------------

    cell_x0 = np.array(
        [
            round(
                start_x
                + (col + 0.5) * cell_size
                - cell_size / 2
            )
            for col in range(num_cols)
        ],
        dtype=np.int32
    )

    cell_y0 = np.array(
        [
            round(
                start_y
                + (row + 0.5) * cell_size
                - cell_size / 2
            )
            for row in range(num_rows)
        ],
        dtype=np.int32
    )

    cell_x1 = cell_x0 + cell_size
    cell_y1 = cell_y0 + cell_size

    # Coordenadas clipadas para dentro da imagem.
    ix0 = np.maximum(cell_x0, 0)
    iy0 = np.maximum(cell_y0, 0)

    ix1 = np.minimum(cell_x1, width)
    iy1 = np.minimum(cell_y1, height)

    # ---------------------------------------------------------
    # Desenha grid somente quando ela será exibida
    # ---------------------------------------------------------

    if is_debug:
        for row in range(num_rows):
            y0 = cell_y0[row]
            y1 = cell_y1[row]

            for col in range(num_cols):
                x0 = cell_x0[col]
                x1 = cell_x1[col]

                cv2.rectangle(
                    show_image,
                    (x0, y0),
                    (x1, y1),
                    (255, 255, 255),
                    3
                )

    # ---------------------------------------------------------
    # Labels
    # ---------------------------------------------------------

    if label_path.exists():

        with open(label_path, "r") as f:
            for label in f:

                parts = label.strip().split()

                if len(parts) < 7:
                    continue

                coords = list(map(float, parts[1:]))

                points = np.array(
                    [
                        (
                            int(coords[k] * width),
                            int(coords[k + 1] * height)
                        )
                        for k in range(
                            0,
                            len(coords) - 1,
                            2
                        )
                    ],
                    dtype=np.int32
                )

                # -------------------------------------------------
                # Centroide
                # -------------------------------------------------

                M = cv2.moments(points)

                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                else:
                    cx = int(points[:, 0].mean())
                    cy = int(points[:, 1].mean())

                # -------------------------------------------------
                # Adiciona diretamente à máscara global
                # -------------------------------------------------

                cv2.fillPoly(
                    all_polygons_mask,
                    [points],
                    255
                )

                # -------------------------------------------------
                # Máscara 1
                # -------------------------------------------------

                cv2.circle(
                    mask_center,
                    (cx, cy),
                    radius_px,
                    255,
                    -1
                )

                # -------------------------------------------------
                # Contorno ciano e centroide azul para debug
                # -------------------------------------------------

                if is_debug:
                    cv2.polylines(
                        show_image,
                        [points],
                        isClosed=True,
                        color=(255, 255, 0),
                        thickness=4
                    )
                    cv2.circle(
                        show_image,
                        (cx, cy),
                        10,
                        (255, 0, 0),
                        -1
                    )

    # ---------------------------------------------------------
    # Descobre células ocupadas
    #
    # Antes:
    #   para cada polígono
    #       para cada row
    #           para cada col
    #               .any()
    #
    # Agora:
    #   1 integral da máscara global
    #   consultas O(1) por célula
    # ---------------------------------------------------------

    integral = cv2.integral(
        all_polygons_mask,
        sdepth=cv2.CV_64F
    )

    for row in range(num_rows):

        y0 = iy0[row]
        y1 = iy1[row]

        if y0 >= y1:
            continue

        valid_cols = ix0 < ix1

        # Soma de pixels de todas as células desta linha
        # calculada de forma vetorizada.
        cell_sums = (
            integral[y1, ix1]
            - integral[y0, ix1]
            - integral[y1, ix0]
            + integral[y0, ix0]
        )

        occupied_cols = np.flatnonzero(
            valid_cols & (cell_sums > 0)
        )

        for col in occupied_cols:

            cell_cx = round(
                start_x + (col + 0.5) * cell_size
            )

            cell_cy = round(
                start_y + (row + 0.5) * cell_size
            )

            # -------------------------------------------------
            # Centro vermelho somente no debug
            # -------------------------------------------------

            if is_debug:
                cv2.circle(
                    show_image,
                    (cell_cx, cell_cy),
                    10,
                    (0, 0, 255),
                    -1
                )

            # -------------------------------------------------
            # Máscara 2
            # -------------------------------------------------

            cv2.circle(
                mask_grid,
                (cell_cx, cell_cy),
                radius_px,
                255,
                -1
            )

    # ---------------------------------------------------------
    # Máscara 3
    #
    # dilate(union(polygons)) é equivalente a
    # union(dilate(polygon_i)).
    # Calculada para todas as imagens, independentemente do debug.
    # ---------------------------------------------------------

    kernel_size = 2 * radius_px + 1

    buffer_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    mask_polygon_buffer = cv2.dilate(
        all_polygons_mask,
        buffer_kernel,
        iterations=1
    )

    # ---------------------------------------------------------
    # Debug
    # ---------------------------------------------------------

    if is_debug:

        mask_no_buffer_bgr = cv2.cvtColor(
            all_polygons_mask,
            cv2.COLOR_GRAY2BGR
        )

        mask_center_bgr = cv2.cvtColor(
            mask_center,
            cv2.COLOR_GRAY2BGR
        )

        mask_grid_bgr = cv2.cvtColor(
            mask_grid,
            cv2.COLOR_GRAY2BGR
        )

        mask_polygon_buffer_bgr = cv2.cvtColor(
            mask_polygon_buffer,
            cv2.COLOR_GRAY2BGR
        )

        # -----------------------------------------------------
        # Adiciona título acima de cada imagem
        # -----------------------------------------------------

        def add_title(img, title):

            title_height = 140

            output = cv2.copyMakeBorder(
                img,
                title_height,
                0,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0)
            )

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 3.0
            thickness = 6

            text_size, baseline = cv2.getTextSize(
                title,
                font,
                font_scale,
                thickness
            )

            text_width = text_size[0]
            text_height = text_size[1]

            x = max(
                10,
                (output.shape[1] - text_width) // 2
            )

            y = (title_height + text_height) // 2

            cv2.putText(
                output,
                title,
                (x, y),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA
            )

            return output

        panel_original = add_title(
            show_image,
            "Image + Grid"
        )

        panel_no_buffer = add_title(
            mask_no_buffer_bgr,
            "No Buffer"
        )

        panel_center = add_title(
            mask_center_bgr,
            "Polygon Center"
        )

        panel_grid = add_title(
            mask_grid_bgr,
            "Grid Center"
        )

        panel_buffer = add_title(
            mask_polygon_buffer_bgr,
            "Polygon Buffer"
        )

        debug_image = cv2.hconcat([
            panel_original,
            panel_no_buffer,
            panel_center,
            panel_grid,
            panel_buffer
        ])

        debug_dir = Path("masks_debug")
        debug_dir.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(debug_dir / "mask_mosaic.png"), debug_image)
        cv2.imwrite(str(debug_dir / "image_grid.png"), show_image)
        cv2.imwrite(str(debug_dir / "no_buffer.png"), all_polygons_mask)
        cv2.imwrite(str(debug_dir / "polygon_center.png"), mask_center)
        cv2.imwrite(str(debug_dir / "grid_center.png"), mask_grid)
        cv2.imwrite(str(debug_dir / "polygon_buffer.png"), mask_polygon_buffer)

        try:
            cv2.namedWindow(
                "Debug",
                cv2.WINDOW_NORMAL
            )

            cv2.resizeWindow(
                "Debug",
                1900,
                600
            )

            cv2.imshow(
                "Debug",
                debug_image
            )

            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error as e:
            print(f"[AVISO] Não foi possível exibir a janela interativa (GUI indisponível): {e}")

    # masks available: polygon_buffer, no_buffer, polygon_center, grid_center
    masks = {
        "polygon_buffer": mask_polygon_buffer,
        "no_buffer": all_polygons_mask,
        "polygon_center": mask_center,
        "grid_center": mask_grid,
    }

    mode_normalized = mode.lower().replace("-", "_")
    alias_map = {
        "polygon_buffer": "polygon_buffer",
        "buffer": "polygon_buffer",
        "no_buffer": "no_buffer",
        "none": "no_buffer",
        "polygon_no_buffer": "no_buffer",
        "raw": "no_buffer",
        "polygon_center": "polygon_center",
        "center": "polygon_center",
        "grid_center": "grid_center",
        "grid": "grid_center",
    }
    selected_mode = alias_map.get(mode_normalized, mode_normalized)
    if selected_mode not in masks:
        raise ValueError(
            f"Modo de máscara desconhecido: '{mode}'. "
            f"Opções válidas: {list(masks.keys())}"
        )
    return masks[selected_mode]

def main():
    args = parse_args()
    dataset_path = args.dataset
    mode = "no_buffer" if args.no_buffer else args.mode

    splits = [f for f in dataset_path.iterdir() if f.is_dir()]

    for split in splits:
        images_path = split / "images"
        labels_path = split / "labels"

        if not images_path.exists():
            print(f"[ERRO] '{images_path}' não encontrado - pulando split '{split.name}'.")
            continue
        if not labels_path.exists():
            print(f"[ERRO] '{labels_path}' não encontrado - pulando split '{split.name}'.")
            continue

        masks_path = split / args.masks_dirname
        masks_path.mkdir(exist_ok=True)

        image_files = sorted(images_path.glob("*"))
        image_files = [p for p in image_files
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")]

        if args.debug:
            image_files = [p for p in image_files if p.name == DEBUG_IMAGE_NAME]
            if not image_files:
                continue

        print(f"\n[{split.name}] {len(image_files)} imagens encontradas (Modo: {mode})")

        for image_path in tqdm(image_files):
            label_path = labels_path / image_path.with_suffix(".txt").name
            mask_path = masks_path / image_path.with_suffix(".png").name

            mask = create_spray_zone_buffer(
                image_path,
                label_path,
                args.radius_cm,
                mode=mode,
                debug=args.debug
            )
            cv2.imwrite(str(mask_path), mask)

        print(f"[{split.name}] Máscaras salvas em '{masks_path}'")

        if args.debug and image_files:
            break

    print("\nConcluído.")


if __name__ == "__main__":
    main()