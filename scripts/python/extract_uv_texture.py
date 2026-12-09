"""Extract UV-covered texture regions from a mesh export into cropped PNG files.

Usage: python extract_uv_texture.py mesh-uv.json UnityProject output-folder
Requires Pillow. Uses the texturePath, textureScale and textureOffset in the JSON.
UV0 is assumed. Custom shader UV changes are not reproduced.
"""

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter


def make_mask(uvs, triangles, size, scale, offset, wrap):
    width, height = size
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    uncovered_large_triangle = False
    if len(triangles) % 3:
        raise ValueError("Triangle index count must be divisible by three.")

    for start in range(0, len(triangles), 3):
        points = []
        for index in triangles[start:start + 3]:
            if index < 0 or index >= len(uvs):
                raise ValueError("Triangle refers to an invalid UV index.")
            uv = uvs[index]
            u = uv["x"] * scale["x"] + offset["x"]
            v = uv["y"] * scale["y"] + offset["y"]
            if not math.isfinite(u) or not math.isfinite(v):
                raise ValueError("UV coordinates must be finite.")
            points.append((u, v))

        # Repeat wrapping can place one triangle across several texture tiles.
        if wrap == "repeat":
            first_x = math.floor(min(p[0] for p in points))
            last_x = math.floor(max(p[0] for p in points))
            first_y = math.floor(min(p[1] for p in points))
            last_y = math.floor(max(p[1] for p in points))
            if (last_x - first_x + 1) * (last_y - first_y + 1) > 256:
                # A large repeated triangle can cover an entire texture tile.
                # If all four corners of any tile are inside it, every source
                # pixel is used and no tile-by-tile drawing is necessary.
                a, b, c = points
                def inside(point):
                    signs = []
                    for one, two in [(a, b), (b, c), (c, a)]:
                        signs.append((two[0]-one[0])*(point[1]-one[1]) - (two[1]-one[1])*(point[0]-one[0]))
                    return min(signs) >= 0 or max(signs) <= 0
                full_tile = False
                for weights in [(1/3, 1/3, 1/3), (.5, .25, .25), (.25, .5, .25), (.25, .25, .5)]:
                    x = math.floor(sum(p[0]*w for p,w in zip(points, weights)))
                    y = math.floor(sum(p[1]*w for p,w in zip(points, weights)))
                    if all(inside(corner) for corner in [(x,y),(x+1,y),(x,y+1),(x+1,y+1)]):
                        full_tile = True
                        break
                if full_tile:
                    return Image.new("L", size, 255)
                # A later triangle may prove that the whole texture is used.
                uncovered_large_triangle = True
                continue
            for tile_x in range(first_x, last_x + 1):
                for tile_y in range(first_y, last_y + 1):
                    pixels = [(round((u - tile_x) * (width - 1)),
                               round((1 - (v - tile_y)) * (height - 1)))
                              for u, v in points]
                    draw.polygon(pixels, fill=255)
        else:
            # Out-of-range clamp sampling needs special edge-footprint handling.
            # Refuse it rather than silently omit pixels.
            if any(u < 0 or u > 1 or v < 0 or v > 1 for u, v in points):
                raise ValueError("Clamp mode currently requires UVs inside 0..1.")
            pixels = [(round(u * (width - 1)), round((1 - v) * (height - 1)))
                      for u, v in points]
            draw.polygon(pixels, fill=255)
    if uncovered_large_triangle and mask.getextrema() != (255, 255):
        raise ValueError("Triangle spans too many texture tiles and full coverage cannot be proven.")
    return mask


def extract(uv_file, project, output, padding, wrap):
    data = json.loads(uv_file.read_text(encoding="utf-8-sig"))
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "object": data["name"],
        "objectID": data.get("globalObjectID"),
        "method": "Rasterized UV0 triangle masks. Cropped original decoded pixels, no material tint applied.",
        "wrap": wrap,
        "paddingPixels": padding,
        "coordinateSystem": "Crop uses PNG top-left pixel coordinates, right/bottom exclusive. UV origin is bottom-left.",
        "limitations": "Approximate raster coverage, not exact GPU sampling. Mipmaps, anisotropic filtering, custom shader UVs and appearance are not reproduced. PNG is 8-bit RGBA, HDR precision is not preserved.",
        "parts": [],
    }

    for part in data["submeshes"]:
        item = {"material": part["material"], "materialIndex": part["materialIndex"]}
        report["parts"].append(item)
        relative = part.get("texturePath")
        if not relative:
            item["status"] = "Skipped: UV export has no base texture reference for this material."
            continue
        source = (project / relative).resolve()
        if not source.is_relative_to(project.resolve()):
            raise ValueError("Texture path must be inside the Unity project.")
        with Image.open(source) as original:
            image = original.convert("RGBA")

        mask = make_mask(data["uv"], part["triangles"], image.size,
                         part["textureScale"], part["textureOffset"], wrap)
        covered = sum(mask.histogram()[1:])
        if padding:
            mask = mask.filter(ImageFilter.MaxFilter(padding * 2 + 1))
        box = mask.getbbox()
        if box is None:
            item["status"] = "Skipped: no covered pixels."
            continue

        # Preserve the source alpha inside the mask. Clear hidden RGB outside it.
        alpha = ImageChops.multiply(image.getchannel("A"), mask)
        selected = Image.new("RGBA", image.size)
        selected.paste(image, (0, 0), mask)
        selected.putalpha(alpha)
        selected = selected.crop(box)
        filename = f"material-{part['materialIndex']}-texture.png"
        destination = output / filename
        selected.save(destination)

        item.update({
            "status": "Extracted",
            "sourceTexture": relative,
            "sourceDimensions": list(image.size),
            "cropBox": list(box),
            "outputDimensions": list(selected.size),
            "uvCoveredPixelCount": covered,
            "uvCoveredPercent": round(100 * covered / (image.width * image.height), 3),
            "png": filename,
            "sourceBytes": source.stat().st_size,
            "pngBytes": destination.stat().st_size,
        })
        print(f"{part['material']}: {selected.size}, {destination.stat().st_size:,} bytes")

    (output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uv_json", type=Path)
    parser.add_argument("unity_project", type=Path)
    parser.add_argument("output_folder", type=Path)
    parser.add_argument("--padding", type=int, default=1)
    parser.add_argument("--wrap", choices=["repeat", "clamp"], default="repeat")
    args = parser.parse_args()
    if not 0 <= args.padding <= 8:
        parser.error("Padding must be between 0 and 8.")
    extract(args.uv_json, args.unity_project, args.output_folder, args.padding, args.wrap)


if __name__ == "__main__":
    main()
