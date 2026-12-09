"""Prepare transparent texture crops without exposing hidden RGB pixels."""
from io import BytesIO
from PIL import Image

# Same neutral background for previews, CLIP and Gemma.
BACKGROUND = (45, 48, 54)


def opaque_rgb(image):
    if 'A' not in image.getbands() and 'transparency' not in image.info:
        return image.convert('RGB')
    rgba = image.convert('RGBA')
    background = Image.new('RGBA', rgba.size, BACKGROUND + (255,))
    return Image.alpha_composite(background, rgba).convert('RGB')


def opaque_image_bytes(data):
    # Preserve ordinary screenshots byte for byte, keeping existing request caches valid.
    with Image.open(BytesIO(data)) as image:
        if 'A' not in image.getbands() and 'transparency' not in image.info:
            return data
        if image.convert('RGBA').getchannel('A').getextrema() == (255, 255):
            return data
        output = BytesIO()
        opaque_rgb(image).save(output, format='PNG')
        return output.getvalue()
