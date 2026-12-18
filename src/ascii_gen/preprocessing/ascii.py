from PIL import Image, ImageDraw, ImageFont
from string import printable, ascii_letters
import numpy as np
from ascii_gen.config import chars_to_analyze
from pathlib import Path

font = ImageFont.truetype(font="assets/fonts/Consolas-Regular.ttf", size=15)

ASCII_LEN = 128
CELL_SIZE = 12

def calculate_brightness():
    bright = {}

    for char in chars_to_analyze:
        image = Image.new(mode="RGB", size=(26, 26), color=(255, 255, 255))
        d1 = ImageDraw.Draw(image)
        d1.text((0, 0), text=char, fill=(0, 0, 0), font=font)

        pixels = Image.Image.get_flattened_data(image)
        brightness = sum([pixel[0]/255 for pixel in pixels])/len(pixels)

        bright[char] = brightness
    
    return dict(sorted(bright.items(), key=lambda x: x[1], reverse=True))

def image_to_ascii(image):
    bright = calculate_brightness()

    original_image = image
    grayscaled_image = original_image.convert(mode="L")
    size = grayscaled_image.size

    pixels = grayscaled_image.get_flattened_data()

    matrix = np.array(pixels).reshape(size[1], size[0])

    scaled_bright = {k: min(pixels) + ((v - min(bright.values())) * (max(pixels) - min(pixels))) / (max(bright.values()) - min(bright.values())) for k, v in bright.items()}

    text = []
    for i in range(matrix.shape[0]):
        line = []
        for j in range(matrix.shape[1]):
            pixel_brightness = matrix[i][j]
            relative_bright = {k: abs(pixel_brightness - v) for k, v in scaled_bright.items()}
            most_suitable_char = min(relative_bright.items(), key=lambda x: x[1])[0]
            line.append(most_suitable_char)
        text.append(line)
    return text

def save_as_image(text, x, y, **kwargs):
    path = Path(kwargs.get("path", "result/test.png"))
    path.parent.mkdir(parents=True, exist_ok=True)
    ascii_image = Image.new(mode="L", size=(CELL_SIZE*x, CELL_SIZE*y), color=255)
    d1 = ImageDraw.Draw(ascii_image)
    for i in range(len(text)):
        line = text[i]
        for j in range(len(line)):
            char = line[j]
            d1.text(xy=(CELL_SIZE*j, CELL_SIZE*i), text=char, color=0, fonr=font)
    ascii_image.save(path)

if __name__ == "__main__":
    image = Image.open("assets/images/cat.jpg")
    text = image_to_ascii(image)
    save_as_image(text, 800, 800)