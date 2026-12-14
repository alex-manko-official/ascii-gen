from PIL import Image, ImageDraw, ImageFont
from string import printable, ascii_letters
import numpy as np

font = ImageFont.truetype(font="assets/fonts/Consolas-Regular.ttf", size=15)

chars_to_analyze = list("@#%&*+=-:k")

ASCII_LEN = 128
CELL_SIZE = 12
IMAGE_PATH = "assets/images/cat.jpg"

def calculate_brightness():
    bright = {}

    for char in chars_to_analyze:
        bbox = font.getbbox(char)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]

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
    size = original_image.size

    pixels = grayscaled_image.get_flattened_data()

    matrix = np.array(pixels).reshape(CELL_SIZE*ASCII_LEN, CELL_SIZE*ASCII_LEN)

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

def save_as_image(text):
    ascii_image = Image.new(mode="L", size=(CELL_SIZE*ASCII_LEN, CELL_SIZE*ASCII_LEN), color=255)
    d1 = ImageDraw.Draw(ascii_image)
    for i in range(len(text)):
        line = text[i]
        for j in range(len(line)):
            char = line[j]
            d1.text(xy=(CELL_SIZE*j, CELL_SIZE*i), text=char, color=0, fonr=font)
    ascii_image.save("result/test.png")

if __name__ == "__main__":
    image = Image.open("assets/images/cat.jpg")
    text = image_to_ascii(image)
    save_as_image(text)