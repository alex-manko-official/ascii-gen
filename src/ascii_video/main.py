from PIL import Image, ImageDraw, ImageFont
from string import printable, ascii_letters
import numpy as np


font = ImageFont.truetype(font="assets/fonts/Consolas-Regular.ttf", size=13)

chars_to_analyze = list("@#%&*+=-:k")
# chars_to_analyze = list(set(printable) - set(ascii_letters) - set(list("0123456789")))

def calculate_brightness():
    bright = {}

    for char in chars_to_analyze:
        bbox = font.getbbox(char)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        print(char, width, height)

        image = Image.new(mode="RGB", size=(26, 26))
        d1 = ImageDraw.Draw(image)
        d1.text((0, 0), text=char, fill=(255, 255, 255), font=font)

        pixels = Image.Image.get_flattened_data(image)
        brightness = sum([pixel[0]/255 for pixel in pixels])/len(pixels)

        bright[char] = round(brightness, 3)
    
    return dict(sorted(bright.items(), key=lambda x: x[1], reverse=True))

def main():
    bright = calculate_brightness()
    scaled_bright = {k: v/max(bright.values())*100 for k, v in bright.items()}

    image = Image.open("assets/images/test.jpg").convert(mode="L")
    image_size = image.size
    size = (100, int(image_size[1]/(image_size[0]/100)))
    image = image.resize(size=size)
    #image.show()

    ascii_image = Image.new(mode="L", size=image_size, color=255)
    d1 = ImageDraw.Draw(ascii_image)

    pixels = image.get_flattened_data()

    matrix = np.array(pixels).reshape(100, 100)

    x = 100/max(pixels)
    scaled_relative_bright = {k: v/x for k, v in scaled_bright.items()}

    for i in range(size[1]):
        line = ""
        for j in range(size[0]):
            pixel_brightness = matrix[i][j]
            relative_bright = {k: abs(pixel_brightness - v) for k, v in scaled_relative_bright.items()}
            most_suitable_char = min(relative_bright.items(), key=lambda x: x[1])[0]
            line += most_suitable_char
        d1.text((0, 8*i), text=line, color=0, font=font)
    ascii_image.show()

    

if __name__ == "__main__":
    main()