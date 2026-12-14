from PIL import Image, ImageDraw, ImageFont
from string import printable, ascii_letters
import numpy as np

font = ImageFont.truetype(font="assets/fonts/Consolas-Regular.ttf", size=10)

chars_to_analyze = list("@#%&*+=-:k")
# chars_to_analyze = list(set(printable) - set(ascii_letters) - set(list("0123456789")))

# Test from remote pc

ASCII_LEN = 150

IMAGE_PATH = "assets/images/cat.jpg"

def calculate_brightness():
    bright = {}

    for char in chars_to_analyze:
        bbox = font.getbbox(char)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        print(char, width, height)

        image = Image.new(mode="RGB", size=(26, 26), color=(255, 255, 255))
        d1 = ImageDraw.Draw(image)
        d1.text((0, 0), text=char, fill=(0, 0, 0), font=font)

        pixels = Image.Image.get_flattened_data(image)
        brightness = sum([pixel[0]/255 for pixel in pixels])/len(pixels)

        bright[char] = brightness
    
    return dict(sorted(bright.items(), key=lambda x: x[1], reverse=True))

def main():
    bbox = font.getbbox(chars_to_analyze[0])
    width = bbox[2] - bbox[0]

    bright = calculate_brightness()

    original_image = Image.open(IMAGE_PATH)
    grayscaled_image = original_image.convert(mode="L")
    size = original_image.size
    ascii_size = (ASCII_LEN, size[1]//(size[0]//ASCII_LEN))
    scaled_image = grayscaled_image.resize(size=ascii_size)
    # scaled_image.show()

    ascii_image = Image.new(mode="L", size=(size[0], size[1]), color=255)
    d1 = ImageDraw.Draw(ascii_image)

    pixels = scaled_image.get_flattened_data()


    matrix = np.array(pixels).reshape(size[1]//(size[0]//ASCII_LEN), ASCII_LEN)

    scaled_bright = {k: min(pixels) + ((v - min(bright.values())) * (max(pixels) - min(pixels))) / (max(bright.values()) - min(bright.values())) for k, v in bright.items()}

    print(scaled_bright)

    # cell_size = 

    for i in range(matrix.shape[0]):
        line = ""
        for j in range(matrix.shape[1]):
            pixel_brightness = matrix[i][j]
            relative_bright = {k: abs(pixel_brightness - v) for k, v in scaled_bright.items()}
            most_suitable_char = min(relative_bright.items(), key=lambda x: x[1])[0]
            line += most_suitable_char
        d1.text((0, width*i), text=line, color=0, font=font)

    ascii_image.save(f"result/{IMAGE_PATH.split("/")[-1].split(".")[0]}.png")
    # ascii_image.show()    

if __name__ == "__main__":
    main()