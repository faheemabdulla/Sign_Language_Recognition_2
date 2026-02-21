import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

# 1. Define Mapping
malayalam_map = {
    "a": "അ", "aa": "ആ", "i": "ഇ", "ee": "ഈ", "u": "ഉ", "oo": "ഊ",
    "r": "ഋ", "e": "എ", "ae": "ഏ", "ai": "ഐ", "o": "ഒ", "oa": "ഓ",
    "au": "ഔ", "am": "അം", "ah": "അഃ",
    "ka": "ക", "kha": "ഖ", "ga": "ഗ", "gha": "ഘ", "nga": "ങ",
    "cha": "ച", "chha": "ഛ", "ja": "ജ", "jha": "ഝ", "nja": "ഞ",
    "ta": "ട", "tha": "ഠ", "da": "ഡ", "dha": "ഢ", "na": "ണ",
    "tha2": "ത", "thha": "ഥ", "da2": "ദ", "dha2": "ധ", "na2": "ന",
    "pa": "പ", "pha": "ഫ", "ba": "ബ", "bha": "ഭ", "ma": "മ",
    "ya": "യ", "ra": "ര", "la": "ല", "va": "വ", "sha": "ശ",
    "sha2": "ഷ", "sa": "സ", "ha": "ഹ", "la2": "ള", "zha": "ഴ", "ra2": "റ",
    "space": " ", "del": "DEL", "nothing": ""
}

# 2. Test Mapping Logic
test_keys = ["a", "aa", "i", "ka", "TEST_MISSING"]
print("--- MAPPING TEST ---")
for key in test_keys:
    mapped = malayalam_map.get(key.lower(), key)
    print(f"Key: '{key}' -> Mapped: '{mapped}'")

# 3. Test Font Loading
print("\n--- FONT TEST ---")
font_path = "NotoSansMalayalam-Regular.ttf"
abs_font_path = os.path.abspath(font_path)
print(f"Looking for font at: {abs_font_path}")

if not os.path.exists(abs_font_path):
    print("❌ FONT FILE NOT FOUND! Using default.")
    font = ImageFont.load_default()
else:
    print("✅ Font file found.")
    try:
        font = ImageFont.truetype(abs_font_path, 40)
        print("✅ Font loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading font: {e}")
        font = ImageFont.load_default()

# 4. Render Image
print("\n--- RENDER TEST ---")
img = np.zeros((200, 600, 3), dtype=np.uint8)
img_pil = Image.fromarray(img)
draw = ImageDraw.Draw(img_pil)

text_to_render = f"Test: {malayalam_map['a']} {malayalam_map['ka']}"
draw.text((10, 50), text_to_render, font=font, fill=(255, 255, 255))

# Save
output_filename = "debug_render_output.png"
img_pil.save(output_filename)
print(f"Saved render test to {output_filename}")
print("Please open this image to see if Malayalam characters appear.")
