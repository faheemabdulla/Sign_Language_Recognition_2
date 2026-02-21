from PIL import Image, ImageDraw, ImageFont
import os

def test_font():
    # Create valid image
    img = Image.new('RGB', (400, 200), color=(0, 0, 0))
    d = ImageDraw.Draw(img)
    
    # Text to test
    text = "മലയാളം (Malayalam)"
    
    font_paths = [
        "C:\\Windows\\Fonts\\Nirmala.ttf",
        "C:\\Windows\\Fonts\\NirmalaB.ttf",
        "C:\\Windows\\Fonts\\Dhad.ttf", # Sometimes Kartika
        "C:\\Windows\\Fonts\\Kartika.ttf",
        "arialuni.ttf",
        "C:\\Windows\\Fonts\\arial.ttf" # Fallback
    ]
    
    found_font = False
    
    for path in font_paths:
        if os.path.exists(path):
            print(f"Testing Font: {path}")
            try:
                fnt = ImageFont.truetype(path, 40)
                d.text((10, 60), text, font=fnt, fill=(255, 255, 255))
                # If we get here without error, it loaded. 
                # But does it render? We can't easily check programmatically without heavy OCR, 
                # but we can try to save it.
                img.save(f"test_render_{os.path.basename(path)}.png")
                print(f"✅ Savings test image for {path}")
                found_font = True
            except Exception as e:
                print(f"❌ Failed to load {path}: {e}")
        else:
             print(f"⚠️  Not found: {path}")

    if not found_font:
        print("❌ No suitable fonts found!")

if __name__ == "__main__":
    test_font()
