import urllib.request
import os

# Try a more stable URL or a different mirror if possible, 
# or use the Google Fonts API download link structure.
# This is a direct link to a raw TTF from a repo that hosts Google Fonts.
url = "https://github.com/google/fonts/raw/main/ofl/notosansmalayalam/NotoSansMalayalam-Regular.ttf"

# Let's try to find a valid URL. The previous one might have had a typo or repo change.
# Trying 'gh-pages' or other branches often works for font repos.
# Actually, let's try a different source if that one failed.
# Let's try downloading from a specific commit or a different trusted source.
# Or, let's just use the 'Bold' version to see if it exists, or 'Medium'.
# But wait, the previous error was 404. Let's try 'VariableFont_wdth,wght.ttf' if it's a variable font now.
# https://github.com/google/fonts/blob/main/ofl/notosansmalayalam/NotoSansMalayalam%5Bwdth,wght%5D.ttf?raw=true

url = "https://github.com/google/fonts/raw/main/ofl/notosansmalayalam/NotoSansMalayalam%5Bwdth%2Cwght%5D.ttf"
filename = "NotoSansMalayalam-Regular.ttf"

print(f"Downloading {filename} from {url}...")

try:
    # Set headers to avoid 403/404 in some cases
    opener = urllib.request.build_opener()
    opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
    urllib.request.install_opener(opener)
    
    urllib.request.urlretrieve(url, filename)
    if os.path.exists(filename) and os.path.getsize(filename) > 0:
        print(f"✅ Success! Font saved to {os.path.abspath(filename)}")
    else:
        print("❌ Download failed (empty file).")
except Exception as e:
    print(f"❌ Error: {e}")
