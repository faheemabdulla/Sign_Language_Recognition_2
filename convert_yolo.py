import os
import shutil

# --- CONFIGURATION ---
# 1. Path to the folder containing 'dataset_split' and 'data.yaml'
# (Based on your screenshot, this is the folder named "Sign Language Detection")
BASE_DIR = r"C:\Users\fathi\OneDrive\Desktop\newSLR\Sign Language Detection" 

# 2. Output folder for the sorted images
OUTPUT_DIR = "sorted_dataset"

# 3. CLASS NAMES (Exact order from your data.yaml)
CLASS_NAMES = ['yes', 'no', 'hello', 'iloveyou', 'thankyou'] 

# --- MAIN SCRIPT ---
def convert_dataset():
    subsets = ['train', 'val', 'test']
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    print(f"Starting conversion... Saving to '{OUTPUT_DIR}'")

    for subset in subsets:
        # Construct paths to images and labels
        images_path = os.path.join(BASE_DIR, "dataset_split", subset, "images")
        labels_path = os.path.join(BASE_DIR, "dataset_split", subset, "labels")

        if not os.path.exists(images_path):
            print(f"Skipping {subset} (folder not found)")
            continue

        print(f"Processing {subset}...")
        
        # Loop through all label files
        for label_file in os.listdir(labels_path):
            if not label_file.endswith(".txt"):
                continue

            # 1. Read the class ID
            try:
                with open(os.path.join(labels_path, label_file), 'r') as f:
                    line = f.readline()
                    if not line: continue
                    class_id = int(line.split()[0]) # The first number is the ID
                    
                    if class_id >= len(CLASS_NAMES):
                        continue # Safety check
                        
                    class_name = CLASS_NAMES[class_id]
            except:
                continue 

            # 2. Find the matching image (check .jpg, .jpeg, .png)
            image_name_base = label_file.replace(".txt", "")
            
            src_image = None
            for ext in [".jpg", ".jpeg", ".png", ".JPG"]:
                possible_path = os.path.join(images_path, image_name_base + ext)
                if os.path.exists(possible_path):
                    src_image = possible_path
                    image_filename = image_name_base + ext
                    break
            
            if src_image is None:
                continue # Image not found

            # 3. Move/Copy to the new Class Folder
            dest_folder = os.path.join(OUTPUT_DIR, class_name)
            if not os.path.exists(dest_folder):
                os.makedirs(dest_folder)
            
            # We rename it slightly to avoid duplicate names (e.g., train_img1.jpg)
            dest_image = os.path.join(dest_folder, f"{subset}_{image_filename}")
            shutil.copy(src_image, dest_image)

    print(f"\nSuccess! Your sorted images are in the '{OUTPUT_DIR}' folder.")

convert_dataset()