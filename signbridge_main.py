import tkinter as tk
from tkinter import ttk, messagebox
import subprocess
import os
import sys  # Added to access the current Python interpreter path

def launch_project():
    choice = mode_var.get()
    
    # This finds the exact path to the python.exe in your (venv)
    python_executable = sys.executable 
    
    # Path to your existing script
    script_path = os.path.join(os.getcwd(), 'sentence_builder.py')

    if choice == "ASL Letters":
        if os.path.exists(script_path):
            messagebox.showinfo("Launching", "Starting ASL Letter Recognition...")
            # Use the venv's python to run the script
            subprocess.Popen([python_executable, script_path])
        else:
            messagebox.showerror("Error", f"Could not find {script_path} in the current folder.")
    
    elif choice == "Malayalam Sign Language":
        # Based on your plan to add Malayalam signs later
        messagebox.showwarning("In Progress", "Malayalam dataset collection pending.")
        
    elif choice == "Word Signs":
        # Based on your plan to add word-level recognition later
        messagebox.showwarning("In Progress", "Word recognition module under development.")
    
    else:
        messagebox.showerror("Error", "Please select a valid mode.")

# --- UI SETUP ---
root = tk.Tk()
root.title("SIGNBRIDGE - Real Time Sign Language Recognition")
root.geometry("600x480")
root.configure(bg="#1e1e1e")

# 1. Project Title
title_label = tk.Label(root, text="SIGNBRIDGE", font=("Helvetica", 48, "bold"), 
                       fg="#00FFCC", bg="#1e1e1e")
title_label.pack(pady=(50, 5))

# 2. Caption
caption_label = tk.Label(root, text="A Real-Time Sign Language Recognition System", 
                         font=("Helvetica", 12, "italic"), fg="white", bg="#1e1e1e")
caption_label.pack(pady=(0, 40))

# 3. Mode Selection Label
select_label = tk.Label(root, text="Choose Recognition Mode:", 
                        font=("Helvetica", 14), fg="#aaaaaa", bg="#1e1e1e")
select_label.pack(pady=10)

# 4. Selection Bar (Dropdown)
mode_var = tk.StringVar()
modes = ["ASL Letters", "Malayalam Sign Language", "Word Signs"]
dropdown = ttk.Combobox(root, textvariable=mode_var, values=modes, state="readonly", font=("Helvetica", 12))
dropdown.pack(pady=10, ipady=5)
dropdown.set("Select Mode")

# 5. Launch Button
launch_btn = tk.Button(root, text="START SYSTEM", command=launch_project, 
                       font=("Helvetica", 14, "bold"), bg="#00FFCC", fg="#1e1e1e",
                       activebackground="#00ccaa", cursor="hand2", padx=20, pady=10)
launch_btn.pack(pady=40)

# Footer - Including your name as requested
footer = tk.Label(root, text="Developed by Fathimath Thasleena K V & Team", 
                  font=("Helvetica", 8), fg="#555555", bg="#1e1e1e")
footer.pack(side="bottom", pady=10)

root.mainloop()