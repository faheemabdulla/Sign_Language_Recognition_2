import tkinter as tk
from tkinter import ttk, messagebox
import subprocess
import os
import sys

def launch_project():
    choice = mode_var.get()
    python_executable = sys.executable 
    if choice == "ASL Letters":
        # Launch the dedicated ASL script (Static logic, Fullscreen)
        script_path = os.path.join(os.getcwd(), 'sentence_builder_asl.py')
        if os.path.exists(script_path):
            messagebox.showinfo("Launching", "Starting ASL Detection...")
            subprocess.Popen([python_executable, script_path])
        else:
            messagebox.showerror("Error", "sentence_builder_asl.py not found.")
            
    elif choice == "Malayalam Sign Language":
        # Launch the dedicated Malayalam script (Static logic, Malayalam Font)
        script_path = os.path.join(os.getcwd(), 'sentence_builder_malayalam.py')
        malayalam_model = "malayalam_static_model.h5"
        malayalam_labels = "malayalam_static_label_encoder.pickle"
        
        if os.path.exists(script_path):
            if not os.path.exists(malayalam_model):
                response = messagebox.askyesno("Model Missing", 
                    "Malayalam Static Model not found. Do you want to record data first?")
                if response:
                    collector_script = os.path.join(os.getcwd(), 'collect_data_static.py')
                    if os.path.exists(collector_script):
                        subprocess.Popen([python_executable, collector_script])
                    else:
                        messagebox.showerror("Error", "collect_data_static.py not found.")
                return

            messagebox.showinfo("Launching", "Starting Malayalam Sign Language (Static Mode)...")
            subprocess.Popen([python_executable, script_path, 
                              "--model", malayalam_model, 
                              "--labels", malayalam_labels])
        else:
            messagebox.showerror("Error", "sentence_builder_malayalam.py not found.")
            
    else:
        messagebox.showwarning("In Progress", f"{choice} mode is under development.")

root = tk.Tk()
root.title("SIGNBRIDGE")
root.geometry("1000x700") # Default starting size
root.configure(bg="#0f172a")

# Use a Main Container that fills the whole window and centers its content
main_container = tk.Frame(root, bg="#0f172a")
main_container.place(relx=0.5, rely=0.5, anchor="center", relwidth=1.0, relheight=1.0)

# --- DYNAMIC PLACEMENT USING RELATIVE COORDINATES ---

# Title: Stays at 25% from top
title_label = tk.Label(main_container, text="SIGNBRIDGE", font=("Helvetica", 60, "bold"), 
                       fg="#00FFCC", bg="#0f172a")
title_label.place(relx=0.5, rely=0.25, anchor="center")

# Caption: Stays at 35% from top
caption_label = tk.Label(main_container, text="A Real-Time Sign Language Recognition System", 
                         font=("Helvetica", 16, "italic"), fg="white", bg="#0f172a")
caption_label.place(relx=0.5, rely=0.35, anchor="center")

# Dropdown: Stays at 55% from top
mode_var = tk.StringVar()
dropdown = ttk.Combobox(main_container, textvariable=mode_var, 
                        values=["ASL Letters", "Malayalam Sign Language", "Word Signs"],
                        state="readonly", font=("Helvetica", 18), width=35)
dropdown.place(relx=0.5, rely=0.55, anchor="center")
dropdown.set("Select Recognition Mode")

# Start Button: Stays at 75% from top
start_btn = tk.Button(main_container, text="START SYSTEM", command=launch_project, 
                       font=("Helvetica", 20, "bold"), bg="#00FFCC", fg="#0f172a",
                       padx=40, pady=15, cursor="hand2", borderwidth=0)
start_btn.place(relx=0.5, rely=0.75, anchor="center")

# Footer: Stays at 95% from top
footer = tk.Label(main_container, text="Developed by Fathimath Thasleena K V & Team | LBSCEK", 
                  font=("Helvetica", 10), fg="#475569", bg="#0f172a")
footer.place(relx=0.5, rely=0.95, anchor="center")

root.mainloop()