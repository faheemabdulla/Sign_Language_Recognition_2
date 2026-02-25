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
            
    elif choice == "Word Signs":
        script_path = os.path.join(os.getcwd(), 'sentence_builder.py')
        word_model = "word_model.h5"
        data_path = os.path.join(os.getcwd(), 'Word_Data')
        
        if os.path.exists(script_path):
            if not os.path.exists(word_model):
                if not os.path.exists(data_path) or len(os.listdir(data_path)) == 0:
                    response = messagebox.askyesno("Data Missing", 
                        "Word Data not found. Do you want to record data first?")
                    if response:
                        collector_script = os.path.join(os.getcwd(), 'collect_data_word.py')
                        if os.path.exists(collector_script):
                            subprocess.Popen([python_executable, collector_script])
                        else:
                            messagebox.showerror("Error", "collect_data_word.py not found.")
                else:
                    response = messagebox.askyesno("Model Missing", 
                        "Data found but Word Model not compiled. Do you want to train the model now?")
                    if response:
                        trainer_script = os.path.join(os.getcwd(), 'train_model_word.py')
                        if os.path.exists(trainer_script):
                            subprocess.Popen([python_executable, trainer_script])
                            messagebox.showinfo("Training Started", "Model training has started in the background. Check your terminal for progress.")
                        else:
                            messagebox.showerror("Error", "train_model_word.py not found.")
                return

            messagebox.showinfo("Launching", "Starting Word Sign Recognition...")
            subprocess.Popen([python_executable, script_path])
        else:
            messagebox.showerror("Error", "sentence_builder.py not found.")
            
    else:
        messagebox.showwarning("In Progress", f"{choice} mode is under development.")

# --- UI SETUP ---
# --- UI SETUP ---
root = tk.Tk()
root.title("SIGNBRIDGE - Real Time Sign Language Recognition")
root.geometry("1100x600")
root.configure(bg="#0f172a") # Deep Slate Blue background
root.resizable(False, False)

# Main Container
main_frame = tk.Frame(root, bg="#0f172a")
main_frame.pack(fill="both", expand=True)

# --- 1. Left Panel (Branding) ---
left_panel = tk.Frame(main_frame, bg="#0f172a", width=550)
left_panel.pack(side="left", fill="y", expand=False)
left_panel.pack_propagate(False)

# Inner container for text placement
left_inner = tk.Frame(left_panel, bg="#0f172a")
left_inner.place(relx=0.15, rely=0.5, anchor="w")

title_label = tk.Label(left_inner, text="SIGN BRIDGE", font=("Segoe UI", 56, "bold"), 
                       fg="#00FFCC", bg="#0f172a", justify="left")
title_label.pack(anchor="w")

caption_label = tk.Label(left_inner, text="A Real-Time sign Language Recognition System", 
                         font=("Segoe UI Light", 16), fg="#94a3b8", bg="#0f172a", justify="left")
caption_label.pack(anchor="w", pady=(10, 0))


# --- 2. Right Panel (Interaction Area) ---
right_panel = tk.Frame(main_frame, bg="#0f172a") # Same background as root
right_panel.pack(side="right", fill="both", expand=True)

# The Dedicated Interaction Card (Lighter Navy)
interaction_card = tk.Frame(right_panel, bg="#1e293b", padx=50, pady=60, 
                            highlightthickness=1, highlightbackground="#334155")
interaction_card.place(relx=0.5, rely=0.5, anchor="center")

# Option Styling
style = ttk.Style()
style.theme_use('clam')
style.configure("TCombobox", fieldbackground="#0f172a", background="#334155", 
                foreground="#000000", font=("Segoe UI", 16), padding=8, 
                borderwidth=0, arrowcolor="#00FFCC")

options = ["ASL Letters", "Malayalam Sign Language", "Word Signs"]
mode_var = tk.StringVar()
dropdown = ttk.Combobox(interaction_card, textvariable=mode_var, values=options, 
                        state="readonly", font=("Segoe UI", 16), style="TCombobox", width=22)
dropdown.pack(pady=(0, 40), ipady=5)
dropdown.set("Select Mode")

# Launch Button
launch_btn = tk.Button(interaction_card, text="START CAPTURE", command=launch_project, 
                       font=("Segoe UI", 16, "bold"), bg="#00FFCC", fg="#0f172a",
                       activebackground="#34d399", activeforeground="#0f172a",
                       cursor="hand2", padx=40, pady=15, borderwidth=0, relief="flat")
launch_btn.pack(fill="x")

# Button Hover Effect
def on_enter(e):
    launch_btn['background'] = '#34d399'
def on_leave(e):
    launch_btn['background'] = '#00FFCC'

launch_btn.bind("<Enter>", on_enter)
launch_btn.bind("<Leave>", on_leave)

# Footer properly tucked bottom right
footer = tk.Label(root, text="Developed by Project Team | LBSCEK", 
                  font=("Segoe UI", 10), fg="#64748b", bg="#0f172a")
footer.place(relx=0.98, rely=0.97, anchor="se")

root.mainloop()