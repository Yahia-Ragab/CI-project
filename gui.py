import tkinter as tk
from tkinter import messagebox
import pandas as pd

from ica import predict_single


# ---------------- FEATURE LABELS ---------------- #
FEATURE_MAP = {
    "Age (years)": "age",
    "Account Balance": "balance",
    "Last Contact Day": "day",
    "Call Duration (sec)": "duration",
    "Campaign Contacts": "campaign",
    "Days Since Last Contact (pdays)": "pdays",
    "Previous Contacts": "previous"
}

# Example data shown in GUI
EXAMPLE_DATA = {
    "Age (years)": "40",
    "Account Balance": "2000",
    "Last Contact Day": "10",
    "Call Duration (sec)": "250",
    "Campaign Contacts": "2",
    "Days Since Last Contact (pdays)": "999",
    "Previous Contacts": "0"
}


# ---------------- PREDICT FUNCTION ---------------- #
def predict():
    try:
        values = []

        for label, feature in FEATURE_MAP.items():
            value = float(entries[label].get())
            values.append(value)

        input_data = pd.DataFrame([values], columns=list(FEATURE_MAP.values()))

        prediction = predict_single(input_data)

        result_label.config(
            text=f"Predicted Output: {prediction[0]}",
            fg="green"
        )

    except ValueError:
        messagebox.showerror(
            "Input Error",
            "Please enter valid numeric values only.\nExample: 40, 2000, 10..."
        )
    except Exception as e:
        messagebox.showerror("Error", str(e))


# ---------------- GUI SETUP ---------------- #
root = tk.Tk()
root.title("ICA Prediction System")
root.geometry("520x550")
root.resizable(False, False)


# Title
title = tk.Label(
    root,
    text="Immune Clonal Algorithm Prediction",
    font=("Arial", 16, "bold")
)
title.pack(pady=10)


# Instructions
info = tk.Label(
    root,
    text="Enter values below (example values are pre-filled as hints)",
    font=("Arial", 10),
    fg="gray"
)
info.pack(pady=5)


entries = {}

# ---------------- INPUT FIELDS ---------------- #
for label in FEATURE_MAP.keys():
    frame = tk.Frame(root)
    frame.pack(pady=4)

    tk.Label(frame, text=label, width=28, anchor="w").pack(side=tk.LEFT)

    entry = tk.Entry(frame, width=20)
    entry.pack(side=tk.RIGHT)

    # insert example values as placeholder
    entry.insert(0, EXAMPLE_DATA[label])

    entries[label] = entry


# ---------------- BUTTON ---------------- #
predict_btn = tk.Button(
    root,
    text="Predict",
    command=predict,
    bg="blue",
    fg="white",
    width=25,
    font=("Arial", 11, "bold")
)
predict_btn.pack(pady=20)


# ---------------- RESULT ---------------- #
result_label = tk.Label(
    root,
    text="",
    font=("Arial", 12, "bold")
)
result_label.pack(pady=10)


# ---------------- EXAMPLE BOX ---------------- #
example_text = """
Example Input:
Age: 40 | Balance: 2000 | Day: 10
Duration: 250 | Campaign: 2
Pdays: 999 | Previous: 0
"""

example_label = tk.Label(
    root,
    text=example_text,
    fg="gray",
    font=("Arial", 9)
)
example_label.pack(pady=10)


root.mainloop()