"""Basic Tkinter GUI for Used Car Price Prediction."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from predict import get_model_metadata, predict_car_price


def build_gui() -> None:
    root = tk.Tk()
    root.title("Used Car Price Predictor")
    root.resizable(False, False)

    # Load learned dropdown options from the saved model metadata
    try:
        metadata = get_model_metadata()
        valid_cats = metadata.get("valid_categories", {})
        active_model = metadata.get("model_name", "Saved Pipeline")
    except FileNotFoundError as exc:
        messagebox.showerror("Model Not Found", str(exc))
        root.destroy()
        return

    car_names = sorted(valid_cats.get("Car_Name", ["swift", "city", "fortuner", "i20"]))
    fuel_types = [v.title() for v in valid_cats.get("Fuel_Type", ["petrol", "diesel", "cng"])]
    seller_types = [v.title() for v in valid_cats.get("Seller_Type", ["dealer", "individual"])]
    transmissions = [v.title() for v in valid_cats.get("Transmission", ["manual", "automatic"])]
    owner_options = ["0", "1", "2", "3"]

    frame = ttk.Frame(root, padding=16)
    frame.grid(row=0, column=0, sticky="nsew")

    ttk.Label(
        frame,
        text="Used Car Price Predictor",
        font=("TkDefaultFont", 13, "bold"),
    ).grid(row=0, column=0, columnspan=2, pady=(0, 4))

    ttk.Label(
        frame,
        text=f"Model: {active_model}",
        foreground="#555555",
    ).grid(row=1, column=0, columnspan=2, pady=(0, 12))

    inputs: dict[str, tk.StringVar] = {}

    def add_entry(row: int, label: str, key: str, default: str) -> None:
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=5)
        var = tk.StringVar(value=default)
        ttk.Entry(frame, textvariable=var, width=26).grid(row=row, column=1, sticky="ew", pady=5)
        inputs[key] = var

    def add_dropdown(
        row: int,
        label: str,
        key: str,
        options: list[str],
        readonly: bool = True,
    ) -> None:
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=5)
        var = tk.StringVar(value=options[0] if options else "")
        state = "readonly" if readonly else "normal"
        box = ttk.Combobox(frame, textvariable=var, values=options, state=state, width=24)
        box.grid(row=row, column=1, sticky="ew", pady=5)
        inputs[key] = var

    # Editable combobox for Car_Name so you can pick from the list OR type an unseen car
    add_dropdown(2, "Car Name:", "Car_Name", car_names, readonly=False)
    add_entry(3, "Year:", "Year", "2018")
    add_entry(4, "Present Price (₹ Lakhs):", "Present_Price", "7.5")
    add_entry(5, "Kms Driven:", "Kms_Driven", "30000")
    add_dropdown(6, "Fuel Type:", "Fuel_Type", fuel_types, readonly=True)
    add_dropdown(7, "Seller Type:", "Seller_Type", seller_types, readonly=True)
    add_dropdown(8, "Transmission:", "Transmission", transmissions, readonly=True)
    add_dropdown(9, "Previous Owners:", "Owner", owner_options, readonly=True)

    result_var = tk.StringVar(value="Predicted Price: —")

    def on_predict(_event: tk.Event | None = None) -> None:
        payload = {key: var.get().strip() for key, var in inputs.items()}
        try:
            predicted_lakhs = predict_car_price(payload)
            predicted_inr = predicted_lakhs * 100_000
            result_var.set(
                f"Predicted Price: ₹{predicted_lakhs:.2f} Lakhs (₹{predicted_inr:,.0f})"
            )
        except Exception as exc:
            messagebox.showerror("Invalid Input", str(exc))

    predict_btn = ttk.Button(frame, text="Predict Price", command=on_predict)
    predict_btn.grid(row=10, column=0, columnspan=2, sticky="ew", pady=(14, 10))

    ttk.Label(
        frame,
        textvariable=result_var,
        font=("TkDefaultFont", 12, "bold"),
        foreground="#1a56db",
    ).grid(row=11, column=0, columnspan=2, pady=(4, 0))

    # Pressing Enter anywhere in the window triggers prediction
    root.bind("<Return>", on_predict)
    root.mainloop()


if __name__ == "__main__":
    build_gui()
