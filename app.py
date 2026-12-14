
from pathlib import Path
from tkinter import filedialog, messagebox
from turtle import reset

import customtkinter as ctk
import cv2
from PIL import Image, ImageTk

from restorer_engine import (
    load_image,
    save_image,
    add_gaussian_noise,
    add_salt_pepper_noise,
    apply_filter,
    calculate_mse,
    calculate_psnr,
)

from performance_evaluation import evaluate_filters, save_results_csv


ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

BG = "#E9EEF5"
PANEL = "#FFFFFF"
TEXT = "#1D2939"
ACCENT = "#285A8E"


class ImageRestorationApp(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("Image Restoration System")
        self.geometry("1200x760")
        self.minsize(950, 650)
        self.configure(fg_color=BG)

        # Image data
        self.original_img = None
        self.noisy_img = None
        self.restored_img = None
        self.current_input_path = None

        # Keep permanent references to displayed images
        self.preview_images = [None, None, None]

        # Variables
        self.noise_var = ctk.StringVar(value="Gaussian Noise")
        self.filter_var = ctk.StringVar(value="Median Filter")
        self.kernel_var = ctk.StringVar(value="3")

        self._build_ui()

    # =========================
    # Build User Interface
    # =========================
    def _build_ui(self):

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Header
        header = ctk.CTkFrame(
            self,
            fg_color=PANEL,
            corner_radius=12
        )
        header.grid(
            row=0,
            column=0,
            padx=15,
            pady=12,
            sticky="ew"
        )

        ctk.CTkLabel(
            header,
            text="IMAGE RESTORATION SYSTEM",
            font=("Arial", 23, "bold"),
            text_color=ACCENT
        ).pack(side="left", padx=20, pady=15)

        ctk.CTkButton(
            header,
            text="Open Image",
            command=self.open_image,
            width=120
        ).pack(side="right", padx=15, pady=12)

        # Main workspace
        main = ctk.CTkFrame(
            self,
            fg_color=BG
        )
        main.grid(
            row=1,
            column=0,
            padx=15,
            pady=5,
            sticky="nsew"
        )

        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(0, weight=1)

        # Image area
        images_frame = ctk.CTkFrame(
            main,
            fg_color=PANEL,
            corner_radius=12
        )
        images_frame.grid(
            row=0,
            column=0,
            padx=(0, 10),
            sticky="nsew"
        )

        images_frame.grid_columnconfigure(
            (0, 1, 2),
            weight=1
        )
        images_frame.grid_rowconfigure(1, weight=1)

        titles = [
            "Original Image",
            "Noisy Image",
            "Restored Image"
        ]

        self.image_labels = []

        for i, title in enumerate(titles):

            ctk.CTkLabel(
                images_frame,
                text=title,
                font=("Arial", 15, "bold"),
                text_color=TEXT
            ).grid(
                row=0,
                column=i,
                pady=15
            )

            label = ctk.CTkLabel(
                images_frame,
                text="No Image",
                fg_color="#E8EDF3",
                corner_radius=8
            )

            label.grid(
                row=1,
                column=i,
                padx=8,
                pady=10,
                sticky="nsew"
            )

            self.image_labels.append(label)

        # Control panel
        controls = ctk.CTkFrame(
            main,
            width=250,
            fg_color=PANEL,
            corner_radius=12
        )
        controls.grid(
            row=0,
            column=1,
            sticky="ns"
        )
        controls.grid_propagate(False)

        ctk.CTkLabel(
            controls,
            text="Processing Controls",
            font=("Arial", 17, "bold"),
            text_color=ACCENT
        ).pack(pady=(20, 15))

        # Noise type
        ctk.CTkLabel(
            controls,
            text="Noise Type",
            font=("Arial", 13, "bold")
        ).pack(anchor="w", padx=15)

        ctk.CTkOptionMenu(
            controls,
            variable=self.noise_var,
            values=[
                "Gaussian Noise",
                "Salt & Pepper Noise"
            ],
            width=210
        ).pack(padx=15, pady=8)

        ctk.CTkButton(
            controls,
            text="Add Noise",
            command=self.add_noise,
            width=210
        ).pack(padx=15, pady=8)

        # Filter selection
        ctk.CTkLabel(
            controls,
            text="Filter",
            font=("Arial", 13, "bold")
        ).pack(
            anchor="w",
            padx=15,
            pady=(15, 0)
        )

        ctk.CTkOptionMenu(
            controls,
            variable=self.filter_var,
            values=[
                "Mean Filter",
                "Median Filter",
                "Gaussian Filter",
                "Histogram Equalization"
            ],
            width=210
        ).pack(padx=15, pady=8)

        # Kernel size
        ctk.CTkLabel(
            controls,
            text="Kernel Size",
            font=("Arial", 13, "bold")
        ).pack(
            anchor="w",
            padx=15,
            pady=(15, 0)
        )

        ctk.CTkOptionMenu(
            controls,
            variable=self.kernel_var,
            values=["3", "5", "7"],
            width=210
        ).pack(padx=15, pady=8)

        # Apply filter
        ctk.CTkButton(
            controls,
            text="Apply Filter",
            command=self.apply_processing,
            width=210,
            height=38,
            fg_color=ACCENT
        ).pack(
            padx=15,
            pady=(20, 8)
        )

        # Performance Evaluation (Person 7)
        ctk.CTkButton(
            controls,
            text="Performance Evaluation",
            command=self.performance_evaluation,
            width=210,
            fg_color="#367A57"
        ).pack(padx=15, pady=8)

        # Save button
        ctk.CTkButton(
            controls,
            text="Save Result",
            command=self.save_result,
            width=210
        ).pack(padx=15, pady=8)

        # Reset button
        ctk.CTkButton(
            controls,
            text="Reset",
            command=self.reset,
            width=210,
            fg_color="#64748B"
        ).pack(padx=15, pady=8)

        # Metrics section
        metrics = ctk.CTkFrame(
            self,
            fg_color=PANEL,
            corner_radius=12
        )
        metrics.grid(
            row=2,
            column=0,
            padx=15,
            pady=12,
            sticky="ew"
        )

        self.mse_label = ctk.CTkLabel(
            metrics,
            text="MSE: --",
            font=("Arial", 15, "bold"),
            text_color=TEXT
        )
        self.mse_label.pack(
            side="left",
            padx=30,
            pady=15
        )

        self.psnr_label = ctk.CTkLabel(
            metrics,
            text="PSNR: --",
            font=("Arial", 15, "bold"),
            text_color=TEXT
        )
        self.psnr_label.pack(
            side="left",
            padx=30,
            pady=15
        )

        self.status_label = ctk.CTkLabel(
            metrics,
            text="Ready",
            text_color=ACCENT
        )
        self.status_label.pack(
            side="right",
            padx=25
        )

    # =========================
    # Open Image
    # =========================
    def open_image(self):

        Path("input_images").mkdir(exist_ok=True)

        path = filedialog.askopenfilename(
            initialdir="input_images",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.bmp *.webp")
            ]
        )

        if not path:
            return

        try:
            image = load_image(path)

            if image is None:
                raise ValueError("Could not load this image.")

            self.original_img = image
            self.noisy_img = None
            self.restored_img = None
            self.current_input_path = path

            self.update_images()
            self.update_metrics()

            self.status_label.configure(
                text=f"Loaded: {Path(path).name}"
            )

        except Exception as error:
            messagebox.showerror("Error", str(error))

    # =========================
    # Add Noise
    # =========================
    def add_noise(self):

        if self.original_img is None:
            messagebox.showwarning(
                "Warning",
                "Open an image first."
            )
            return

        try:
            if self.noise_var.get() == "Gaussian Noise":

                self.noisy_img = add_gaussian_noise(
                    self.original_img,
                    mean=0,
                    sigma=25
                )

            else:
                self.noisy_img = add_salt_pepper_noise(
                    self.original_img,
                    amount=0.04
                )

            self.restored_img = None

            self.update_images()
            self.update_metrics()

            self.status_label.configure(text="Noise added")

        except Exception as error:
            messagebox.showerror("Noise Error", str(error))

    # =========================
    # Apply Filter
    # =========================
    def apply_processing(self):

        if self.original_img is None:
            messagebox.showwarning(
                "Warning",
                "Open an image first."
            )
            return

        if self.noisy_img is None:
            messagebox.showwarning(
                "Warning",
                "Click Add Noise before applying a filter."
            )
            return

        try:
            kernel_size = int(self.kernel_var.get())
            filter_name = self.filter_var.get()

            self.restored_img = apply_filter(
                self.noisy_img,
                filter_name,
                kernel_size
            )

            self.update_images()
            self.update_metrics()

            self.status_label.configure(
                text=f"Applied: {filter_name}"
            )

        except Exception as error:
            messagebox.showerror(
                "Processing Error",
                str(error)
            )

    # =========================
    # Performance Evaluation (Person 7)
    # =========================
    def performance_evaluation(self):

        if self.original_img is None:
            messagebox.showwarning(
                "Warning",
                "Open an image first."
            )
            return

        if self.noisy_img is None:
            messagebox.showwarning(
                "Warning",
                "Click Add Noise before running Performance Evaluation."
            )
            return

        try:
            results = evaluate_filters(
                self.original_img,
                self.noisy_img,
                kernel_size=int(self.kernel_var.get())
            )
            csv_path = save_results_csv(results)

            evaluation_window = ctk.CTkToplevel(self)
            evaluation_window.title("Performance Evaluation - Person 7")
            evaluation_window.geometry("760x430")
            evaluation_window.transient(self)

            ctk.CTkLabel(
                evaluation_window,
                text="PERFORMANCE EVALUATION",
                font=("Arial", 21, "bold"),
                text_color=ACCENT
            ).pack(pady=(18, 8))

            ctk.CTkLabel(
                evaluation_window,
                text="Comparison of Mean, Median and Gaussian filters",
                font=("Arial", 13)
            ).pack(pady=(0, 12))

            table = ctk.CTkFrame(evaluation_window, fg_color=PANEL)
            table.pack(fill="x", padx=20, pady=8)

            headers = ["Filter", "MSE", "PSNR (dB)", "SSIM"]
            for column, heading in enumerate(headers):
                ctk.CTkLabel(
                    table,
                    text=heading,
                    font=("Arial", 13, "bold"),
                    width=155
                ).grid(row=0, column=column, padx=5, pady=12)

            for row, result in enumerate(results, start=1):
                values = [
                    result["filter"],
                    f'{result["mse"]:.4f}',
                    "Infinity" if result["psnr"] == float("inf") else f'{result["psnr"]:.4f}',
                    f'{result["ssim"]:.6f}'
                ]
                for column, value in enumerate(values):
                    ctk.CTkLabel(
                        table,
                        text=value,
                        font=("Arial", 12),
                        width=155
                    ).grid(row=row, column=column, padx=5, pady=10)

            best = max(results, key=lambda item: item["ssim"])
            ctk.CTkLabel(
                evaluation_window,
                text=f'Highest SSIM: {best["filter"]} ({best["ssim"]:.6f})',
                font=("Arial", 13, "bold"),
                text_color=ACCENT
            ).pack(pady=12)

            ctk.CTkLabel(
                evaluation_window,
                text=f"Results table saved to: {csv_path}",
                font=("Arial", 11)
            ).pack(pady=4)

            ctk.CTkLabel(
                evaluation_window,
                text="Reference image: Original | Test images: filtered noisy image",
                font=("Arial", 11)
            ).pack(pady=4)

            ctk.CTkButton(
                evaluation_window,
                text="Close",
                command=evaluation_window.destroy,
                width=120
            ).pack(pady=12)

            self.status_label.configure(
                text="Performance evaluation completed"
            )

        except Exception as error:
            messagebox.showerror(
                "Evaluation Error",
                str(error)
            )

    # =========================
    # Update Image Previews
    # =========================
    def update_images(self):

        images = [
            self.original_img,
            self.noisy_img,
            self.restored_img
        ]

        for index, (label, img) in enumerate(
            zip(self.image_labels, images)
        ):

            if img is None:
                label.configure(
                    image="",
                    text="Not Available"
                )

                label.image = None
                self.preview_images[index] = None
                continue

            # Convert BGR to RGB
            rgb = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )

            pil_img = Image.fromarray(rgb)

            pil_img.thumbnail(
                (270, 430),
                Image.Resampling.LANCZOS
            )

            # Create image using the main Tk window
            photo = ImageTk.PhotoImage(
                pil_img,
                master=self
            )

            # Keep a permanent reference
            self.preview_images[index] = photo
            label.image = photo

            label.configure(
                image=photo,
                text=""
            )

    # =========================
    # Calculate Metrics
    # =========================
    def update_metrics(self):

        if (
            self.original_img is None
            or self.restored_img is None
        ):
            self.mse_label.configure(text="MSE: --")
            self.psnr_label.configure(text="PSNR: --")
            return

        mse = calculate_mse(
            self.original_img,
            self.restored_img
        )

        psnr = calculate_psnr(
            self.original_img,
            self.restored_img
        )

        self.mse_label.configure(
            text=f"MSE: {mse:.2f}"
        )

        if psnr == float("inf"):
            self.psnr_label.configure(
                text="PSNR: Infinity"
            )
        else:
            self.psnr_label.configure(
                text=f"PSNR: {psnr:.2f} dB"
            )

    # =========================
    # Save Restored Image
    # =========================
    def save_result(self):

        if self.restored_img is None:
            messagebox.showwarning(
                "Warning",
                "No restored image to save."
            )
            return

        Path("output_images").mkdir(exist_ok=True)

        default_name = "restored_output.png"

        if self.current_input_path:
            default_name = (
                f"restored_{Path(self.current_input_path).stem}.png"
            )

        path = filedialog.asksaveasfilename(
            initialdir="output_images",
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[
                ("PNG Image", "*.png"),
                ("JPEG Image", "*.jpg")
            ]
        )

        if not path:
            return

        try:
            save_image(
                self.restored_img,
                path
            )

            self.status_label.configure(
                text=f"Saved: {Path(path).name}"
            )

            messagebox.showinfo(
                "Saved",
                "Image saved successfully."
            )

        except Exception as error:
            messagebox.showerror(
                "Save Error",
                str(error)
            )

    # =========================
    # Reset
    # =========================
    def reset(self):
        self.original_img = None
        self.noisy_img = None
        self.restored_img = None
        self.current_input_path = None

        self.update_images()
        self.update_metrics()

        self.status_label.configure(
            text="Ready - Open a new image"
        )



# =========================
# Run Application
# =========================
if __name__ == "__main__":

    app = ImageRestorationApp()
    app.mainloop()
