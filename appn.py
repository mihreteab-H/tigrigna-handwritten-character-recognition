import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
import cv2
import numpy as np
import tensorflow as tf

from utils import preprocess_image, segment_characters

# Load model
model = tf.keras.models.load_model('model/tigrigna_dataset_NEW.keras')
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

label_to_unicode = {
    0: 'ሀ',   # Ha
    1: 'ሁ',   # Hu
    2: 'ሂ',   # Hi
    3: 'ሃ',   # Ha (with vowel a)
    4: 'ሄ',   # He
    5: 'ህ',   # H
    6: 'ሆ',   # Ho
    7: 'ለ',   # La
    8: 'ሉ',   # Lu
    9: 'ሊ',   # Li
    10: 'ላ',  # La (with vowel a)
    11: 'ሌ',  # Le
    12: 'ል',  # L
    13: 'ሎ',  # Lo
    14: 'ሐ',  # Hha
    15: 'ሑ',  # Hhu
    16: 'ሒ',  # Hhi
    17: 'ሓ',  # Hha (with vowel a)
    18: 'ሔ',  # Hhe
    19: 'ሕ',  # Hh
    20: 'ሖ',  # Hho
    21: 'መ',  # Ma
    22: 'ሙ',  # Mu
    23: 'ሚ',  # Mi
    24: 'ማ',  # Ma (with vowel a)
    25: 'ሜ',  # Me
    26: 'ም',  # M
    27: 'ሞ',  # Mo
    28: 'ረ',  # Ra
    29: 'ሩ',  # Ru
    30: 'ሪ',  # Ri
    31: 'ራ',  # Ra (with vowel a)
    32: 'ሬ',  # Re
    33: 'ር',  # R
    34: 'ሮ'   # Ro
}

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Tigrigna Handwritten OCR")
        self.root.geometry("800x600")

        self.image_panel = tk.Label(root)
        self.image_panel.pack()

        self.text_output = tk.Text(root, height=10, font=("Arial", 16))
        self.text_output.pack(fill="x")

        self.load_btn = tk.Button(root, text="Load Image", command=self.load_image)
        self.load_btn.pack(pady=10)

    def load_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.png *.jpeg")]
        )
        if not file_path:
            return

        img, thresh = preprocess_image(file_path)
        char_lines, box_lines = segment_characters(thresh)

        final_text = ""
        for line_chars, line_boxes in zip(char_lines, box_lines):
            preds = model.predict(line_chars)
            pred_labels = preds.argmax(axis=1)

            line_text = ""
            for i in range(len(pred_labels)):
                label = pred_labels[i]
                x, y, w, h = line_boxes[i]

                if i > 0:
                    prev_x, _, prev_w, _ = line_boxes[i - 1]
                    gap = x - (prev_x + prev_w)
                    if gap > 20:
                        line_text += " "
                line_text += label_to_unicode.get(label, "?")

            final_text += line_text + "\n"

        self.text_output.delete(1.0, tk.END)
        self.text_output.insert(tk.END, final_text.strip())

        # Show image with boxes
        self.display_boxes(file_path, box_lines)

    def display_boxes(self, image_path, box_lines):
        img = cv2.imread(image_path)
        for i, line in enumerate(box_lines):
            for (x, y, w, h) in line:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(img, f"L{i+1}", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_pil = img_pil.resize((600, 400), Image.ANTIALIAS)
        img_tk = ImageTk.PhotoImage(img_pil)

        self.image_panel.config(image=img_tk)
        self.image_panel.image = img_tk


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()




############################################
'''import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import tensorflow as tf

from utils import preprocess_image, segment_characters

# Load model
model = tf.keras.models.load_model('model/tigrigna_model_7chars_FIXED2n.keras')
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

label_to_unicode = {
    0: 'ሀ', 1: 'ሁ', 2: 'ሂ', 3: 'ሃ', 4: 'ሄ', 5: 'ህ', 6: 'ሆ',
}

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Tigrigna Handwritten OCR")
        self.root.geometry("800x600")

        self.image_panel = tk.Label(root)
        self.image_panel.pack()

        self.text_output = tk.Text(root, height=10, font=("Arial", 16))
        self.text_output.pack(fill="x")

        self.btn_frame = tk.Frame(root)
        self.btn_frame.pack(pady=10)

        self.load_btn = tk.Button(self.btn_frame, text="Load Image", command=self.load_image)
        self.load_btn.pack(side="left", padx=10)

        self.run_ocr_btn = tk.Button(self.btn_frame, text="Run OCR", command=self.run_ocr, state="disabled")
        self.run_ocr_btn.pack(side="left", padx=10)

        self.save_btn = tk.Button(self.btn_frame, text="Save Text", command=self.save_text, state="disabled")
        self.save_btn.pack(side="left", padx=10)

        self.image_path = None
        self.box_lines = None
        self.char_lines = None
        self.ocr_text = ""

    def load_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.png *.jpeg")]
        )
        if not file_path:
            return

        self.image_path = file_path
        img, thresh = preprocess_image(file_path)
        self.char_lines, self.box_lines = segment_characters(thresh)

        self.display_boxes(file_path, self.box_lines)
        self.run_ocr_btn.config(state="normal")
        self.save_btn.config(state="disabled")
        self.text_output.delete(1.0, tk.END)

    def run_ocr(self):
        if not self.char_lines:
            messagebox.showerror("Error", "No image loaded or segmentation failed.")
            return

        final_text = ""
        for line_chars, line_boxes in zip(self.char_lines, self.box_lines):
            preds = model.predict(line_chars)
            pred_labels = preds.argmax(axis=1)

            line_text = ""
            for i in range(len(pred_labels)):
                label = pred_labels[i]
                x, y, w, h = line_boxes[i]

                if i > 0:
                    prev_x, _, prev_w, _ = line_boxes[i - 1]
                    gap = x - (prev_x + prev_w)
                    if gap > 20:
                        line_text += " "
                line_text += label_to_unicode.get(label, "?")

            final_text += line_text + "\n"

        self.ocr_text = final_text.strip()
        self.text_output.delete(1.0, tk.END)
        self.text_output.insert(tk.END, self.ocr_text)
        self.save_btn.config(state="normal")

    def save_text(self):
        if not self.ocr_text:
            messagebox.showinfo("Info", "No text to save.")
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt")],
            title="Save OCR Text"
        )
        if file_path:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(self.ocr_text)
            messagebox.showinfo("Success", "Text saved successfully!")

    def display_boxes(self, image_path, box_lines):
        img = cv2.imread(image_path)
        for i, line in enumerate(box_lines):
            for (x, y, w, h) in line:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(img, f"L{i+1}", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_pil = img_pil.resize((600, 400), Image.ANTIALIAS)
        img_tk = ImageTk.PhotoImage(img_pil)

        self.image_panel.config(image=img_tk)
        self.image_panel.image = img_tk


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()'''


################################
'''import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
import cv2
import numpy as np
import tensorflow as tf

from utils import preprocess_image, segment_characters

# Load model
model = tf.keras.models.load_model('model/tigrigna_dataset_NEW.keras')
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

label_to_unicode = {
    0: 'ሀ',   # Ha
    1: 'ሁ',   # Hu
    2: 'ሂ',   # Hi
    3: 'ሃ',   # Ha (with vowel a)
    4: 'ሄ',   # He
    5: 'ህ',   # H
    6: 'ሆ',   # Ho
    7: 'ለ',   # La
    8: 'ሉ',   # Lu
    9: 'ሊ',   # Li
    10: 'ላ',  # La (with vowel a)
    11: 'ሌ',  # Le
    12: 'ል',  # L
    13: 'ሎ',  # Lo
    14: 'ሐ',  # Hha
    15: 'ሑ',  # Hhu
    16: 'ሒ',  # Hhi
    17: 'ሓ',  # Hha (with vowel a)
    18: 'ሔ',  # Hhe
    19: 'ሕ',  # Hh
    20: 'ሖ',  # Hho
    21: 'መ',  # Ma
    22: 'ሙ',  # Mu
    23: 'ሚ',  # Mi
    24: 'ማ',  # Ma (with vowel a)
    25: 'ሜ',  # Me
    26: 'ም',  # M
    27: 'ሞ',  # Mo
    28: 'ረ',  # Ra
    29: 'ሩ',  # Ru
    30: 'ሪ',  # Ri
    31: 'ራ',  # Ra (with vowel a)
    32: 'ሬ',  # Re
    33: 'ር',  # R
    34: 'ሮ'   # Ro
}

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Tigrigna Handwritten OCR")
        self.root.geometry("800x600")

        self.image_panel = tk.Label(root)
        self.image_panel.pack()

        self.text_output = tk.Text(root, height=10, font=("Arial", 16))
        self.text_output.pack(fill="x")

        self.load_btn = tk.Button(root, text="Load Image", command=self.load_image)
        self.load_btn.pack(pady=10)

    def load_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.png *.jpeg")]
        )
        if not file_path:
            return

        img, thresh = preprocess_image(file_path)
        char_lines, box_lines = segment_characters(thresh)

        final_text = ""
        for line_chars, line_boxes in zip(char_lines, box_lines):
            preds = model.predict(line_chars)
            pred_labels = preds.argmax(axis=1)

            line_text = ""
            for i in range(len(pred_labels)):
                label = pred_labels[i]
                x, y, w, h = line_boxes[i]

                if i > 0:
                    prev_x, _, prev_w, _ = line_boxes[i - 1]
                    gap = x - (prev_x + prev_w)
                    if gap > 20:
                        line_text += " "
                line_text += label_to_unicode.get(label, "?")

            final_text += line_text + "\n"

        self.text_output.delete(1.0, tk.END)
        self.text_output.insert(tk.END, final_text.strip())

        # Show image with boxes
        self.display_boxes(file_path, box_lines)

    def display_boxes(self, image_path, box_lines):
        img = cv2.imread(image_path)
        for i, line in enumerate(box_lines):
            for (x, y, w, h) in line:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(img, f"L{i+1}", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_pil = img_pil.resize((600, 400), Image.ANTIALIAS)
        img_tk = ImageTk.PhotoImage(img_pil)

        self.image_panel.config(image=img_tk)
        self.image_panel.image = img_tk


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
    '''
