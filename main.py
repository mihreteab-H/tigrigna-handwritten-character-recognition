import tensorflow as tf
import matplotlib.pyplot as plt
import cv2
from utils import preprocess_image, segment_characters


def predict_text_by_line(image_path, model, label_to_unicode):
    _, thresh = preprocess_image(image_path)
    char_lines, box_lines = segment_characters(thresh)

    result_lines = []
    space_threshold = 20  # Tune this based on spacing

    for line_chars, line_boxes in zip(char_lines, box_lines):
        preds = model.predict(line_chars, verbose=0)
        pred_labels = preds.argmax(axis=1)

        line_text = ""
        for i, label in enumerate(pred_labels):
            if i > 0:
                prev_x, _, prev_w, _ = line_boxes[i - 1]
                curr_x, _, _, _ = line_boxes[i]
                gap = curr_x - (prev_x + prev_w)
                if gap > space_threshold:
                    line_text += " "

            line_text += label_to_unicode.get(label, '?')

        result_lines.append(line_text)

    return "\n".join(result_lines), box_lines


def show_detected_boxes(image_path, box_lines):
    img = cv2.imread(image_path)
    for i, line in enumerate(box_lines):
        for (x, y, w, h) in line:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(img, f'L{i+1}', (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title("Character Detection by Line")
    plt.show()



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

model = tf.keras.models.load_model('model/tigrigna_dataset_NEW.keras')
text, boxes = predict_text_by_line("sample-images/image4.jpg", model, label_to_unicode)
print("📝 Final Predicted Text:\n", text)
show_detected_boxes("images/image4.jpg", boxes)
