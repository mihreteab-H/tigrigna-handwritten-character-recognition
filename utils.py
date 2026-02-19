import cv2
import numpy as np

def preprocess_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    blurred = cv2.GaussianBlur(img, (3, 3), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Remove horizontal lines using morphology
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    detected_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    thresh_no_lines = cv2.subtract(thresh, detected_lines)
    # Better kernel to balance strokes
    
    # Increase dilation to connect broken strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    dilated = cv2.dilate(thresh_no_lines, kernel, iterations=1)
    dilated = cv2.erode(dilated, kernel, iterations=1)

    #kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))  # Try (3, 3) or (4, 4)
    #dilated = cv2.dilate(thresh_no_lines, kernel, iterations=2)  # Increase iterations if strokes are faint

    return img, dilated


def segment_characters(thresh_img):
    contours, _ = cv2.findContours(thresh_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        # Use a more flexible range to catch more characters
        if 5 < w < 100 and 10 < h < 80:
            boxes.append((x, y, w, h))

    

   # boxes.sort(key=lambda b: b[1])
    for i, c in enumerate(contours):
     x, y, w, h = cv2.boundingRect(c)
     print(f"Contour {i}: x={x}, y={y}, w={w}, h={h}")


    # Group boxes into lines based on Y proximity
    lines = []
    line_threshold = 40  # You may tweak this based on line spacing
    # Sort boxes top-to-bottom to group into lines
    boxes.sort(key=lambda b: (b[1] // line_threshold, b[0]))
    for box in boxes:
        added = False
        for line in lines:
            if abs(box[1] - np.mean([b[1] for b in line])) < line_threshold:
                line.append(box)
                added = True
                break
        if not added:
            lines.append([box])

    sorted_lines_chars = []
    sorted_lines_boxes = []

    for line in lines:
        line.sort(key=lambda b: b[0])  # sort left-to-right
        line_chars = []
        line_boxes = []
        for x, y, w, h in line:
            char_img = thresh_img[y:y+h, x:x+w]
            char_img = cv2.resize(char_img, (min(64, w), min(64, h)))
            pad_top = (64 - char_img.shape[0]) // 2
            pad_bottom = 64 - char_img.shape[0] - pad_top
            pad_left = (64 - char_img.shape[1]) // 2
            pad_right = 64 - char_img.shape[1] - pad_left
            char_img = np.pad(char_img, ((pad_top, pad_bottom), (pad_left, pad_right)), 'constant', constant_values=0)

            #char_img = cv2.resize(char_img, (64, 64))
            char_img = char_img / 255.0
            line_chars.append(char_img.reshape(64, 64, 1))
            line_boxes.append((x, y, w, h))
        sorted_lines_chars.append(np.array(line_chars))
        sorted_lines_boxes.append(line_boxes)

    return sorted_lines_chars, sorted_lines_boxes


