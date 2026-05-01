import cv2
import numpy as np


def threshold_image():
    img_path = 'images/variant-10.jpg'  
    img = cv2.imread(img_path)

    if img is None:
        print(f"Ошибка: нет изображения {img_path}")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresholded = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

    cv2.imshow('Original', img)
    cv2.imshow('Thresholded (150)', thresholded)
    print("Нажмите любую клавишу для продолжения...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def track_marker_and_flip():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Ошибка: не удалось открыть камеру")
        return

    FRAME_WIDTH = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    FRAME_HEIGHT = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    SQUARE_SIZE = 150
    CENTER_X = FRAME_WIDTH // 2
    CENTER_Y = FRAME_HEIGHT // 2
    
    left_bound = CENTER_X - SQUARE_SIZE // 2
    right_bound = CENTER_X + SQUARE_SIZE // 2
    top_bound = CENTER_Y - SQUARE_SIZE // 2
    bottom_bound = CENTER_Y + SQUARE_SIZE // 2

    flipped = False
    marker_was_in_center = False

    print("\n=== Отслеживание метки ===")
    print("ESC - выход, 'r' - сбросить переворот")
    print("Кадр переворачивается, когда метка попадает в центр квадрата 150x150\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if flipped:
            frame = cv2.flip(frame, -1)

        display = frame.copy()
        
        
        cv2.rectangle(display, (left_bound, top_bound), 
                     (right_bound, bottom_bound), (0, 255, 0), 2)
        cv2.putText(display, "Center 150x150", (left_bound, top_bound - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, 1, 100,
                                   param1=50, param2=30, minRadius=20, maxRadius=200)
        
        marker_detected = False
        marker_center = None

        if circles is not None:
            circles = np.round(circles[0, :]).astype(int)
            
            for (x, y, r) in circles:
               
                mask = np.zeros(gray.shape, dtype=np.uint8)
                cv2.circle(mask, (x, y), r, 255, -1)
                roi = cv2.bitwise_and(gray, gray, mask=mask)
                
                
                roi_values = roi[roi > 0]
                if len(roi_values) > 0 and np.std(roi_values) > 40:
                    marker_detected = True
                    marker_center = (x, y)
                    
                    cv2.circle(display, (x, y), r, (255, 0, 0), 2)
                    cv2.circle(display, (x, y), 5, (0, 0, 255), -1)
                    cv2.putText(display, "Marker", (x - 30, y - r - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                    break

      
        if marker_detected and marker_center:
            x, y = marker_center
            in_center = (left_bound <= x <= right_bound) and (top_bound <= y <= bottom_bound)
            
            if in_center and not marker_was_in_center:
                flipped = not flipped
                print(f"Метка в центре! Переворот: {'ВКЛ' if flipped else 'ВЫКЛ'}")
            
            marker_was_in_center = in_center
            
            if in_center:
                cv2.putText(display, "IN CENTER!", (x - 50, y - 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        
        flip_text = f"FLIP: {'ON' if flipped else 'OFF'}"
        cv2.putText(display, flip_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255) if flipped else (0, 255, 0), 2)

        cv2.imshow('Marker Tracking', display)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key == ord('r'):
            flipped = False
            print("Переворот сброшен")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print("=" * 50)
    print("1. Пороговая фильтрация изображения")
    print("2. Отслеживание метки с камеры")
    print("=" * 50)
    
   
    threshold_image()
    
   
    track_marker_and_flip()