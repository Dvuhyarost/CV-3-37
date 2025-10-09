import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
import time
from pose_detection import (
    create_custom_connections, 
    create_green_drawing_spec,
    draw_custom_pose_landmarks,
    calculate_face_center_point,
    calculate_shoulders_center
)


# Конфигурация по умолчанию
DEFAULT_CONFIG = {
    'pose_model_complexity': 1,
    'pose_min_detection_confidence': 0.5,
    'pose_min_tracking_confidence': 0.5,
    'hands_max_num_hands': 2,
    'hands_model_complexity': 1,
    'hands_min_detection_confidence': 0.5,
    'hands_min_tracking_confidence': 0.5,
    'fist_threshold': 0.05,
    'thumb_raised_threshold': 0.05
}


class VideoPoseDetectionError(Exception):
    """Кастомное исключение для модуля детекции"""
    pass


def validate_detection_config(config):
    """Валидация параметров детекции"""
    if not config:
        return DEFAULT_CONFIG
    
    validated_config = DEFAULT_CONFIG.copy()
    
    # Валидация параметров Pose
    if 'pose_model_complexity' in config:
        if config['pose_model_complexity'] not in [0, 1, 2]:
            raise ValueError("pose_model_complexity must be 0, 1, or 2")
        validated_config['pose_model_complexity'] = config['pose_model_complexity']
    
    if 'pose_min_detection_confidence' in config:
        confidence = config['pose_min_detection_confidence']
        if not 0 <= confidence <= 1:
            raise ValueError("pose_min_detection_confidence must be between 0 and 1")
        validated_config['pose_min_detection_confidence'] = confidence
    
    # Валидация параметров Hands
    if 'hands_max_num_hands' in config:
        max_hands = config['hands_max_num_hands']
        if not 1 <= max_hands <= 10:
            raise ValueError("hands_max_num_hands must be between 1 and 10")
        validated_config['hands_max_num_hands'] = max_hands
    
    return validated_config


def initialize_video_pose_detector(config=None):
    """
    Initialize MediaPipe Pose and Hands detectors for video processing.
    
    Args:
        config (dict): Конфигурационные параметры
        
    Returns:
        tuple: (pose_detector, hands_detector, mp_drawing, mp_pose, mp_hands, config)
        
    Raises:
        VideoPoseDetectionError: Если инициализация не удалась
    """
    try:
        validated_config = validate_detection_config(config)
        
        mp_pose = mp.solutions.pose
        mp_hands = mp.solutions.hands
        mp_drawing = mp.solutions.drawing_utils

        # Pose detector с параметрами
        pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=validated_config['pose_model_complexity'],
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=validated_config['pose_min_detection_confidence'],
            min_tracking_confidence=validated_config['pose_min_tracking_confidence']
        )

        # Hands detector с параметрами
        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=validated_config['hands_max_num_hands'],
            model_complexity=validated_config['hands_model_complexity'],
            min_detection_confidence=validated_config['hands_min_detection_confidence'],
            min_tracking_confidence=validated_config['hands_min_tracking_confidence']
        )

        return pose, hands, mp_drawing, mp_pose, mp_hands, validated_config
        
    except Exception as e:
        raise VideoPoseDetectionError(f"Failed to initialize pose detectors: {e}")


def validate_image_input(image):
    """Валидация входного изображения"""
    if image is None:
        raise ValueError("Input image cannot be None")
    
    if not isinstance(image, np.ndarray):
        raise TypeError("Input image must be a numpy array")
    
    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("Input image must be a 3-channel BGR image")
    
    return True


def detect_pose_landmarks_video(pose_detector, image: np.ndarray):
    """Detect pose landmarks in video frame."""
    try:
        validate_image_input(image)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = pose_detector.process(rgb_image)
        return results.pose_landmarks
    except Exception as e:
        print(f"Error in pose detection: {e}")
        return None


def detect_hands_landmarks_video(hands_detector, image: np.ndarray):
    """Detect hands landmarks in video frame."""
    try:
        validate_image_input(image)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands_detector.process(rgb_image)
        return results.multi_hand_landmarks, results.multi_handedness
    except Exception as e:
        print(f"Error in hands detection: {e}")
        return None, None


def validate_hand_landmarks(hand_landmarks, image_shape):
    """Валидация landmarks руки"""
    if hand_landmarks is None:
        return False
    
    if not hasattr(hand_landmarks, 'landmark'):
        return False
    
    if len(hand_landmarks.landmark) != 21:  # MediaPipe Hands имеет 21 точку
        return False
    
    # Проверка, что все точки в пределах изображения
    height, width = image_shape[:2]
    for landmark in hand_landmarks.landmark:
        if not (0 <= landmark.x <= 1 and 0 <= landmark.y <= 1):
            return False
    
    return True


def draw_hand_landmarks(image: np.ndarray, hand_landmarks, handedness=None, config=None):
    """
    Draw hand landmarks and connections with custom styling.
    
    Args:
        image: Входное изображение
        hand_landmarks: Landmarks руки
        handedness: Информация о левой/правой руке
        config: Конфигурация цветов и стилей
    """
    try:
        validate_image_input(image)
        
        if not validate_hand_landmarks(hand_landmarks, image.shape):
            print("Invalid hand landmarks provided")
            return

        # Конфигурация по умолчанию
        default_config = {
            'left_hand_color': (255, 0, 0),      # Blue
            'right_hand_color': (0, 0, 255),     # Red
            'connection_color_dark': (200, 0, 0),
            'landmark_radius': 3,
            'connection_thickness': 2
        }
        
        draw_config = {**default_config, **(config or {})}
        
        image_height, image_width = image.shape[:2]
        
        # Define connections for fingers (MediaPipe Hands connections)
        HAND_CONNECTIONS = [
            # Palm
            (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
            (0, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
            (0, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
            (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
            # Palm connections
            (5, 9), (9, 13), (13, 17)
        ]

        # Colors for different hands
        if handedness and handedness.classification[0].label == "Left":
            landmark_color = draw_config['left_hand_color']
            connection_color = draw_config['connection_color_dark']
        else:
            landmark_color = draw_config['right_hand_color']
            connection_color = (0, 0, 200)  # Dark red

        # Draw connections
        for connection in HAND_CONNECTIONS:
            start_idx, end_idx = connection
            if start_idx < len(hand_landmarks.landmark) and end_idx < len(hand_landmarks.landmark):
                start_point = hand_landmarks.landmark[start_idx]
                end_point = hand_landmarks.landmark[end_idx]

                start_px = (int(start_point.x * image_width), int(start_point.y * image_height))
                end_px = (int(end_point.x * image_width), int(end_point.y * image_height))

                cv2.line(image, start_px, end_px, connection_color, draw_config['connection_thickness'])

        # Draw landmarks
        for landmark in hand_landmarks.landmark:
            landmark_px = (int(landmark.x * image_width), int(landmark.y * image_height))
            cv2.circle(image, landmark_px, draw_config['landmark_radius'], landmark_color, -1)
            cv2.circle(image, landmark_px, draw_config['landmark_radius'] + 1, (255, 255, 255), 1)

        # Draw hand label
        if handedness:
            label = handedness.classification[0].label
            confidence = handedness.classification[0].score
            wrist_landmark = hand_landmarks.landmark[0]
            label_pos = (int(wrist_landmark.x * image_width), 
                        int(wrist_landmark.y * image_height) - 20)
            
            cv2.putText(image, f"{label} ({confidence:.2f})", label_pos,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, landmark_color, 1)
            
    except Exception as e:
        print(f"Error drawing hand landmarks: {e}")


def draw_finger_count(image: np.ndarray, hand_landmarks_list, handedness_list, config=None):
    """
    Count and display number of raised fingers for each hand.
    """
    try:
        validate_image_input(image)
        
        if not hand_landmarks_list:
            return

        draw_config = config or {}
        text_scale = draw_config.get('text_scale', 0.7)
        text_thickness = draw_config.get('text_thickness', 2)

        image_height, image_width = image.shape[:2]
        
        for i, hand_landmarks in enumerate(hand_landmarks_list):
            if not validate_hand_landmarks(hand_landmarks, image.shape):
                continue
                
            handedness = handedness_list[i] if handedness_list else None
            finger_count = count_raised_fingers(hand_landmarks, config)
            
            # Position for finger count display
            wrist_landmark = hand_landmarks.landmark[0]
            count_pos = (int(wrist_landmark.x * image_width) + 30,
                        int(wrist_landmark.y * image_height))
            
            # Choose color based on hand
            if handedness and handedness.classification[0].label == "Left":
                color = (255, 0, 0)  # Blue
            else:
                color = (0, 0, 255)  # Red
                
            cv2.putText(image, f"Fingers: {finger_count}", count_pos,
                       cv2.FONT_HERSHEY_SIMPLEX, text_scale, color, text_thickness)
            
    except Exception as e:
        print(f"Error drawing finger count: {e}")


def count_raised_fingers(hand_landmarks, config=None):
    """
    Count the number of raised fingers (excluding thumb).
    
    Args:
        hand_landmarks: Landmarks руки
        config: Конфигурация порогов
        
    Returns:
        int: Количество поднятых пальцев
    """
    try:
        if not hand_landmarks:
            return 0

        # Конфигурация порогов
        default_config = {
            'thumb_raised_threshold': 0.05,
            'finger_raised_threshold': 0.0  # tip_y < mcp_y
        }
        count_config = {**default_config, **(config or {})}

        finger_tips = [4, 8, 12, 16, 20]  # Landmark indices for finger tips
        finger_mcp = [2, 6, 10, 14, 18]   # Landmark indices for finger MCP joints
        
        raised_fingers = 0
        
        # Check each finger (starting from index finger)
        for i in range(1, 5):  # Index, Middle, Ring, Pinky
            tip_y = hand_landmarks.landmark[finger_tips[i]].y
            mcp_y = hand_landmarks.landmark[finger_mcp[i]].y
            
            # Finger is raised if tip is above MCP joint
            if tip_y < mcp_y - count_config['finger_raised_threshold']:
                raised_fingers += 1
        
        # Special logic for thumb (different axis)
        thumb_tip_x = hand_landmarks.landmark[finger_tips[0]].x
        thumb_mcp_x = hand_landmarks.landmark[finger_mcp[0]].x
        
        # For left hand, thumb is raised if tip is to the left of MCP
        # For right hand, thumb is raised if tip is to the right of MCP
        thumb_raised = abs(thumb_tip_x - thumb_mcp_x) > count_config['thumb_raised_threshold']
        
        if thumb_raised:
            raised_fingers += 1
        
        return raised_fingers
        
    except Exception as e:
        print(f"Error counting raised fingers: {e}")
        return 0


def validate_camera_index(camera_index):
    """Валидация индекса камеры"""
    if not isinstance(camera_index, int) or camera_index < 0:
        raise ValueError("Camera index must be a non-negative integer")
    
    # Проверка доступности камеры
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Camera with index {camera_index} is not available")
    cap.release()
    return True


def validate_video_file(file_path):
    """
    Validate video file existence, format and readability.
    
    Args:
        file_path (str): Path to video file
        
    Returns:
        bool: True if video file is valid
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format is unsupported or corrupted
    """
    if not file_path or not isinstance(file_path, (str, Path)):
        raise ValueError("File path must be a non-empty string or Path object")
    
    file_path = Path(file_path)
    
    # Check file existence
    if not file_path.exists():
        raise FileNotFoundError(f"Video file not found: {file_path}")
    
    if not file_path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")
    
    # Check file extension
    valid_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.m4v', '.webm'}
    if file_path.suffix.lower() not in valid_extensions:
        raise ValueError(f"Unsupported video format: {file_path.suffix}. Supported formats: {valid_extensions}")
    
    # Try to open and read the video file
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {file_path}")
    
    # Check if video has frames
    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise ValueError(f"Video file contains no readable frames: {file_path}")
    
    # Get video properties for additional validation
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    cap.release()
    
    # Validate video properties
    if frame_count <= 0:
        raise ValueError(f"Video file has no frames: {file_path}")
    
    if fps <= 0:
        print(f"⚠️ Warning: Video has invalid FPS: {fps}")
    
    if width <= 0 or height <= 0:
        raise ValueError(f"Video has invalid dimensions: {width}x{height}")
    
    print(f"✅ Video validation passed: {frame_count} frames, {width}x{height}, {fps:.1f} FPS")
    return True


def process_webcam_with_pose_and_hands_detection(pose_detector, hands_detector, 
                                                camera_index: int = 0, config=None) -> None:
    """
    Process real-time video from webcam with both pose and hands detection.
    
    Args:
        pose_detector: Детектор позы
        hands_detector: Детектор рук
        camera_index: Индекс камеры
        config: Конфигурация отображения
    """
    try:
        validate_camera_index(camera_index)
        
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            raise VideoPoseDetectionError(f"Could not open camera with index {camera_index}")
        
        # Конфигурация отображения
        display_config = config or {}
        custom_connections = create_custom_connections()
        drawing_specs = create_green_drawing_spec()
        
        print("Webcam started with Pose + Hands detection")
        print("Press 'q' to quit, 's' to save current frame")
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    print("Failed to grab frame")
                    break
                
                # Detect pose
                pose_landmarks = detect_pose_landmarks_video(pose_detector, frame)
                
                # Detect hands
                hands_landmarks, handedness = detect_hands_landmarks_video(hands_detector, frame)
                
                # Draw pose landmarks if detected
                if pose_landmarks:
                    draw_custom_pose_landmarks(frame, pose_landmarks, custom_connections, drawing_specs)
                
                # Draw hand landmarks if detected
                if hands_landmarks:
                    for i, hand_landmarks in enumerate(hands_landmarks):
                        hand_handedness = handedness[i] if handedness else None
                        draw_hand_landmarks(frame, hand_landmarks, hand_handedness, display_config)
                    
                    # Display finger count
                    draw_finger_count(frame, hands_landmarks, handedness, display_config)
                
                # Calculate and display FPS
                frame_count += 1
                if frame_count % 30 == 0:
                    fps = frame_count / (time.time() - start_time)
                    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Display detection status
                status_y = 70
                if pose_landmarks:
                    cv2.putText(frame, "Pose: Detected", (10, status_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "Pose: Not detected", (10, status_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
                if hands_landmarks:
                    cv2.putText(frame, f"Hands: {len(hands_landmarks)} detected", (10, status_y + 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "Hands: Not detected", (10, status_y + 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
                # Show frame
                cv2.imshow('Pose + Hands Detection - Webcam', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):  # Quit
                    break
                elif key == ord('s'):  # Save frame
                    timestamp = int(time.time())
                    filename = f"webcam_capture_{timestamp}.jpg"
                    cv2.imwrite(filename, frame)
                    print(f"Frame saved as {filename}")
                elif key == ord('h'):  # Toggle hand detection info
                    pass
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("Webcam stopped")
            
    except Exception as e:
        print(f"Error in webcam processing: {e}")
        raise VideoPoseDetectionError(f"Webcam processing failed: {e}")


# Функции для удобного импорта
def get_default_config():
    """Получить конфигурацию по умолчанию"""
    return DEFAULT_CONFIG.copy()


def create_custom_config(**kwargs):
    """Создать кастомную конфигурацию"""
    config = DEFAULT_CONFIG.copy()
    config.update(kwargs)
    return validate_detection_config(config)