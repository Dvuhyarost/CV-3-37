import cv2
import time
import numpy as np
import os
from pathlib import Path
from video_pose_detection import (
    initialize_video_pose_detector, 
    detect_hands_landmarks_video,
    count_raised_fingers,
    draw_hand_landmarks,
    validate_video_file,
    VideoPoseDetectionError,
    get_default_config,
    create_custom_config
)


class LightControlError(Exception):
    """Кастомное исключение для управления светом"""
    pass

# Конфигурация по умолчанию для управления светом
DEFAULT_LIGHT_CONFIG = {
    'gesture_cooldown': 2.0,
    'fist_compactness_threshold': 0.05,
    'min_gesture_confidence': 0.7,
    'victory_ring_threshold': 0.1,
    'victory_pinky_threshold': 0.1,
    'victory_finger_threshold': 0.02,
    'debug_mode': False,
    'auto_save_frames': False
}


class MediaPipeLightController:
    def __init__(self, config=None):
        """Initialize light controller using MediaPipe
        
        Args:
            config (dict): Конфигурационные параметры
            
        Raises:
            LightControlError: Если инициализация не удалась
        """
        try:
            # Объединяем конфигурации
            self.config = {**DEFAULT_LIGHT_CONFIG, **(config or {})}
            
            # System state
            self.light_status = False
            self.last_gesture_time = 0
            self.gesture_cooldown = self.config['gesture_cooldown']
            
            # Statistics
            self.gesture_count = 0
            self.last_finger_count = 0
            
            # Initialize detectors
            self._initialize_detectors()
            
        except Exception as e:
            raise LightControlError(f"Failed to initialize light controller: {e}")
    
    def _initialize_detectors(self):
        """Инициализация детекторов с обработкой ошибок"""
        try:
            pose_config = {
                'pose_min_detection_confidence': self.config.get('min_gesture_confidence', 0.5),
                'hands_min_detection_confidence': self.config.get('min_gesture_confidence', 0.5)
            }
            
            (self.pose_detector, self.hands_detector, 
             self.mp_drawing, self.mp_pose, 
             self.mp_hands, detector_config) = initialize_video_pose_detector(pose_config)
             
        except VideoPoseDetectionError as e:
            raise LightControlError(f"Detector initialization failed: {e}")
        except Exception as e:
            raise LightControlError(f"Unexpected error during detector initialization: {e}")
    
    def validate_hand_landmarks(self, hand_landmarks):
        """Валидация landmarks руки"""
        if hand_landmarks is None:
            return False
            
        if not hasattr(hand_landmarks, 'landmark'):
            return False
            
        if len(hand_landmarks.landmark) < 21:  # MediaPipe требует 21 точку
            return False
            
        return True
    
    def analyze_hand_skeleton(self, hand_landmarks):
        """
        Analyze hand skeleton to detect gestures based on bone positions and joints
        
        Args:
            hand_landmarks: Landmarks руки от MediaPipe
            
        Returns:
            str: Распознанный жест ("fist", "palm", "victory", "unknown")
        """
        try:
            if not self.validate_hand_landmarks(hand_landmarks):
                return "unknown"
            
            # Count raised fingers
            finger_config = {
                'thumb_raised_threshold': self.config.get('thumb_raised_threshold', 0.05)
            }
            raised_fingers = count_raised_fingers(hand_landmarks, finger_config)
            
            # Отладочная информация
            if self.config.get('debug_mode', False):
                print(f" Поднято пальцев: {raised_fingers}")
            
            # Analyze gestures based on skeleton
            if raised_fingers == 0:
                return "fist"  # Fist - all fingers bent
            elif raised_fingers == 5:
                return "palm"  # Palm - all fingers extended
            elif raised_fingers == 2:
                # Check if it's specifically "victory" gesture (index + middle)
                victory_gesture = self._detect_victory_gesture(hand_landmarks)
                if self.config.get('debug_mode', False) and victory_gesture == "victory":
                    print(" Обнаружен жест VICTORY!")
                return victory_gesture
            
            return "unknown"
            
        except Exception as e:
            print(f"Error in hand skeleton analysis: {e}")
            return "unknown"
    
    def _detect_victory_gesture(self, hand_landmarks):
        """Альтернативная детекция жеста 'victory'"""
        try:
            if not self.validate_hand_landmarks(hand_landmarks):
                return "unknown"
                
            # Получаем координаты ключевых точек
            index_tip = hand_landmarks.landmark[8]    # указательный
            middle_tip = hand_landmarks.landmark[12]  # средний  
            ring_tip = hand_landmarks.landmark[16]    # безымянный
            pinky_tip = hand_landmarks.landmark[20]   # мизинец
            
            index_pip = hand_landmarks.landmark[6]    # сустав указательного
            middle_pip = hand_landmarks.landmark[10]  # сустав среднего
            ring_pip = hand_landmarks.landmark[14]    # сустав безымянного
            pinky_pip = hand_landmarks.landmark[18]   # сустав мизинца
            
            # Пороги из конфигурации
            threshold = self.config.get('victory_finger_threshold', 0.02)
            
            # Проверяем поднятые пальцы
            index_raised = index_tip.y < index_pip.y - threshold
            middle_raised = middle_tip.y < middle_pip.y - threshold  
            ring_raised = ring_tip.y < ring_pip.y - threshold
            pinky_raised = pinky_tip.y < pinky_pip.y - threshold
            
            # Для victory: указательный и средний подняты, безымянный и мизинец опущены
            if (index_raised and middle_raised and 
                not ring_raised and not pinky_raised):
                return "victory"
                
            return "unknown"
            
        except Exception as e:
            print(f"Error detecting victory gesture: {e}")
            return "unknown"
        
    def calculate_hand_openness(self, hand_landmarks):
        """
        Calculate hand openness based on distances between points
        
        Returns:
            float: Мера открытости руки (0-1)
        """
        try:
            if not self.validate_hand_landmarks(hand_landmarks):
                return 0.0
                
            # Points for palm openness calculation
            wrist = hand_landmarks.landmark[0]
            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]
            middle_tip = hand_landmarks.landmark[12]
            ring_tip = hand_landmarks.landmark[16]
            pinky_tip = hand_landmarks.landmark[20]
            
            # Distances from wrist to finger tips
            distances = []
            for tip in [thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip]:
                dist = np.sqrt((tip.x - wrist.x)**2 + (tip.y - wrist.y)**2)
                distances.append(dist)
            
            avg_distance = np.mean(distances)
            return min(avg_distance * 10, 1.0)  # Нормализация
            
        except Exception as e:
            print(f"Error calculating hand openness: {e}")
            return 0.0
    
    def detect_fist_by_compactness(self, hand_landmarks):
        """
        Detect fist based on hand compactness
        
        Returns:
            bool: True если обнаружен кулак
        """
        try:
            if not self.validate_hand_landmarks(hand_landmarks):
                return False
                
            # Finger tip points
            tips = [4, 8, 12, 16, 20]
            tip_points = [hand_landmarks.landmark[i] for i in tips]
            
            # Center of mass of finger tips
            center_x = np.mean([p.x for p in tip_points])
            center_y = np.mean([p.y for p in tip_points])
            
            # Average distance from center to tips
            avg_distance = np.mean([np.sqrt((p.x - center_x)**2 + (p.y - center_y)**2) 
                                  for p in tip_points])
            
            # For fist, distance is small (fingers gathered)
            fist_threshold = self.config.get('fist_compactness_threshold', 0.05)
            return avg_distance < fist_threshold
            
        except Exception as e:
            print(f"Error detecting fist by compactness: {e}")
            return False
    
    def process_gesture_command(self, gesture):
        """Process gesture commands
        
        Args:
            gesture (str): Распознанный жест
            
        Returns:
            bool: True если команда выполнена
        """
        try:
            current_time = time.time()
            
            # Protection against too frequent triggers
            if current_time - self.last_gesture_time < self.gesture_cooldown:
                return False
                
            command_executed = False
            
            if gesture == "palm":
                self.light_status = True
                command_executed = True
            elif gesture == "fist":
                self.light_status = False  
                command_executed = True
            elif gesture == "victory":
                self.light_status = not self.light_status
                command_executed = True
                
            if command_executed:
                self.last_gesture_time = current_time
                self.gesture_count += 1
                
            return command_executed
            
        except Exception as e:
            print(f"Error processing gesture command: {e}")
            return False
    
    def draw_skeleton_analysis(self, frame, hand_landmarks, gesture):
        """Draw hand skeleton analysis"""
        try:
            if not self.validate_hand_landmarks(hand_landmarks):
                return frame
                
            display_frame = frame.copy()
            height, width = display_frame.shape[:2]
            
            # Draw additional lines for analysis
            image_height, image_width = display_frame.shape[:2]
            
            # Visualize key points for analysis
            key_points = list(range(21))  # Все 21 точка руки
            
            for idx in key_points:
                landmark = hand_landmarks.landmark[idx]
                x = int(landmark.x * image_width)
                y = int(landmark.y * image_height)
                
                # Different colors for different point types
                if idx in [4, 8, 12, 16, 20]:  # Finger tips
                    color = (0, 255, 0)  # Green
                    radius = 6
                elif idx in [2, 5, 9, 13, 17]:  # Main joints
                    color = (255, 255, 0)  # Yellow
                    radius = 5
                else:  # Other points
                    color = (255, 0, 0)  # Red
                    radius = 4
                    
                cv2.circle(display_frame, (x, y), radius, color, -1)
                cv2.circle(display_frame, (x, y), radius, (255, 255, 255), 1)
            
            # Display gesture
            cv2.putText(display_frame, f"Gesture: {gesture}", (20, height - 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            return display_frame
            
        except Exception as e:
            print(f"Error drawing skeleton analysis: {e}")
            return frame
    
    def draw_light_interface(self, frame, gesture=None, command_executed=False):
        """Draw light control interface"""
        try:
            display_frame = frame.copy()
            height, width = display_frame.shape[:2]
            
            # Light status
            status_color = (0, 255, 0) if self.light_status else (0, 0, 255)
            status_text = "LIGHT: ON" if self.light_status else "LIGHT: OFF"
            
            cv2.putText(display_frame, status_text, (20, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
            
            # Gesture information
            if gesture:
                gesture_color = (0, 255, 255) if gesture != "unknown" else (0, 0, 255)
                cv2.putText(display_frame, f"Gesture: {gesture}", (20, 80), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, gesture_color, 2)
            
            if command_executed:
                cv2.putText(display_frame, "COMMAND EXECUTED!", (20, 120), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Light visualization
            light_radius = 40
            light_pos = (width - 60, 80)
            light_color = (0, 255, 255) if self.light_status else (60, 60, 60)
            cv2.circle(display_frame, light_pos, light_radius, light_color, -1)
            cv2.circle(display_frame, light_pos, light_radius, (255, 255, 255), 3)
            
            # Light rays when on
            if self.light_status:
                for angle in range(0, 360, 30):
                    rad = np.radians(angle)
                    end_x = int(light_pos[0] + (light_radius + 25) * np.cos(rad))
                    end_y = int(light_pos[1] + (light_radius + 25) * np.sin(rad))
                    cv2.line(display_frame, light_pos, (end_x, end_y), (0, 255, 255), 2)
            
            # Statistics
            cv2.putText(display_frame, f"Successful gestures: {self.gesture_count}", 
                       (width - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Instructions
            instructions = [
                "LIGHT CONTROL WITH GESTURES:",
                "  PALM (5 fingers) - TURN ON light",
                "  FIST (0 fingers) - TURN OFF light", 
                "  VICTORY (2 fingers) - TOGGLE light"
            ]
            
            for i, instruction in enumerate(instructions):
                cv2.putText(display_frame, instruction, (20, height - 120 + i*25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Cooldown timer
            cooldown_left = self.gesture_cooldown - (time.time() - self.last_gesture_time)
            if cooldown_left > 0:
                cv2.putText(display_frame, f"CD: {cooldown_left:.1f}s", 
                           (width - 100, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            return display_frame
            
        except Exception as e:
            print(f"Error drawing light interface: {e}")
            return frame


def validate_video_source_choice(choice):
    """Валидация выбора источника видео"""
    if not choice.strip():
        raise ValueError("Choice cannot be empty")
    
    if choice not in ['1', '2']:
        raise ValueError("Choice must be '1' or '2'")
    
    return True


def select_video_source():
    """Выбор источника видео с валидацией"""
    print("=" * 50)
    print(" ВЫБОР ИСТОЧНИКА ВИДЕО")
    print("=" * 50)
    print("1.  Веб-камера (режим реального времени)")
    print("2.  Видеофайл (обработка записанного видео)")
    print()
    
    max_attempts = 3
    attempts = 0
    
    while attempts < max_attempts:
        try:
            choice = input("Выберите источник (1-2): ").strip()
            validate_video_source_choice(choice)
            
            if choice == '1':
                return 'camera', 0
            elif choice == '2':
                video_path = input("Введите путь к видеофайлу: ").strip()
                validate_video_file(video_path)
                return 'video', video_path
                
        except (ValueError, FileNotFoundError) as e:
            attempts += 1
            print(f" Ошибка: {e}")
            if attempts < max_attempts:
                print(f" Попытка {attempts + 1} из {max_attempts}")
            else:
                print(" Превышено максимальное количество попыток")
        except KeyboardInterrupt:
            print("\n Выход из программы")
            exit(0)
    
    # Если не удалось после всех попыток, используем камеру по умолчанию
    print(" Использую веб-камеру по умолчанию")
    return 'camera', 0


def process_video_source(controller, source_type, source_path):
    """Обработка видео с выбранного источника с обработкой ошибок"""
    cap = None
    
    try:
        if source_type == 'camera':
            cap = cv2.VideoCapture(source_path)
            if not cap.isOpened():
                raise LightControlError(f"Не удалось открыть веб-камеру с индексом {source_path}")
            print(" Запуск веб-камеры...")
            
        elif source_type == 'video':
            validate_video_file(source_path)
            cap = cv2.VideoCapture(source_path)
            if not cap.isOpened():
                raise LightControlError(f"Не удалось открыть видеофайл: {source_path}")
            print(f" Обработка видеофайла: {source_path}")
        
        # Настройка для видеофайла
        if source_type == 'video':
            fps = cap.get(cv2.CAP_PROP_FPS)
            delay = int(1000 / fps) if fps > 0 else 30
        else:
            delay = 1
        
        print(" Источник видео готов к работе")
        print(" Запуск обработки...")
        
        process_video_stream(controller, cap, source_type, delay)
        
    except LightControlError as e:
        print(f" Ошибка управления светом: {e}")
    except Exception as e:
        print(f" Неожиданная ошибка при обработке видео: {e}")
    finally:
        if cap:
            cap.release()
        cv2.destroyAllWindows()


def check_dependencies():
    """Проверка совместимости версий библиотек"""
    try:
        import cv2
        import mediapipe as mp
        import numpy as np
        
        print(" OpenCV version:", cv2.__version__)
        print(" MediaPipe version:", mp.__version__)
        print(" NumPy version:", np.__version__)
        
        # Проверка минимальных версий
        cv2_version = [int(x) for x in cv2.__version__.split('.')]
        if cv2_version[0] < 4 or (cv2_version[0] == 4 and cv2_version[1] < 5):
            print("  Рекомендуется обновить OpenCV до версии 4.5.0 или выше")
            
        return True
        
    except ImportError as e:
        print(f" Отсутствует зависимость: {e}")
        return False


def process_video_stream(controller, cap, source_type, delay):
    """Обработка видеопотока с улучшенной обработкой ошибок и оптимизацией памяти"""
    debug_mode = controller.config.get('debug_mode', False)
    paused = False
    auto_save = controller.config.get('auto_save_frames', False)
    
    print("\n🎮 УПРАВЛЕНИЕ:")
    print("   'q' - выход")
    print("   'p' - пауза/продолжение")
    print("   'r' - сброс статистики")
    print("   'd' - режим отладки")
    print("   's' - сохранить текущий кадр")
    print("   'c' - ручное переключение света")
    
    try:
        with controller.hands_detector:
            frame_count = 0
            while True:
                if not paused:
                    ret, frame = cap.read()
                    if not ret:
                        if source_type == 'video':
                            print(" Видео завершено")
                            break
                        else:
                            print(" Ошибка чтения кадра")
                            break
                    
                    frame_count += 1
                
                if not paused:
                    gesture = None
                    command_executed = False
                    
                    try:
                        # Детекция рук через MediaPipe
                        hands_landmarks, handedness = detect_hands_landmarks_video(controller.hands_detector, frame)
                        
                        if hands_landmarks:
                            hand_landmarks = hands_landmarks[0]
                            gesture = controller.analyze_hand_skeleton(hand_landmarks)
                            
                            if gesture != "unknown":
                                if controller.process_gesture_command(gesture):
                                    command_executed = True
                                    print(f" {gesture} -> Light {'ON' if controller.light_status else 'OFF'}")
                        
                        # Оптимизация: создаем копию только при необходимости
                        if debug_mode and hands_landmarks:
                            display_frame = controller.draw_skeleton_analysis(frame, hand_landmarks, gesture)
                        else:
                            # Минимизируем копирование - работаем с оригинальным кадром когда возможно
                            display_frame = controller.draw_light_interface(frame, gesture, command_executed)
                        
                        # Отрисовка landmarks MediaPipe
                        if hands_landmarks:
                            for hand_landmarks in hands_landmarks:
                                draw_hand_landmarks(display_frame, hand_landmarks)
                                
                        # Автосохранение кадров с жестами
                        if auto_save and command_executed:
                            timestamp = int(time.time())
                            filename = f"gesture_capture_{timestamp}.jpg"
                            cv2.imwrite(filename, display_frame)
                            print(f" Автосохранение: {filename}")
                    
                    except Exception as e:
                        print(f" Ошибка обработки кадра {frame_count}: {e}")
                        display_frame = frame.copy()
                        cv2.putText(display_frame, f"Error: {str(e)}", (20, 40), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
                # Отображение
                window_title = " Light Control with Gestures"
                
                if paused:
                    display_frame = frame.copy() if 'display_frame' not in locals() else display_frame
                    cv2.putText(display_frame, "PAUSED", (50, 50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                cv2.imshow(window_title, display_frame)
                
                # Обработка клавиш
                key = cv2.waitKey(delay if not paused else 0) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('p'):
                    paused = not paused
                    print(f"  {'Пауза' if paused else 'Продолжено'}")
                elif key == ord('r'):
                    controller.gesture_count = 0
                    print(" Статистика сброшена")
                elif key == ord('d'):
                    debug_mode = not debug_mode
                    controller.config['debug_mode'] = debug_mode
                    print(f" Режим отладки: {'ВКЛ' if debug_mode else 'ВЫКЛ'}")
                elif key == ord('s'):
                    timestamp = int(time.time())
                    filename = f"capture_{timestamp}.jpg"
                    cv2.imwrite(filename, display_frame)
                    print(f" Кадр сохранен: {filename}")
                elif key == ord('c'):
                    controller.light_status = not controller.light_status
                    print(f" Свет вручную {'ВКЛ' if controller.light_status else 'ВЫКЛ'}")
    
    except KeyboardInterrupt:
        print("\n  Остановлено пользователем")
    except Exception as e:
        print(f" Критическая ошибка в видеопотоке: {e}")
    finally:
        print(f" Обработано кадров: {frame_count}")


def create_light_controller_config():
    """Создание конфигурации контроллера с пользовательским вводом"""
    config = DEFAULT_LIGHT_CONFIG.copy()
    
    print("\n  НАСТРОЙКА СИСТЕМЫ УПРАВЛЕНИЯ СВЕТОМ")
    print("(Нажмите Enter для использования значений по умолчанию)")
    
    try:
        # Настройка cooldown
        cooldown = input(f"Cooldown между жестами (по умолчанию {config['gesture_cooldown']}s): ").strip()
        if cooldown:
            config['gesture_cooldown'] = float(cooldown)
            
        # Настройка чувствительности
        sensitivity = input(f"Минимальная уверенность жеста (0.1-1.0, по умолчанию {config['min_gesture_confidence']}): ").strip()
        if sensitivity:
            conf = float(sensitivity)
            if 0.1 <= conf <= 1.0:
                config['min_gesture_confidence'] = conf
            else:
                print("  Уверенность должна быть между 0.1 и 1.0, использую значение по умолчанию")
                
        # Настройка режима отладки
        debug = input("Режим отладки (y/n, по умолчанию n): ").strip().lower()
        if debug == 'y':
            config['debug_mode'] = True
            
    except ValueError as e:
        print(f"  Ошибка ввода конфигурации: {e}, использую значения по умолчанию")
    
    return config


def main():
    """Основная функция управления жестами"""
    print("=" * 60)
    print(" GESTURE LIGHT CONTROL SYSTEM")
    print("=" * 60)
    print("Task CV-3-37: Computer Vision for Light Control")
    print("MediaPipe Hand Skeleton Analysis")
    print()
    
    try:
        # Проверка зависимостей
        if not check_dependencies():
            print(" Проверка зависимостей не пройдена")
            return
        
        # Создание конфигурации
        config = create_light_controller_config()
        
        # Выбор источника видео
        source_type, source_path = select_video_source()
        
        print(f"\n ЗАПУСК СИСТЕМЫ УПРАВЛЕНИЯ СВЕТОМ")
        print(" Управление светом с помощью жестов")
        print()
        
        # Инициализация контроллера
        controller = MediaPipeLightController(config)
        
        # Запуск обработки
        process_video_source(controller, source_type, source_path)
        
        # Завершение работы
        print("\n Система завершила работу")
        print(f" Итоговая статистика: {controller.gesture_count} успешных жестов")
        
    except LightControlError as e:
        print(f" Критическая ошибка системы: {e}")
    except KeyboardInterrupt:
        print("\n Выход из программы")
    except Exception as e:
        print(f" Неожиданная ошибка: {e}")


# Утилиты для импорта
def get_default_light_config():
    """Получить конфигурацию по умолчанию для управления светом"""
    return DEFAULT_LIGHT_CONFIG.copy()


def create_custom_light_config(**kwargs):
    """Создать кастомную конфигурацию для управления светом"""
    config = DEFAULT_LIGHT_CONFIG.copy()
    config.update(kwargs)
    return config


if __name__ == "__main__":
    main()