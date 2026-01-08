import numpy as np
import cv2
import time


class ImageScaler:
    """Класс для масштабирования изображений с ручной реализацией интерполяции."""

    def __init__(self):
        """Инициализация."""
        self.original_image = None
        self.current_image = None

    # ==================== ЗАГРУЗКА ИЗОБРАЖЕНИЙ ====================

    def load_image(self, path: str) -> np.ndarray:
        """
        Загрузка изображения из файла с поддержкой кириллицы.

        Args:
            path: путь к файлу изображения

        Returns:
            Загруженное изображение в формате RGB (numpy array)

        Raises:
            ValueError: если не удалось загрузить изображение
        """
        # Читаем файл как бинарные данные для поддержки путей с кириллицей
        img_array = np.fromfile(path, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError(f"Не удалось загрузить изображение: {path}")

        # Преобразуем из BGR в RGB
        self.original_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.current_image = self.original_image.copy()

        return self.current_image

    def set_image(self, image: np.ndarray):
        """
        Установка изображения из массива (для тестовых изображений).

        Args:
            image: изображение (numpy array)
        """
        # Если изображение в BGR формате (из cv2), преобразуем в RGB
        if image.shape[2] == 3:
            self.original_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            self.original_image = image.copy()

        self.current_image = self.original_image.copy()

    # ==================== ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ ====================

    @staticmethod
    def _get_pixel_safe(image: np.ndarray, x: int, y: int) -> np.ndarray:
        """
        Безопасное получение пикселя с обработкой границ.
        Стратегия 'edge': повторение крайних пикселей.

        Args:
            image: исходное изображение
            x, y: координаты пикселя (целые числа)

        Returns:
            Значение пикселя (float32, для удобства вычислений)
        """
        h, w = image.shape[:2]

        # Ограничиваем координаты границами изображения
        x_safe = np.clip(x, 0, w - 1)
        y_safe = np.clip(y, 0, h - 1)

        # Получаем пиксель и преобразуем в float32
        if len(image.shape) == 3:  # RGB изображение
            return image[y_safe, x_safe].astype(np.float32)
        else:  # Grayscale
            return np.array([image[y_safe, x_safe]], dtype=np.float32)

    # ==================== БИЛИНЕЙНАЯ ИНТЕРПОЛЯЦИЯ ====================

    @staticmethod
    def _bilinear_pixel(image: np.ndarray, x: float, y: float) -> np.ndarray:
        """
        Вычисление значения одного пикселя методом билинейной интерполяции.

        Использует 4 соседних пикселя для интерполяции.

        Args:
            image: исходное изображение
            x, y: координаты в исходном изображении (вещественные)

        Returns:
            Значение пикселя (uint8)
        """
        h, w = image.shape[:2]

        # Индексы 4 ближайших пикселей
        x1 = int(np.floor(x))
        y1 = int(np.floor(y))
        x2 = min(x1 + 1, w - 1)
        y2 = min(y1 + 1, h - 1)

        # Дробные части координат
        dx = x - x1
        dy = y - y1

        # Получаем значения 4 пикселей
        Q11 = ImageScaler._get_pixel_safe(image, x1, y1)
        Q21 = ImageScaler._get_pixel_safe(image, x2, y1)
        Q12 = ImageScaler._get_pixel_safe(image, x1, y2)
        Q22 = ImageScaler._get_pixel_safe(image, x2, y2)

        # Применяем формулу билинейной интерполяции
        # P = Q11*(1-dx)*(1-dy) + Q21*dx*(1-dy) + Q12*(1-dx)*dy + Q22*dx*dy
        result = (Q11 * (1 - dx) * (1 - dy) +
                  Q21 * dx * (1 - dy) +
                  Q12 * (1 - dx) * dy +
                  Q22 * dx * dy)

        # Клиппинг и преобразование в uint8
        return np.clip(result, 0, 255).astype(np.uint8)

    def bilinear_interpolation(self, image: np.ndarray, scale: float) -> np.ndarray:
        """
        Масштабирование изображения методом билинейной интерполяции (векторизованная версия).

        Билинейная интерполяция использует 4 соседних пикселя для вычисления
        значения нового пикселя. Алгоритм:
        1. Вычисляем новые размеры: new_h = h * scale, new_w = w * scale
        2. Создаем сетку координат для всех новых пикселей одновременно
        3. Вычисляем соответствующие координаты в исходном изображении (vectorized)
        4. Применяем формулу билинейной интерполяции ко всем пикселям одновременно

        Args:
            image: исходное изображение (numpy array)
            scale: коэффициент масштабирования (float)

        Returns:
            Масштабированное изображение (numpy array)
        """
        h, w = image.shape[:2]
        new_h = int(h * scale)
        new_w = int(w * scale)

        # Создаем сетку координат для нового изображения (vectorized)
        y_new, x_new = np.mgrid[0:new_h, 0:new_w]

        # Вычисляем соответствующие координаты в исходном изображении
        x_old = x_new / scale
        y_old = y_new / scale

        # Находим индексы 4 ближайших пикселей
        x1 = np.floor(x_old).astype(int)
        y1 = np.floor(y_old).astype(int)
        x2 = np.minimum(x1 + 1, w - 1)
        y2 = np.minimum(y1 + 1, h - 1)

        # Дробные части
        dx = x_old - x1
        dy = y_old - y1

        # Расширяем размерности для broadcast если RGB
        if len(image.shape) == 3:
            dx = dx[..., np.newaxis]
            dy = dy[..., np.newaxis]

        # Получаем значения 4 пикселей
        Q11 = image[y1, x1].astype(np.float32)
        Q21 = image[y1, x2].astype(np.float32)
        Q12 = image[y2, x1].astype(np.float32)
        Q22 = image[y2, x2].astype(np.float32)

        # Применяем формулу билинейной интерполяции (vectorized)
        result = (Q11 * (1 - dx) * (1 - dy) +
                  Q21 * dx * (1 - dy) +
                  Q12 * (1 - dx) * dy +
                  Q22 * dx * dy)

        return np.clip(result, 0, 255).astype(np.uint8)

    # ==================== БИКУБИЧЕСКАЯ ИНТЕРПОЛЯЦИЯ ====================

    @staticmethod
    def _cubic_weight(t: float) -> float:
        """
        Кубическая весовая функция для бикубической интерполяции (Catmull-Rom).

        Формула Mitchell-Netravali с параметрами B=1, C=0:
        W(t) =
          1.5|t|³ - 2.5|t|² + 1              при |t| ≤ 1
          -0.5|t|³ + 2.5|t|² - 4|t| + 2      при 1 < |t| ≤ 2
          0                                   при |t| > 2

        Args:
            t: расстояние от целой точки

        Returns:
            Вес для интерполяции (float)
        """
        t = abs(t)

        if t <= 1:
            return 1.5 * t**3 - 2.5 * t**2 + 1
        elif t <= 2:
            return -0.5 * t**3 + 2.5 * t**2 - 4 * t + 2
        else:
            return 0

    @staticmethod
    def _cubic_weight_vectorized(t: np.ndarray) -> np.ndarray:
        """
        Векторизованная версия кубической весовой функции Catmull-Rom.

        Работает с numpy массивами.

        Args:
            t: массив расстояний от целой точки

        Returns:
            Массив весов для интерполяции (float32)
        """
        t = np.abs(t)

        # Инициализируем результат нулями
        result = np.zeros_like(t, dtype=np.float32)

        # Применяем формулу для |t| ≤ 1
        mask1 = t <= 1
        result[mask1] = 1.5 * t[mask1]**3 - 2.5 * t[mask1]**2 + 1

        # Применяем формулу для 1 < |t| ≤ 2
        mask2 = (t > 1) & (t <= 2)
        result[mask2] = -0.5 * t[mask2]**3 + 2.5 * t[mask2]**2 - 4 * t[mask2] + 2

        return result

    @staticmethod
    def _bicubic_pixel(image: np.ndarray, x: float, y: float) -> np.ndarray:
        """
        Вычисление значения одного пикселя методом бикубической интерполяции.

        Использует 16 соседних пикселей (4x4 окрестность) для интерполяции.

        Args:
            image: исходное изображение
            x, y: координаты в исходном изображении (вещественные)

        Returns:
            Значение пикселя (uint8)
        """
        h, w = image.shape[:2]
        channels = image.shape[2] if len(image.shape) == 3 else 1

        # Центральный пиксель
        x_center = int(np.floor(x))
        y_center = int(np.floor(y))

        # Дробные части
        dx = x - x_center
        dy = y - y_center

        # Результат для каждого канала
        result = np.zeros(channels, dtype=np.float32)

        # Проходим по 4x4 окрестности
        for j in range(-1, 3):  # y-1, y, y+1, y+2
            for i in range(-1, 3):  # x-1, x, x+1, x+2
                # Координаты текущего пикселя
                px = x_center + i
                py = y_center + j

                # Получаем значение пикселя (с обработкой границ)
                pixel = ImageScaler._get_pixel_safe(image, px, py)

                # Вычисляем веса для текущего пикселя
                weight_x = ImageScaler._cubic_weight(i - dx)
                weight_y = ImageScaler._cubic_weight(j - dy)
                weight = weight_x * weight_y

                # Накапливаем взвешенную сумму
                result += pixel * weight

        # Клиппинг и преобразование в uint8
        return np.clip(result, 0, 255).astype(np.uint8)

    def bicubic_interpolation(self, image: np.ndarray, scale: float) -> np.ndarray:
        """
        Масштабирование изображения методом бикубической интерполяции (векторизованная версия).

        Бикубическая интерполяция использует 16 соседних пикселей (4x4 окрестность)
        и весовую функцию Catmull-Rom для вычисления значения нового пикселя.

        Args:
            image: исходное изображение (numpy array)
            scale: коэффициент масштабирования (float)

        Returns:
            Масштабированное изображение (numpy array)
        """
        h, w = image.shape[:2]
        new_h = int(h * scale)
        new_w = int(w * scale)

        # Создаем сетку координат для нового изображения (vectorized)
        y_new, x_new = np.mgrid[0:new_h, 0:new_w]

        # Вычисляем соответствующие координаты в исходном изображении
        x_old = x_new / scale
        y_old = y_new / scale

        # Центральные пиксели
        x_center = np.floor(x_old).astype(int)
        y_center = np.floor(y_old).astype(int)

        # Дробные части
        dx = x_old - x_center
        dy = y_old - y_center

        # Инициализируем результат
        if len(image.shape) == 3:
            result = np.zeros((new_h, new_w, image.shape[2]), dtype=np.float32)
        else:
            result = np.zeros((new_h, new_w), dtype=np.float32)

        # Проходим по 4x4 окрестности и накапливаем взвешенные значения
        for j in range(-1, 3):  # y-1, y, y+1, y+2
            for i in range(-1, 3):  # x-1, x, x+1, x+2
                # Координаты текущего пикселя в исходном изображении
                px = x_center + i
                py = y_center + j

                # Обработка границ (edge mode)
                px = np.clip(px, 0, w - 1)
                py = np.clip(py, 0, h - 1)

                # Получаем значения пикселей (vectorized)
                pixel = image[py, px].astype(np.float32)

                # Вычисляем веса (vectorized)
                # Правильное вычисление расстояния: dx - i (где i это смещение от центра)
                weight_x = self._cubic_weight_vectorized(dx - i)
                weight_y = self._cubic_weight_vectorized(dy - j)
                weight = weight_x * weight_y

                # Расширяем размерность для RGB
                if len(image.shape) == 3:
                    weight = weight[..., np.newaxis]

                # Накапливаем взвешенную сумму
                result += pixel * weight

        return np.clip(result, 0, 255).astype(np.uint8)

    # ==================== СРАВНЕНИЕ МЕТОДОВ ====================

    def compare_methods(self, image: np.ndarray, scale: float) -> tuple:
        """
        Применение обоих методов интерполяции с замером времени.

        Args:
            image: исходное изображение
            scale: коэффициент масштабирования

        Returns:
            Кортеж (bilinear_result, bicubic_result, bilinear_time, bicubic_time)
            где результаты - numpy array, время - float (в секундах)
        """
        # Измеряем время билинейной интерполяции
        start = time.time()
        bilinear_result = self.bilinear_interpolation(image, scale)
        bilinear_time = time.time() - start

        # Измеряем время бикубической интерполяции
        start = time.time()
        bicubic_result = self.bicubic_interpolation(image, scale)
        bicubic_time = time.time() - start

        return bilinear_result, bicubic_result, bilinear_time, bicubic_time

    def compute_difference(self, image1: np.ndarray, image2: np.ndarray) -> tuple:
        """
        Вычисление разницы между двумя изображениями.

        Args:
            image1: первое изображение
            image2: второе изображение

        Returns:
            Кортеж (mse, difference_visualization)
            где mse - среднеквадратичная ошибка, difference_visualization - визуализация разницы
        """
        # Вычисляем абсолютную разницу
        diff = np.abs(image1.astype(np.float32) - image2.astype(np.float32))

        # MSE (Mean Squared Error)
        mse = np.mean(diff ** 2)

        # Визуализация разницы (умножаем на 5 для видимости)
        diff_visual = np.clip(diff * 5, 0, 255).astype(np.uint8)

        return mse, diff_visual

    def save_results(self, original: np.ndarray, bilinear: np.ndarray, bicubic: np.ndarray, output_dir: str = "output") -> str:
        """
        Сохранение результатов масштабирования в папку с таймстампом.

        Args:
            original: исходное изображение (RGB)
            bilinear: результат билинейной интерполяции (RGB)
            bicubic: результат бикубической интерполяции (RGB)
            output_dir: основная папка для вывода

        Returns:
            Путь к созданной папке с результатами
        """
        import os
        from datetime import datetime

        # Создаем таймстамп для папки
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        result_dir = os.path.join(output_dir, timestamp)

        # Создаем папку, если её нет
        os.makedirs(result_dir, exist_ok=True)

        # Преобразуем RGB в BGR для cv2.imwrite (так как cv2 работает в BGR)
        original_bgr = cv2.cvtColor(original, cv2.COLOR_RGB2BGR)
        bilinear_bgr = cv2.cvtColor(bilinear, cv2.COLOR_RGB2BGR)
        bicubic_bgr = cv2.cvtColor(bicubic, cv2.COLOR_RGB2BGR)

        # Вычисляем разницу между методами
        mse, diff_visual = self.compute_difference(bilinear, bicubic)
        diff_visual_bgr = cv2.cvtColor(diff_visual, cv2.COLOR_RGB2BGR)

        # Сохраняем файлы
        cv2.imwrite(os.path.join(result_dir, "original.png"), original_bgr)
        cv2.imwrite(os.path.join(result_dir, "bilinear.png"), bilinear_bgr)
        cv2.imwrite(os.path.join(result_dir, "bicubic.png"), bicubic_bgr)
        cv2.imwrite(os.path.join(result_dir, "difference.png"), diff_visual_bgr)

        # Сохраняем информацию о разнице в текстовый файл
        with open(os.path.join(result_dir, "info.txt"), "w") as f:
            f.write(f"Bilinear vs Bicubic Difference\n")
            f.write(f"MSE (Mean Squared Error): {mse:.6f}\n")
            f.write(f"Original size: {original.shape}\n")
            f.write(f"Scaled size: {bilinear.shape}\n")

        return result_dir


if __name__ == "__main__":
    # Пример использования
    print("Пример использования ImageScaler:")

    # Создаем простой тестовый образец
    test_image = np.array([
        [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
        [[255, 255, 0], [0, 255, 255], [255, 0, 255]],
        [[128, 128, 128], [64, 64, 64], [192, 192, 192]]
    ], dtype=np.uint8)

    print(f"Исходное изображение размер: {test_image.shape}")

    scaler = ImageScaler()
    scaler.set_image(test_image)

    # Масштабируем в 2 раза
    bilinear_result, bicubic_result, bil_time, bic_time = scaler.compare_methods(test_image, scale=2.0)

    print(f"Билинейная интерполяция: {bilinear_result.shape}, время: {bil_time:.4f} сек")
    print(f"Бикубическая интерполяция: {bicubic_result.shape}, время: {bic_time:.4f} сек")
