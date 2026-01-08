import numpy as np
import cv2
from scipy.ndimage import convolve
import numba


class ImageProcessor:
    """Класс для обработки изображений и применения фильтров."""

    def __init__(self, image_path=None):
        """
        Инициализация процессора.
        Args:
            image_path: путь к изображению
        """
        self.original_image = None
        self.current_image = None

        if image_path:
            self.load_image(image_path)

    def load_image(self, image_path):
        """Загрузка изображения. Использует imdecode для поддержки кириллицы в пути."""
        # Читаем файл как бинарные данные для поддержки путей с кириллицей
        img_array = np.fromfile(image_path, np.uint8)
        self.original_image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if self.original_image is None:
            raise ValueError(f"Не удалось загрузить изображение: {image_path}")
        self.original_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
        self.current_image = self.original_image.copy()

    def resize_image(self, image, max_width=512, max_height=512):
        """
        Изменение размера изображения для ускорения обработки.
        Args:
            image: исходное изображение
            max_width: максимальная ширина
            max_height: максимальная высота
        """
        h, w = image.shape[:2]
        if w > max_width or h > max_height:
            scale = min(max_width/w, max_height/h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return image

    # ==================== ГЕНЕРАЦИЯ ШУМА ====================

    def add_salt_pepper_noise(self, image, intensity=0.1):
        """
        Добавление импульсного шума "соль и перец".
        Args:
            image: исходное изображение
            intensity: интенсивность шума (0-1), доля пикселей для изменения
        """
        img = image.copy().astype(np.float32)
        h, w = img.shape[:2]

        # Определяем количество пикселей для шумоподавления
        num_pixels = int(h * w * intensity)

        # Генерируем случайные координаты
        for _ in range(num_pixels):
            y = np.random.randint(0, h)
            x = np.random.randint(0, w)

            # Случайно выбираем черный (0) или белый (255) пиксель
            if np.random.random() > 0.5:
                img[y, x] = 255
            else:
                img[y, x] = 0

        return np.clip(img, 0, 255).astype(np.uint8)

    def add_geometric_noise(self, image, num_shapes=5):
        """
        Добавление случайных геометрических примитивов (линии, окружности).
        Args:
            image: исходное изображение
            num_shapes: количество примитивов
        """
        img = image.copy()
        h, w = img.shape[:2]

        for _ in range(num_shapes):
            shape_type = np.random.randint(0, 2)
            color = (np.random.randint(0, 256), np.random.randint(0, 256), np.random.randint(0, 256))

            if shape_type == 0:  # Линия
                x1, y1 = np.random.randint(0, w), np.random.randint(0, h)
                x2, y2 = np.random.randint(0, w), np.random.randint(0, h)
                thickness = np.random.randint(1, 5)
                cv2.line(img, (x1, y1), (x2, y2), color, thickness)
            else:  # Окружность
                x, y = np.random.randint(0, w), np.random.randint(0, h)
                radius = np.random.randint(5, 50)
                thickness = np.random.randint(-1, 5)  # -1 означает заполненный круг
                cv2.circle(img, (x, y), radius, color, thickness)

        return img

    # ==================== ГЕНЕРАЦИЯ ЯДЕР ====================

    @staticmethod
    def generate_gaussian_kernel(size=5, sigma=1.0):
        """
        Генерирует матрицу (ядро) Гаусса.
        Используется формула распределения Гаусса:
        G(x,y) = (1/(2*pi*sigma^2)) * exp(-(x^2 + y^2)/(2*sigma^2))

        Args:
            size: размер ядра (нечетное число)
            sigma: стандартное отклонение распределения Гаусса

        Returns:
            Нормализованное ядро Гаусса
        """
        # Убеждаемся, что размер нечетный
        if size % 2 == 0:
            size += 1

        # Создаем координаты относительно центра
        center = size // 2
        x = np.arange(size) - center
        y = np.arange(size) - center

        # Создаем 2D сетку координат
        xx, yy = np.meshgrid(x, y)

        # Вычисляем ядро по формуле Гаусса
        kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))

        # Нормализуем ядро (сумма элементов = 1)
        kernel = kernel / np.sum(kernel)

        return kernel

    @staticmethod
    def generate_uniform_kernel(size=5):
        """
        Генерирует равномерное ядро (усреднение).
        Args:
            size: размер ядра
        Returns:
            Нормализованное равномерное ядро
        """
        kernel = np.ones((size, size)) / (size * size)
        return kernel

    @staticmethod
    def generate_sharpening_kernel(method="standard"):
        """
        Генерирует ядро повышения резкости.
        Args:
            method: тип ядра ("standard", "aggressive", "subtle", "unsharp")
        Returns:
            Ядро повышения резкости
        """
        if method == "standard":
            # Стандартный метод повышения резкости
            return np.array([[-1, -1, -1],
                            [-1,  9, -1],
                            [-1, -1, -1]], dtype=np.float32)
        elif method == "aggressive":
            # Более агрессивное повышение резкости
            # Сумма коэффициентов = 17 + (-2)*8 = 1 ✓
            return np.array([[-2, -2, -2],
                            [-2, 17, -2],
                            [-2, -2, -2]], dtype=np.float32)
        elif method == "subtle":
            # Мягкое повышение резкости
            return np.array([[-0.5, -0.5, -0.5],
                            [-0.5,  5.0, -0.5],
                            [-0.5, -0.5, -0.5]], dtype=np.float32)
        elif method == "unsharp":
            # Метод Unsharp Mask (высокочастотный фильтр)
            return np.array([[ 0, -1,  0],
                            [-1,  5, -1],
                            [ 0, -1,  0]], dtype=np.float32)
        else:
            # По умолчанию стандартный
            return np.array([[-1, -1, -1],
                            [-1,  9, -1],
                            [-1, -1, -1]], dtype=np.float32)

    # ==================== ПРИМЕНЕНИЕ СВЕРТКИ ====================

    @staticmethod
    def apply_convolution(image, kernel):
        """
        Применяет операцию свертки к изображению.
        Использует scipy.ndimage.convolve для оптимизации.
        Работает с float32 внутри для сохранения точности.

        Args:
            image: исходное изображение (3D array для RGB)
            kernel: ядро свертки

        Returns:
            Обработанное изображение (uint8)
        """
        # Конвертируем в float32 для обработки (один раз в начале)
        image_float = image.astype(np.float32)

        if len(image.shape) == 3:  # RGB изображение
            result = np.zeros_like(image_float)
            for i in range(image.shape[2]):  # Для каждого канала
                result[:, :, i] = convolve(image_float[:, :, i], kernel, mode='reflect')
        else:  # Grayscale изображение
            result = convolve(image_float, kernel, mode='reflect')

        # Клиппируем в диапазон [0, 255] и конвертируем в uint8 один раз в конце
        return np.clip(result, 0, 255).astype(np.uint8)

    # ==================== ФИЛЬТРЫ ШУМОПОДАВЛЕНИЯ ====================

    def apply_uniform_filter(self, image, kernel_size=5):
        """
        Применяет равномерный фильтр (усреднение).
        Args:
            image: исходное изображение
            kernel_size: размер ядра
        Returns:
            Отфильтрованное изображение
        """
        kernel = self.generate_uniform_kernel(kernel_size)
        return self.apply_convolution(image, kernel)

    def apply_gaussian_filter(self, image, kernel_size=5, sigma=1.0):
        """
        Применяет фильтр Гаусса.
        Args:
            image: исходное изображение
            kernel_size: размер ядра (должен быть нечетным)
            sigma: стандартное отклонение
        Returns:
            Отфильтрованное изображение
        """
        kernel = self.generate_gaussian_kernel(kernel_size, sigma)
        return self.apply_convolution(image, kernel)

    def apply_median_filter(self, image, kernel_size=5):
        """
        Применяет медианный фильтр (скользящее окно).
        Для каждого пикселя собирает соседние пиксели в пределах ядра,
        сортирует их и выбирает центральное значение.

        Args:
            image: исходное изображение
            kernel_size: размер ядра
        Returns:
            Отфильтрованное изображение
        """
        if len(image.shape) == 3:  # RGB изображение
            result = np.zeros_like(image, dtype=np.uint8)
            for i in range(image.shape[2]):  # Для каждого канала
                result[:, :, i] = self._median_filter_channel(image[:, :, i], kernel_size)
            return result
        else:  # Grayscale изображение
            return self._median_filter_channel(image, kernel_size)

    @staticmethod
    @numba.jit(nopython=True, parallel=True)
    def _median_filter_channel_jit(channel, padded, kernel_size, h, w, pad):
        """
        JIT-компилируемая функция для быстрого вычисления медианного фильтра.
        """
        result = np.zeros_like(channel, dtype=np.uint8)

        for y in numba.prange(h):
            for x in range(w):
                # Извлекаем окно вокруг пикселя и находим медиану
                window = padded[y:y+kernel_size, x:x+kernel_size]
                # Копируем в одномерный массив для поиска медианы
                flat = window.flatten()
                # Сортировка и выбор середины элемента
                sorted_vals = np.sort(flat)
                result[y, x] = sorted_vals[len(sorted_vals) // 2]

        return result

    @staticmethod
    def _median_filter_channel(channel, kernel_size=5):
        """
        Применяет медианный фильтр к одному каналу.
        Использует оптимизированный алгоритм с numba JIT-компиляцией.
        """
        h, w = channel.shape
        pad = kernel_size // 2
        padded = np.pad(channel.astype(np.uint8), pad, mode='edge')

        return ImageProcessor._median_filter_channel_jit(
            channel.astype(np.uint8), padded, kernel_size, h, w, pad
        )

    # ==================== ПОВЫШЕНИЕ РЕЗКОСТИ ====================

    def apply_sharpening(self, image, strength=1.0, method="standard"):
        """
        Применяет фильтр повышения резкости.
        Работает с float32 внутри для минимизации потерь при повторном применении.

        Args:
            image: исходное изображение
            strength: сила эффекта (множитель)
                - 0.0 = исходное изображение (без обработки)
                - 1.0 = стандартная резкость
                - > 1.0 = усиленная резкость
            method: метод повышения резкости
        Returns:
            Изображение с повышенной резкостью (uint8)
        """
        kernel = self.generate_sharpening_kernel(method)

        # Конвертируем в float32 один раз в начале
        image_float = image.astype(np.float32)

        # Применяем свертку к каждому каналу отдельно
        if len(image.shape) == 3:  # RGB изображение
            sharpened = np.zeros_like(image_float)
            for i in range(image.shape[2]):  # Для каждого канала
                sharpened[:, :, i] = convolve(image_float[:, :, i], kernel, mode='reflect')
        else:  # Grayscale изображение
            sharpened = convolve(image_float, kernel, mode='reflect')

        # Интерполируем между исходным и обработанным изображением
        # strength = 0.0 → исходное изображение
        # strength = 1.0 → результат свертки (стандартная резкость)
        # strength > 1.0 → усиленная резкость (экстраполяция)
        result = image_float * (1.0 - strength) + sharpened * strength

        # Клиппируем только один раз перед возвращением
        return np.clip(result, 0, 255).astype(np.uint8)

    def apply_standard_sharpening(self, image, strength=1.0):
        """Стандартное повышение резкости."""
        return self.apply_sharpening(image, strength, method="standard")

    def apply_aggressive_sharpening(self, image, strength=1.0):
        """Агрессивное повышение резкости для четких краев."""
        return self.apply_sharpening(image, strength, method="aggressive")

    def apply_subtle_sharpening(self, image, strength=1.0):
        """Мягкое повышение резкости для деликатной обработки."""
        return self.apply_sharpening(image, strength, method="subtle")

    def apply_unsharp_mask(self, image, strength=1.0):
        """Метод Unsharp Mask для локального контрастирования."""
        return self.apply_sharpening(image, strength, method="unsharp")

    # ==================== СПЕЦЭФФЕКТЫ ====================

    def apply_sphere_effect(self, image):
        """
        Применяет эффект сферической дисторсии (шар).
        Использует преобразование декартовых координат в полярные и обратно.

        Args:
            image: исходное изображение
        Returns:
            Изображение с эффектом шара
        """
        h, w = image.shape[:2]
        result = np.zeros_like(image)

        # Центр изображения
        cx, cy = w / 2, h / 2

        # Максимальный радиус
        max_radius = min(cx, cy)

        for y in range(h):
            for x in range(w):
                # Координаты относительно центра
                dx = x - cx
                dy = y - cy

                # Преобразование в полярные координаты
                r = np.sqrt(dx**2 + dy**2)
                angle = np.arctan2(dy, dx)

                # Применяем искажение радиуса (сферическое)
                if r <= max_radius:
                    # Формула для сферической дисторсии
                    r_distorted = r * (1.0 - (r / max_radius)**2)
                else:
                    r_distorted = r

                # Преобразуем обратно в декартовы координаты
                x_src = int(cx + r_distorted * np.cos(angle))
                y_src = int(cy + r_distorted * np.sin(angle))

                # Проверяем границы
                if 0 <= x_src < w and 0 <= y_src < h:
                    result[y, x] = image[y_src, x_src]
                else:
                    result[y, x] = image[y, x]

        return result

    # ==================== УТИЛИТЫ ====================

    def reset_image(self):
        """Сбрасывает изображение к исходному."""
        if self.original_image is not None:
            self.current_image = self.original_image.copy()

    def get_current_image(self):
        """Возвращает текущее изображение."""
        return self.current_image

    def get_original_image(self):
        """Возвращает исходное изображение."""
        return self.original_image
