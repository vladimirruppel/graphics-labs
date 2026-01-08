import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import os
from image_processor import ImageProcessor


class ImageFilterApp:
    """Главное приложение для фильтрации изображений."""

    def __init__(self, root):
        """Инициализация приложения."""
        self.root = root
        self.root.title("Фильтрация изображений и подавление шумов (ЛР 6)")
        self.root.geometry("1600x900")

        # Процессор изображений
        self.processor = ImageProcessor()
        self.noisy_image = None
        self.base_image = None  # Изображение после применения фильтра шумоподавления

        # Текущие параметры
        self.current_filter = tk.StringVar(value="uniform")
        self.current_effect = tk.StringVar(value="none")
        self.kernel_size = tk.IntVar(value=5)
        self.sigma = tk.DoubleVar(value=1.0)
        self.noise_intensity = tk.DoubleVar(value=0.1)
        self.sharpness_strength = tk.DoubleVar(value=1.0)

        # Создаем интерфейс
        self.create_widgets()

        # Пытаемся загрузить изображение по умолчанию
        self.load_default_image()

    def create_widgets(self):
        """Создание элементов интерфейса."""
        # Главная панель
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # ==================== ПАНЕЛЬ УПРАВЛЕНИЯ ====================
        control_frame = tk.Frame(main_frame)
        control_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))

        tk.Label(control_frame, text="УПРАВЛЕНИЕ", font=("Arial", 12, "bold")).pack()

        # Загрузка изображения
        tk.Button(control_frame, text="Загрузить изображение", command=self.load_image).pack(fill=tk.X, pady=5)
        tk.Button(control_frame, text="Сброс", command=self.reset_image).pack(fill=tk.X, pady=5)

        # Разделитель
        tk.Frame(control_frame, height=2, bg="gray").pack(fill=tk.X, pady=10)

        # ========== ГЕНЕРАЦИЯ ШУМА ==========
        tk.Label(control_frame, text="ГЕНЕРАЦИЯ ШУМА", font=("Arial", 11, "bold")).pack()

        tk.Button(control_frame, text="Добавить импульсный шум",
                 command=self.add_salt_pepper_noise).pack(fill=tk.X, pady=2)

        tk.Button(control_frame, text="Добавить геометрический шум",
                 command=self.add_geometric_noise).pack(fill=tk.X, pady=2)

        tk.Label(control_frame, text="Интенсивность шума:").pack()
        tk.Scale(control_frame, from_=0, to=100, orient=tk.HORIZONTAL,
                variable=self.noise_intensity, command=lambda v: None).pack(fill=tk.X, pady=5)

        # Разделитель
        tk.Frame(control_frame, height=2, bg="gray").pack(fill=tk.X, pady=10)

        # ========== ФИЛЬТРЫ ШУМОПОДАВЛЕНИЯ ==========
        tk.Label(control_frame, text="ФИЛЬТРЫ", font=("Arial", 11, "bold")).pack()

        # Выбор фильтра
        filters = [
            ("Отключить фильтр", "none"),
            ("Равномерный фильтр", "uniform"),
            ("Фильтр Гаусса", "gaussian"),
            ("Медианный фильтр", "median"),
        ]

        for text, value in filters:
            tk.Radiobutton(control_frame, text=text, variable=self.current_filter,
                          value=value, command=self.update_preview).pack(anchor=tk.W)

        # Размер ядра
        tk.Label(control_frame, text="Размер ядра:").pack()
        tk.Scale(control_frame, from_=3, to=15, orient=tk.HORIZONTAL, variable=self.kernel_size,
                command=lambda v: self.update_preview()).pack(fill=tk.X, pady=5)

        # Сигма для Гаусса
        tk.Label(control_frame, text="Сигма (для Гаусса):").pack()
        tk.Scale(control_frame, from_=0.1, to=5.0, orient=tk.HORIZONTAL, variable=self.sigma,
                command=lambda v: self.update_preview(), resolution=0.1).pack(fill=tk.X, pady=5)

        # Разделитель
        tk.Frame(control_frame, height=2, bg="gray").pack(fill=tk.X, pady=10)

        # ========== ПОВЫШЕНИЕ РЕЗКОСТИ ==========
        tk.Label(control_frame, text="РЕЗКОСТЬ", font=("Arial", 11, "bold")).pack()

        sharpening_methods = [
            ("Стандартная резкость", "standard"),
            ("Агрессивная резкость", "aggressive"),
            ("Мягкая резкость", "subtle"),
            ("Unsharp Mask", "unsharp"),
        ]

        for text, method in sharpening_methods:
            tk.Button(control_frame, text=text,
                     command=lambda m=method: self.apply_sharpening_method(m)).pack(fill=tk.X, pady=2)

        tk.Label(control_frame, text="Сила эффекта:").pack()
        tk.Scale(control_frame, from_=0.1, to=10.0, orient=tk.HORIZONTAL, variable=self.sharpness_strength,
                resolution=0.1).pack(fill=tk.X, pady=5)

        # Разделитель
        tk.Frame(control_frame, height=2, bg="gray").pack(fill=tk.X, pady=10)

        # ========== СПЕЦЭФФЕКТЫ ==========
        tk.Label(control_frame, text="СПЕЦЭФФЕКТЫ", font=("Arial", 11, "bold")).pack()

        tk.Button(control_frame, text="Применить эффект Шара",
                 command=lambda: self.apply_effect("sphere")).pack(fill=tk.X, pady=2)

        # ==================== ОБЛАСТИ ОТОБРАЖЕНИЯ ====================
        display_frame = tk.Frame(main_frame)
        display_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Левая часть - исходное изображение
        left_frame = tk.Frame(display_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        tk.Label(left_frame, text="Исходное изображение", font=("Arial", 10, "bold")).pack()
        self.canvas_original = tk.Canvas(left_frame, bg="gray", height=400)
        self.canvas_original.pack(fill=tk.BOTH, expand=True)

        # Правая часть - результат фильтрации
        right_frame = tk.Frame(display_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))

        tk.Label(right_frame, text="Результат обработки", font=("Arial", 10, "bold")).pack()
        self.canvas_result = tk.Canvas(right_frame, bg="gray", height=400)
        self.canvas_result.pack(fill=tk.BOTH, expand=True)

    def load_image(self):
        """Загрузка изображения через диалог."""
        file_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")]
        )

        if file_path:
            try:
                self.processor.load_image(file_path)
                # Изменяем размер для удобства работы
                original = self.processor.get_original_image()
                resized = self.processor.resize_image(original, max_width=512, max_height=512)
                self.processor.original_image = resized
                self.processor.current_image = resized.copy()
                self.noisy_image = resized.copy()
                self.base_image = resized.copy()
                self.update_preview()
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось загрузить изображение:\n{str(e)}")

    def load_default_image(self):
        """Загрузка изображения по умолчанию (если существует)."""
        default_path = os.path.join(os.path.dirname(__file__), "Lenna.png")
        if os.path.exists(default_path):
            try:
                self.processor.load_image(default_path)
                original = self.processor.get_original_image()
                resized = self.processor.resize_image(original, max_width=512, max_height=512)
                self.processor.original_image = resized
                self.processor.current_image = resized.copy()
                self.noisy_image = resized.copy()
                self.base_image = resized.copy()
                self.update_preview()
            except Exception as e:
                print(f"Не удалось загрузить изображение по умолчанию: {e}")

    def reset_image(self):
        """Сброс изображения к исходному."""
        if self.processor.original_image is not None:
            self.noisy_image = self.processor.original_image.copy()
            self.base_image = self.processor.original_image.copy()
            self.processor.current_image = self.processor.original_image.copy()
            self.update_preview()

    def add_salt_pepper_noise(self):
        """Добавление импульсного шума."""
        if self.processor.original_image is None:
            messagebox.showwarning("Внимание", "Сначала загрузите изображение")
            return

        intensity = self.noise_intensity.get() / 100
        self.noisy_image = self.processor.add_salt_pepper_noise(
            self.processor.original_image, intensity=intensity)
        self.update_preview()

    def add_geometric_noise(self):
        """Добавление геометрического шума."""
        if self.processor.original_image is None:
            messagebox.showwarning("Внимание", "Сначала загрузите изображение")
            return

        # Используем noise_intensity для определения количества фигур (от 1 до 50)
        intensity = self.noise_intensity.get() / 100
        num_shapes = max(1, int(intensity * 50))

        self.noisy_image = self.processor.add_geometric_noise(
            self.processor.original_image, num_shapes=num_shapes)
        self.update_preview()

    def update_preview(self):
        """Обновление предпросмотра с текущим фильтром."""
        if self.noisy_image is None:
            return

        # Применяем выбранный фильтр
        filter_type = self.current_filter.get()
        kernel_size = self.kernel_size.get()
        if kernel_size % 2 == 0:
            kernel_size += 1

        if filter_type == "none":
            result = self.noisy_image.copy()
        elif filter_type == "uniform":
            result = self.processor.apply_uniform_filter(self.noisy_image, kernel_size)
        elif filter_type == "gaussian":
            sigma = self.sigma.get()
            result = self.processor.apply_gaussian_filter(self.noisy_image, kernel_size, sigma)
        elif filter_type == "median":
            result = self.processor.apply_median_filter(self.noisy_image, kernel_size)
        else:
            result = self.noisy_image.copy()

        # Сохраняем результат фильтра как базовое изображение
        # Это позволяет избежать накопления ошибок при повторном применении резкости
        self.base_image = result.copy()
        self.processor.current_image = result
        self.display_images(self.noisy_image, result)

    def apply_sharpening_method(self, method="standard"):
        """Применение фильтра повышения резкости выбранным методом."""
        if self.base_image is None:
            messagebox.showwarning("Внимание", "Сначала загрузите изображение")
            return

        strength = self.sharpness_strength.get()

        # ВАЖНО: Применяем резкость к base_image (результату фильтра шумоподавления),
        # а не к current_image. Это избегает накопления ошибок при повторном применении.
        # Каждое нажатие на кнопку резкости применяет эффект к одному и тому же базовому изображению,
        # а не к предыдущему результату резкости.
        result = self.processor.apply_sharpening(self.base_image, strength, method=method)
        self.processor.current_image = result
        self.display_images(self.noisy_image, result)

    def apply_sharpening(self):
        """Применение стандартного фильтра повышения резкости (для совместимости)."""
        self.apply_sharpening_method("standard")

    def apply_effect(self, effect_type):
        """Применение спецэффекта."""
        if self.base_image is None:
            messagebox.showwarning("Внимание", "Сначала загрузите изображение")
            return

        # Применяем эффект к base_image для консистентности
        if effect_type == "sphere":
            result = self.processor.apply_sphere_effect(self.base_image)
        else:
            result = self.base_image

        self.processor.current_image = result
        self.display_images(self.noisy_image, result)

    def display_images(self, image1, image2):
        """Отображение двух изображений рядом."""
        # Изображение слева (исходное/зашумленное)
        self.display_on_canvas(self.canvas_original, image1)
        # Изображение справа (результат)
        self.display_on_canvas(self.canvas_result, image2)

    def display_on_canvas(self, canvas, image):
        """Отображение изображения на canvas."""
        if image is None:
            return

        # Преобразуем изображение в PIL формат
        h, w = image.shape[:2]

        # Масштабируем изображение для отображения на canvas
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()

        if canvas_width < 2 or canvas_height < 2:
            # Canvas еще не инициализирован
            return

        scale = min(canvas_width / w, canvas_height / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        # Проверяем размерность изображения
        if len(image.shape) == 3:
            # RGB изображение
            pil_image = Image.fromarray(image.astype('uint8'), 'RGB')
        else:
            # Grayscale изображение
            pil_image = Image.fromarray(image.astype('uint8'), 'L')

        pil_image = pil_image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(pil_image)

        canvas.create_image(canvas_width//2, canvas_height//2, image=photo)
        canvas.image = photo  # Сохраняем ссылку


def main():
    """Главная функция."""
    root = tk.Tk()
    app = ImageFilterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
