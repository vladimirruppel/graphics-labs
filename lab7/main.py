import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import os
import time

from image_scaler import ImageScaler
from test_image_generator import TestImageGenerator


class Application:
    """Главное приложение для масштабирования изображений."""

    def __init__(self, root):
        """
        Инициализация приложения.

        Args:
            root: главное окно Tkinter
        """
        self.root = root
        self.root.title("Масштабирование изображений (ЛР 7)")
        self.root.geometry("1600x900")
        self.root.minsize(1200, 700)

        # Процессоры
        self.scaler = ImageScaler()
        self.generator = TestImageGenerator()

        # Переменные для управления масштабом
        self.scale_var = tk.DoubleVar(value=1.0)
        self.scale_entry_var = tk.StringVar(value="1.0")
        self.image_type = tk.StringVar(value="circles")

        # PhotoImage объекты для Tkinter (необходимо хранить ссылки)
        self.original_photo = None
        self.bilinear_photo = None
        self.bicubic_photo = None

        # Сохраняем последние результаты интерполяции для refresh при zoom
        self.last_original = None
        self.last_bilinear = None
        self.last_bicubic = None

        # Метки для отображения времени
        self.bilinear_time_label = None
        self.bicubic_time_label = None

        # Метки для отображения размеров
        self.original_size_label = None
        self.result_size_label = None

        # Метка для отображения MSE
        self.mse_label = None

        # Zoom коэффициент для canvas
        self.canvas_zoom = 1.0

        # Сохраняем разницу между методами для отображения
        self.last_difference = None
        self.difference_photo = None

        # Создаем интерфейс
        self.create_widgets()

        # Загружаем тестовое изображение по умолчанию
        self.load_test_image()

    # ==================== СОЗДАНИЕ ИНТЕРФЕЙСА ====================

    def create_widgets(self):
        """Создание элементов пользовательского интерфейса."""
        # Главная панель
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # ==================== ПАНЕЛЬ УПРАВЛЕНИЯ (СЛЕВА) ====================

        control_frame = tk.Frame(main_frame, width=280)
        control_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))
        control_frame.pack_propagate(False)

        # Заголовок
        title_label = tk.Label(control_frame, text="УПРАВЛЕНИЕ", font=("Arial", 12, "bold"))
        title_label.pack(pady=(0, 10))

        # ========== ЗАГРУЗКА ИЗОБРАЖЕНИЯ ==========

        load_button = tk.Button(
            control_frame,
            text="Загрузить изображение",
            command=self.load_user_image,
            bg="#4CAF50",
            fg="white",
            font=("Arial", 10),
            padx=10,
            pady=5
        )
        load_button.pack(fill=tk.X, pady=5)

        reset_button = tk.Button(
            control_frame,
            text="Сброс",
            command=self.reset_image,
            font=("Arial", 10),
            padx=10,
            pady=5
        )
        reset_button.pack(fill=tk.X, pady=5)

        # Разделитель
        separator1 = tk.Frame(control_frame, height=2, bg="gray")
        separator1.pack(fill=tk.X, pady=10)

        # ========== ВЫБОР ТЕСТОВОГО ИЗОБРАЖЕНИЯ ==========

        test_label = tk.Label(control_frame, text="ТЕСТОВЫЕ ИЗОБРАЖЕНИЯ", font=("Arial", 11, "bold"))
        test_label.pack(anchor=tk.W, pady=(0, 5))

        image_types = [
            ("Окружности", "circles"),
            ("Кольца", "rings"),
            ("Линии", "lines"),
            ("Шахматная доска", "checkerboard"),
        ]

        for text, value in image_types:
            radio = tk.Radiobutton(
                control_frame,
                text=text,
                variable=self.image_type,
                value=value,
                command=self.load_test_image,
                font=("Arial", 10)
            )
            radio.pack(anchor=tk.W, pady=2)

        # Разделитель
        separator2 = tk.Frame(control_frame, height=2, bg="gray")
        separator2.pack(fill=tk.X, pady=10)

        # ========== УПРАВЛЕНИЕ МАСШТАБОМ ==========

        scale_label = tk.Label(control_frame, text="МАСШТАБ", font=("Arial", 11, "bold"))
        scale_label.pack(anchor=tk.W, pady=(0, 5))

        # Слайдер
        scale_slider = tk.Scale(
            control_frame,
            from_=0.1,
            to=4.0,
            resolution=0.05,
            variable=self.scale_var,
            orient=tk.HORIZONTAL,
            command=self.update_scale_from_slider,
            length=250
        )
        scale_slider.pack(fill=tk.X, pady=5)

        # Поле ввода точного значения
        entry_label = tk.Label(control_frame, text="Точное значение:", font=("Arial", 9))
        entry_label.pack(anchor=tk.W, pady=(5, 0))

        scale_entry = tk.Entry(
            control_frame,
            textvariable=self.scale_entry_var,
            width=15,
            font=("Arial", 10)
        )
        scale_entry.pack(fill=tk.X, pady=5)
        scale_entry.bind('<Return>', self.update_scale_from_entry)

        # Кнопка применения
        apply_button = tk.Button(
            control_frame,
            text="ПРИМЕНИТЬ",
            command=self.apply_scaling,
            bg="#2196F3",
            fg="white",
            font=("Arial", 11, "bold"),
            padx=10,
            pady=8
        )
        apply_button.pack(fill=tk.X, pady=10)

        # Разделитель
        separator3 = tk.Frame(control_frame, height=2, bg="gray")
        separator3.pack(fill=tk.X, pady=10)

        # ========== МЕТРИКИ ==========

        metrics_label = tk.Label(control_frame, text="МЕТРИКИ", font=("Arial", 11, "bold"))
        metrics_label.pack(anchor=tk.W, pady=(0, 5))

        self.bilinear_time_label = tk.Label(
            control_frame,
            text="Билинейная: -",
            font=("Arial", 9),
            fg="#666"
        )
        self.bilinear_time_label.pack(anchor=tk.W, pady=2)

        self.bicubic_time_label = tk.Label(
            control_frame,
            text="Бикубическая: -",
            font=("Arial", 9),
            fg="#666"
        )
        self.bicubic_time_label.pack(anchor=tk.W, pady=2)

        self.mse_label = tk.Label(
            control_frame,
            text="MSE: -",
            font=("Arial", 9),
            fg="#FF5722"
        )
        self.mse_label.pack(anchor=tk.W, pady=2)

        # Разделитель
        separator4 = tk.Frame(control_frame, height=2, bg="gray")
        separator4.pack(fill=tk.X, pady=10)

        # ========== РАЗМЕРЫ ИЗОБРАЖЕНИЙ ==========

        size_label = tk.Label(control_frame, text="РАЗМЕРЫ", font=("Arial", 11, "bold"))
        size_label.pack(anchor=tk.W, pady=(0, 5))

        self.original_size_label = tk.Label(
            control_frame,
            text="Исходное: -",
            font=("Arial", 9),
            fg="#666"
        )
        self.original_size_label.pack(anchor=tk.W, pady=2)

        self.result_size_label = tk.Label(
            control_frame,
            text="Результат: -",
            font=("Arial", 9),
            fg="#666"
        )
        self.result_size_label.pack(anchor=tk.W, pady=2)

        # ========== УПРАВЛЕНИЕ ZOOM ==========

        zoom_label = tk.Label(control_frame, text="ZOOM", font=("Arial", 11, "bold"))
        zoom_label.pack(anchor=tk.W, pady=(10, 5))

        zoom_frame = tk.Frame(control_frame)
        zoom_frame.pack(fill=tk.X, pady=5)

        tk.Button(zoom_frame, text="-", command=self.zoom_out, width=5).pack(side=tk.LEFT, padx=2)
        tk.Button(zoom_frame, text="100%", command=self.zoom_reset, width=8).pack(side=tk.LEFT, padx=2)
        tk.Button(zoom_frame, text="+", command=self.zoom_in, width=5).pack(side=tk.LEFT, padx=2)

        # ==================== ОБЛАСТЬ ОТОБРАЖЕНИЯ (СПРАВА) ====================

        display_frame = tk.Frame(main_frame)
        display_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Верхний ряд - исходное изображение и разница
        top_row = tk.Frame(display_frame)
        top_row.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        top_left = tk.LabelFrame(top_row, text="Исходное изображение", font=("Arial", 10, "bold"))
        top_left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 2))

        self.canvas_original = tk.Canvas(top_left, bg='white', highlightthickness=1)
        self.canvas_original.pack(fill=tk.BOTH, expand=True)

        top_right = tk.LabelFrame(top_row, text="Разница (Бикубич. - Билинейн.)", font=("Arial", 10, "bold"))
        top_right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(2, 0))

        self.canvas_difference = tk.Canvas(top_right, bg='white', highlightthickness=1)
        self.canvas_difference.pack(fill=tk.BOTH, expand=True)

        # Нижний ряд - результаты интерполяции
        bottom_frame = tk.Frame(display_frame)
        bottom_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Левый результат - билинейная интерполяция
        left_result = tk.LabelFrame(
            bottom_frame,
            text="Билинейная интерполяция",
            font=("Arial", 10, "bold")
        )
        left_result.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 2))

        self.canvas_bilinear = tk.Canvas(left_result, bg='white', highlightthickness=1)
        self.canvas_bilinear.pack(fill=tk.BOTH, expand=True)

        # Правый результат - бикубическая интерполяция
        right_result = tk.LabelFrame(
            bottom_frame,
            text="Бикубическая интерполяция",
            font=("Arial", 10, "bold")
        )
        right_result.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(2, 0))

        self.canvas_bicubic = tk.Canvas(right_result, bg='white', highlightthickness=1)
        self.canvas_bicubic.pack(fill=tk.BOTH, expand=True)

    # ==================== ЗАГРУЗКА ИЗОБРАЖЕНИЙ ====================

    def load_user_image(self):
        """Загрузка пользовательского изображения через диалог."""
        file_path = filedialog.askopenfilename(
            title="Загрузить изображение",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("Все файлы", "*.*")
            ]
        )

        if not file_path:
            return

        try:
            self.scaler.load_image(file_path)
            self.image_type.set("photo")  # Переключаемся на фотографию
            self.bilinear_photo = None
            self.bicubic_photo = None
            self.display_original()
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить изображение:\n{str(e)}")

    def load_test_image(self):
        """Загрузка/генерация тестового изображения по выбранному типу."""
        image_type = self.image_type.get()

        try:
            if image_type == "circles":
                image = self.generator.generate_circles(num_circles=7)
            elif image_type == "rings":
                image = self.generator.generate_rings(num_rings=4)
            elif image_type == "lines":
                image = self.generator.generate_lines(num_lines=10)
            elif image_type == "checkerboard":
                image = self.generator.generate_checkerboard(square_size=32)
            else:
                return  # Если выбрана загруженная фотография

            self.scaler.set_image(image)
            self.bilinear_photo = None
            self.bicubic_photo = None
            self.display_original()

        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить тестовое изображение:\n{str(e)}")

    def reset_image(self):
        """Сброс к исходному изображению."""
        if self.scaler.original_image is None:
            messagebox.showwarning("Предупреждение", "Сначала загрузите изображение")
            return

        self.scaler.current_image = self.scaler.original_image.copy()
        self.scale_var.set(1.0)
        self.scale_entry_var.set("1.0")
        self.bilinear_photo = None
        self.bicubic_photo = None
        self.display_original()

    # ==================== ОБРАБОТКА И ОТОБРАЖЕНИЕ ====================

    def apply_scaling(self):
        """Применение масштабирования обоими методами и сохранение результатов."""
        if self.scaler.current_image is None:
            messagebox.showwarning("Предупреждение", "Сначала загрузите изображение")
            return

        try:
            scale = self.scale_var.get()

            if scale <= 0:
                messagebox.showerror("Ошибка", "Масштаб должен быть больше 0")
                return

            # Получаем исходное изображение
            image = self.scaler.current_image

            # Применяем интерполяцию и измеряем время
            bilinear_result, bicubic_result, bilinear_time, bicubic_time = \
                self.scaler.compare_methods(image, scale)

            # Вычисляем MSE между методами
            mse_value, difference_image = self.scaler.compute_difference(bilinear_result, bicubic_result)

            # Обновляем метки времени и MSE
            self.bilinear_time_label.config(text=f"Билинейная: {bilinear_time:.3f} сек")
            self.bicubic_time_label.config(text=f"Бикубическая: {bicubic_time:.3f} сек")
            self.mse_label.config(text=f"MSE: {mse_value:.2f}")

            # Сохраняем результаты в папку с таймстампом
            try:
                result_dir = self.scaler.save_results(image, bilinear_result, bicubic_result)
                print(f"Results saved to: {result_dir}")
            except Exception as save_error:
                print(f"Warning: Could not save results: {save_error}")

            # Отображаем результаты
            self.display_images(image, bilinear_result, bicubic_result, difference_image)

        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось применить масштабирование:\n{str(e)}")

    def update_scale_from_slider(self, value):
        """Обновление поля ввода при изменении слайдера."""
        self.scale_entry_var.set(f"{float(value):.2f}")

    def update_scale_from_entry(self, event):
        """Обновление слайдера при вводе в поле (на Enter)."""
        try:
            value = float(self.scale_entry_var.get())
            if 0.1 <= value <= 4.0:
                self.scale_var.set(value)
            else:
                messagebox.showerror("Ошибка", "Масштаб должен быть от 0.1 до 4.0")
                self.scale_entry_var.set(f"{self.scale_var.get():.2f}")
        except ValueError:
            messagebox.showerror("Ошибка", "Введите число")
            self.scale_entry_var.set(f"{self.scale_var.get():.2f}")

    # ==================== ОТОБРАЖЕНИЕ НА CANVAS ====================

    def display_original(self):
        """Отображение исходного изображения."""
        if self.scaler.current_image is None:
            return

        self.display_on_canvas(self.canvas_original, self.scaler.current_image)

    def display_images(self, original, bilinear, bicubic, difference=None):
        """
        Отображение всех изображений и информации о размерах.

        Args:
            original: исходное изображение
            bilinear: результат билинейной интерполяции
            bicubic: результат бикубической интерполяции
            difference: карта разницы между методами (опционально)
        """
        # Сохраняем результаты для refresh при zoom
        self.last_original = original.copy()
        self.last_bilinear = bilinear.copy()
        self.last_bicubic = bicubic.copy()
        if difference is not None:
            self.last_difference = difference.copy()

        self.display_on_canvas(self.canvas_original, original)
        self.display_on_canvas(self.canvas_bilinear, bilinear)
        self.display_on_canvas(self.canvas_bicubic, bicubic)

        # Отображаем разницу если она предоставлена
        if difference is not None:
            self.display_on_canvas(self.canvas_difference, difference)

        # Обновляем информацию о размерах
        orig_h, orig_w = original.shape[:2]
        result_h, result_w = bilinear.shape[:2]

        self.original_size_label.config(text=f"Исходное: {orig_w}x{orig_h}")
        self.result_size_label.config(text=f"Результат: {result_w}x{result_h}")

    def display_on_canvas(self, canvas, image):
        """
        Отображение одного изображения на canvas с поддержкой zoom.

        Args:
            canvas: Tkinter canvas для отображения
            image: numpy array с изображением в RGB формате
        """
        # Получаем размеры canvas
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()

        if canvas_width <= 1 or canvas_height <= 1:
            # Canvas еще не инициализирован, используем размеры по умолчанию
            canvas_width = 400
            canvas_height = 300

        # Преобразуем numpy array в PIL Image
        if len(image.shape) == 3 and image.shape[2] == 3:  # RGB
            pil_image = Image.fromarray(image, mode='RGB')
        else:  # Grayscale
            pil_image = Image.fromarray(image, mode='L')

        # Применяем zoom
        if self.canvas_zoom > 1.0:
            # При zoom > 1.0 показываем увеличенный фрагмент (пиксели видны отчетливо)
            new_width = int(pil_image.width * self.canvas_zoom)
            new_height = int(pil_image.height * self.canvas_zoom)
            pil_image = pil_image.resize((new_width, new_height), Image.Resampling.NEAREST)
        else:
            # Масштабируем изображение для отображения в canvas
            pil_image.thumbnail((canvas_width - 10, canvas_height - 10), Image.Resampling.LANCZOS)

        # Преобразуем в PhotoImage для Tkinter
        photo = ImageTk.PhotoImage(pil_image)

        # Сохраняем ссылку на PhotoImage (важно для предотвращения сборки мусора)
        if canvas == self.canvas_original:
            self.original_photo = photo
        elif canvas == self.canvas_bilinear:
            self.bilinear_photo = photo
        elif canvas == self.canvas_bicubic:
            self.bicubic_photo = photo
        elif canvas == self.canvas_difference:
            self.difference_photo = photo

        # Очищаем canvas и добавляем изображение
        canvas.delete("all")

        # Отображаем изображение в центре canvas
        canvas.create_image(
            canvas_width // 2,
            canvas_height // 2,
            image=photo,
            anchor=tk.CENTER
        )

    # ==================== ZOOM УПРАВЛЕНИЕ ====================

    def zoom_in(self):
        """Увеличить масштаб."""
        self.canvas_zoom = min(self.canvas_zoom + 0.5, 10.0)
        self.refresh_display()

    def zoom_out(self):
        """Уменьшить масштаб."""
        self.canvas_zoom = max(self.canvas_zoom - 0.5, 0.5)
        self.refresh_display()

    def zoom_reset(self):
        """Сбросить масштаб на 100%."""
        self.canvas_zoom = 1.0
        self.refresh_display()

    def refresh_display(self):
        """Обновить отображение текущих изображений с новым zoom."""
        if self.last_original is not None and self.last_bilinear is not None:
            # Переотображаем сохраненные результаты с новым zoom
            self.display_on_canvas(self.canvas_original, self.last_original)
            self.display_on_canvas(self.canvas_bilinear, self.last_bilinear)
            self.display_on_canvas(self.canvas_bicubic, self.last_bicubic)
            if self.last_difference is not None:
                self.display_on_canvas(self.canvas_difference, self.last_difference)
        elif self.scaler.current_image is not None:
            # Если результатов нет, просто обновляем исходное изображение
            self.display_original()


def main():
    """Главная функция приложения."""
    root = tk.Tk()
    app = Application(root)
    root.mainloop()


if __name__ == "__main__":
    main()
