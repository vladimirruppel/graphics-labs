import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


class ImageProcessor:
    """Класс для обработки изображений"""

    def __init__(self):
        self.original_image = None
        self.current_image = None
        self.selected_region = None  # (x1, y1, x2, y2)

    def load_image(self, path):
        """Загрузка изображения"""
        self.original_image = cv2.imread(path)
        self.original_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
        self.current_image = self.original_image.copy()
        self.selected_region = None
        return self.current_image

    def reset_image(self):
        """Сброс к исходному изображению"""
        if self.original_image is not None:
            self.current_image = self.original_image.copy()
            self.selected_region = None

    def get_working_image(self):
        """Получить изображение для обработки (выделенный регион или всё)"""
        if self.selected_region:
            x1, y1, x2, y2 = self.selected_region
            return self.current_image[y1:y2, x1:x2].copy()
        return self.current_image.copy()

    def apply_to_region(self, processed_region):
        """Применить обработанный регион к текущему изображению"""
        if self.selected_region:
            x1, y1, x2, y2 = self.selected_region
            self.current_image[y1:y2, x1:x2] = processed_region
        else:
            self.current_image = processed_region

    def calculate_brightness(self, img):
        """Вычисление яркости по формуле Y = 0.299R + 0.5876G + 0.114B"""
        return 0.299 * img[:, :, 0] + 0.5876 * img[:, :, 1] + 0.114 * img[:, :, 2]

    def get_histograms(self):
        """Построение гистограмм для R, G, B и яркости"""
        img = self.get_working_image()

        hist_r = cv2.calcHist([img], [0], None, [256], [0, 256])
        hist_g = cv2.calcHist([img], [1], None, [256], [0, 256])
        hist_b = cv2.calcHist([img], [2], None, [256], [0, 256])

        brightness = self.calculate_brightness(img).astype(np.uint8)
        hist_y = cv2.calcHist([brightness], [0], None, [256], [0, 256])

        return hist_r, hist_g, hist_b, hist_y

    def adjust_brightness(self, delta):
        """Преобразование яркости: R' = R + Δ, G' = G + Δ, B' = B + Δ"""
        img = self.get_working_image()
        result = np.clip(img.astype(np.int16) + delta, 0, 255).astype(np.uint8)
        self.apply_to_region(result)
        return self.current_image

    def adjust_contrast(self, k):
        """
        Преобразование контрастности:
        R' = k * (R - R_avg) + R_avg
        где k - коэффициент контрастности
        """
        img = self.get_working_image()

        r_avg = np.mean(img[:, :, 0])
        g_avg = np.mean(img[:, :, 1])
        b_avg = np.mean(img[:, :, 2])

        result = img.astype(np.float32)
        result[:, :, 0] = k * (result[:, :, 0] - r_avg) + r_avg
        result[:, :, 1] = k * (result[:, :, 1] - g_avg) + g_avg
        result[:, :, 2] = k * (result[:, :, 2] - b_avg) + b_avg

        result = np.clip(result, 0, 255).astype(np.uint8)
        self.apply_to_region(result)
        return self.current_image

    def binarize_fixed(self, threshold):
        """Бинаризация с фиксированным порогом"""
        img = self.get_working_image()
        brightness = self.calculate_brightness(img).astype(np.uint8)
        _, binary = cv2.threshold(brightness, threshold, 255, cv2.THRESH_BINARY)
        result = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
        self.apply_to_region(result)
        return self.current_image

    def binarize_adaptive(self):
        """Бинаризация с адаптивным порогом"""
        img = self.get_working_image()
        brightness = self.calculate_brightness(img).astype(np.uint8)
        binary = cv2.adaptiveThreshold(
            brightness, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        result = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
        self.apply_to_region(result)
        return self.current_image

    def binarize_otsu(self):
        """Бинаризация методом Оцу"""
        img = self.get_working_image()
        brightness = self.calculate_brightness(img).astype(np.uint8)
        _, binary = cv2.threshold(brightness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        result = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
        self.apply_to_region(result)
        return self.current_image

    def to_grayscale(self):
        """Переход к оттенкам серого"""
        img = self.get_working_image()
        brightness = self.calculate_brightness(img).astype(np.uint8)
        result = cv2.cvtColor(brightness, cv2.COLOR_GRAY2RGB)
        self.apply_to_region(result)
        return self.current_image

    def to_negative(self):
        """Получение негатива: R' = 255 - R, G' = 255 - G, B' = 255 - B"""
        img = self.get_working_image()
        result = 255 - img
        self.apply_to_region(result)
        return self.current_image

    def equalize_histogram(self):
        """Выравнивание гистограммы в пространстве YUV"""
        img = self.get_working_image()

        # Преобразование RGB -> YUV
        img_yuv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)

        # Выравнивание канала Y
        img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])

        # Обратное преобразование YUV -> RGB
        result = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)

        self.apply_to_region(result)
        return self.current_image


class ScrollableFrame(ttk.Frame):
    """Скроллируемый фрейм для элементов управления"""

    def __init__(self, container, *args, **kwargs):
        super().__init__(container, *args, **kwargs)

        # Создаем Canvas и Scrollbar
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = ttk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )

        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Привязка колеса мыши
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind_all("<Button-4>", self._on_mousewheel)
        self.canvas.bind_all("<Button-5>", self._on_mousewheel)

    def _on_mousewheel(self, event):
        """Обработка прокрутки колесом мыши"""
        if event.num == 5 or event.delta < 0:
            self.canvas.yview_scroll(1, "units")
        elif event.num == 4 or event.delta > 0:
            self.canvas.yview_scroll(-1, "units")


class Application:
    """Главный класс приложения"""

    def __init__(self, root):
        self.root = root
        self.root.title("ЛР №5 - Коррекция фотоизображения")
        self.root.geometry("1400x900")

        self.processor = ImageProcessor()
        self.photo = None
        self.selection_start = None

        self.setup_ui()

    def setup_ui(self):
        """Создание пользовательского интерфейса"""
        # Основной контейнер с разделением
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Левая панель - изображение
        left_frame = ttk.Frame(main_paned)
        main_paned.add(left_frame, weight=3)

        # Canvas для изображения
        canvas_frame = ttk.LabelFrame(left_frame, text="Изображение")
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.canvas = tk.Canvas(canvas_frame, bg='white')
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Привязка событий мыши для выделения
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)

        # Правая панель - управление и гистограммы
        right_frame = ttk.Frame(main_paned)
        main_paned.add(right_frame, weight=2)

        # Гистограммы
        hist_frame = ttk.LabelFrame(right_frame, text="Гистограммы")
        hist_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.fig = Figure(figsize=(6, 6), dpi=80)
        self.canvas_hist = FigureCanvasTkAgg(self.fig, master=hist_frame)
        self.canvas_hist.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Панель управления со скроллингом
        control_outer = ttk.LabelFrame(right_frame, text="Управление")
        control_outer.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        scrollable = ScrollableFrame(control_outer)
        scrollable.pack(fill=tk.BOTH, expand=True)
        control_frame = scrollable.scrollable_frame

        # Кнопки загрузки и сброса
        btn_frame = ttk.Frame(control_frame)
        btn_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Button(btn_frame, text="Загрузить изображение",
                   command=self.load_image).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Сбросить",
                   command=self.reset_image).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="Снять выделение",
                   command=self.clear_selection).pack(side=tk.LEFT, padx=2)

        # Яркость
        brightness_frame = ttk.LabelFrame(control_frame, text="Яркость")
        brightness_frame.pack(fill=tk.X, padx=5, pady=5)

        self.brightness_var = tk.IntVar(value=0)
        self.brightness_label = ttk.Label(brightness_frame, text="0")
        self.brightness_label.pack()

        brightness_scale = ttk.Scale(
            brightness_frame, from_=-255, to=255,
            variable=self.brightness_var, orient=tk.HORIZONTAL,
            command=lambda v: self.update_brightness_label()
        )
        brightness_scale.pack(fill=tk.X, padx=5)

        ttk.Button(brightness_frame, text="Применить",
                   command=self.apply_brightness).pack(pady=2)

        # Контрастность
        contrast_frame = ttk.LabelFrame(control_frame, text="Контрастность (%)")
        contrast_frame.pack(fill=tk.X, padx=5, pady=5)

        self.contrast_var = tk.DoubleVar(value=100)
        self.contrast_label = ttk.Label(contrast_frame, text="100")
        self.contrast_label.pack()

        contrast_scale = ttk.Scale(
            contrast_frame, from_=10, to=100000000,
            variable=self.contrast_var, orient=tk.HORIZONTAL,
            command=lambda v: self.update_contrast_label()
        )
        contrast_scale.pack(fill=tk.X, padx=5)

        ttk.Button(contrast_frame, text="Применить",
                   command=self.apply_contrast).pack(pady=2)

        # Бинаризация
        binary_frame = ttk.LabelFrame(control_frame, text="Бинаризация")
        binary_frame.pack(fill=tk.X, padx=5, pady=5)

        self.binary_method = tk.StringVar(value="fixed")
        ttk.Radiobutton(binary_frame, text="Фиксированный порог",
                        variable=self.binary_method, value="fixed").pack(anchor=tk.W)
        ttk.Radiobutton(binary_frame, text="Адаптивный порог",
                        variable=self.binary_method, value="adaptive").pack(anchor=tk.W)
        ttk.Radiobutton(binary_frame, text="Метод Оцу",
                        variable=self.binary_method, value="otsu").pack(anchor=tk.W)

        self.threshold_var = tk.IntVar(value=128)
        threshold_label_frame = ttk.Frame(binary_frame)
        threshold_label_frame.pack(fill=tk.X, padx=5)
        ttk.Label(threshold_label_frame, text="Порог:").pack(side=tk.LEFT)
        self.threshold_label = ttk.Label(threshold_label_frame, text="128")
        self.threshold_label.pack(side=tk.LEFT, padx=5)

        threshold_scale = ttk.Scale(
            binary_frame, from_=0, to=255,
            variable=self.threshold_var, orient=tk.HORIZONTAL,
            command=lambda v: self.update_threshold_label()
        )
        threshold_scale.pack(fill=tk.X, padx=5)

        ttk.Button(binary_frame, text="Применить бинаризацию",
                   command=self.apply_binarization).pack(pady=2)

        # Цветность
        color_frame = ttk.LabelFrame(control_frame, text="Изменение цветности")
        color_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Button(color_frame, text="Оттенки серого",
                   command=self.apply_grayscale).pack(fill=tk.X, pady=2)
        ttk.Button(color_frame, text="Негатив",
                   command=self.apply_negative).pack(fill=tk.X, pady=2)
        ttk.Button(color_frame, text="Выровнять гистограмму",
                   command=self.apply_equalize).pack(fill=tk.X, pady=2)

    def update_brightness_label(self):
        """Обновление метки яркости"""
        self.brightness_label.config(text=str(self.brightness_var.get()))

    def update_contrast_label(self):
        """Обновление метки контрастности"""
        self.contrast_label.config(text=str(int(self.contrast_var.get())))

    def update_threshold_label(self):
        """Обновление метки порога"""
        self.threshold_label.config(text=str(self.threshold_var.get()))

    def load_image(self):
        """Загрузка изображения"""
        file_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff")]
        )

        if file_path:
            try:
                self.processor.load_image(file_path)
                self.display_image()
                self.update_histograms()
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось загрузить изображение:\n{str(e)}")

    def reset_image(self):
        """Сброс изображения"""
        self.processor.reset_image()
        self.display_image()
        self.update_histograms()

    def display_image(self):
        """Отображение изображения на canvas"""
        if self.processor.current_image is None:
            return

        img = self.processor.current_image.copy()

        # Отрисовка выделенной области
        if self.processor.selected_region:
            x1, y1, x2, y2 = self.processor.selected_region
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

        # Масштабирование под размер canvas
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()

        if canvas_width > 1 and canvas_height > 1:
            img_h, img_w = img.shape[:2]
            scale = min(canvas_width / img_w, canvas_height / img_h)

            new_w = int(img_w * scale)
            new_h = int(img_h * scale)

            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Конвертация в PhotoImage
        img_pil = Image.fromarray(img)
        self.photo = ImageTk.PhotoImage(image=img_pil)

        # Отображение
        self.canvas.delete("all")
        self.canvas.create_image(
            canvas_width // 2 if canvas_width > 1 else 0,
            canvas_height // 2 if canvas_height > 1 else 0,
            image=self.photo, anchor=tk.CENTER
        )

    def update_histograms(self):
        """Обновление гистограмм"""
        if self.processor.current_image is None:
            return

        hist_r, hist_g, hist_b, hist_y = self.processor.get_histograms()

        self.fig.clear()

        # Создаем сетку 2x2 для гистограмм
        ax1 = self.fig.add_subplot(2, 2, 1)
        ax1.plot(hist_r, color='red')
        ax1.set_title('Красный канал', fontsize=8)
        ax1.set_xlim([0, 256])

        ax2 = self.fig.add_subplot(2, 2, 2)
        ax2.plot(hist_g, color='green')
        ax2.set_title('Зеленый канал', fontsize=8)
        ax2.set_xlim([0, 256])

        ax3 = self.fig.add_subplot(2, 2, 3)
        ax3.plot(hist_b, color='blue')
        ax3.set_title('Синий канал', fontsize=8)
        ax3.set_xlim([0, 256])

        ax4 = self.fig.add_subplot(2, 2, 4)
        ax4.plot(hist_y, color='gray')
        ax4.set_title('Яркость', fontsize=8)
        ax4.set_xlim([0, 256])

        self.fig.tight_layout()
        self.canvas_hist.draw()

    def apply_brightness(self):
        """Применить изменение яркости"""
        if self.processor.current_image is None:
            return

        delta = self.brightness_var.get()
        self.processor.adjust_brightness(delta)
        self.display_image()
        self.update_histograms()

    def apply_contrast(self):
        """Применить изменение контрастности"""
        if self.processor.current_image is None:
            return

        k = self.contrast_var.get() / 100.0
        self.processor.adjust_contrast(k)
        self.display_image()
        self.update_histograms()

    def apply_binarization(self):
        """Применить бинаризацию"""
        if self.processor.current_image is None:
            return

        method = self.binary_method.get()

        if method == "fixed":
            threshold = self.threshold_var.get()
            self.processor.binarize_fixed(threshold)
        elif method == "adaptive":
            self.processor.binarize_adaptive()
        elif method == "otsu":
            self.processor.binarize_otsu()

        self.display_image()
        self.update_histograms()

    def apply_grayscale(self):
        """Применить оттенки серого"""
        if self.processor.current_image is None:
            return

        self.processor.to_grayscale()
        self.display_image()
        self.update_histograms()

    def apply_negative(self):
        """Применить негатив"""
        if self.processor.current_image is None:
            return

        self.processor.to_negative()
        self.display_image()
        self.update_histograms()

    def apply_equalize(self):
        """Применить выравнивание гистограммы"""
        if self.processor.current_image is None:
            return

        self.processor.equalize_histogram()
        self.display_image()
        self.update_histograms()

    def on_mouse_down(self, event):
        """Начало выделения области"""
        if self.processor.current_image is None:
            return

        # Получаем реальные координаты на изображении
        self.selection_start = (event.x, event.y)

    def on_mouse_drag(self, event):
        """Перемещение при выделении"""
        if self.selection_start is None or self.processor.current_image is None:
            return

        # Отрисовка временного прямоугольника
        x1, y1 = self.selection_start
        self.canvas.delete("selection")
        self.canvas.create_rectangle(
            x1, y1, event.x, event.y,
            outline='blue', width=2, tags="selection"
        )

    def on_mouse_up(self, event):
        """Завершение выделения"""
        if self.selection_start is None or self.processor.current_image is None:
            return

        x1, y1 = self.selection_start
        x2, y2 = event.x, event.y

        # Убеждаемся что x1 < x2 и y1 < y2
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1

        # Конвертируем координаты canvas в координаты изображения
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()

        img_h, img_w = self.processor.current_image.shape[:2]
        scale = min(canvas_width / img_w, canvas_height / img_h)

        displayed_w = int(img_w * scale)
        displayed_h = int(img_h * scale)

        offset_x = (canvas_width - displayed_w) // 2
        offset_y = (canvas_height - displayed_h) // 2

        # Преобразуем координаты
        img_x1 = int((x1 - offset_x) / scale)
        img_y1 = int((y1 - offset_y) / scale)
        img_x2 = int((x2 - offset_x) / scale)
        img_y2 = int((y2 - offset_y) / scale)

        # Ограничиваем координаты размерами изображения
        img_x1 = max(0, min(img_x1, img_w))
        img_y1 = max(0, min(img_y1, img_h))
        img_x2 = max(0, min(img_x2, img_w))
        img_y2 = max(0, min(img_y2, img_h))

        # Проверяем что область не пустая
        if img_x2 - img_x1 > 5 and img_y2 - img_y1 > 5:
            self.processor.selected_region = (img_x1, img_y1, img_x2, img_y2)
            self.display_image()

        self.selection_start = None

    def clear_selection(self):
        """Снять выделение"""
        self.processor.selected_region = None
        self.canvas.delete("selection")
        self.display_image()


def main():
    root = tk.Tk()
    app = Application(root)
    root.mainloop()


if __name__ == "__main__":
    main()
