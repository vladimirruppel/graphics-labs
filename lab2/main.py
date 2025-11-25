import pygame
import math
import sys
from collections import deque

# --- Константы и настройки ---
SCREEN_WIDTH, SCREEN_HEIGHT = 800, 600
BACKGROUND_COLOR = (20, 20, 40) # Темно-синий фон
MIN_WINDOW_SIZE = 4 # Минимальный размер окна для деления
STEP_EVENT = pygame.USEREVENT + 1  # Уникальный ID для события шага алгоритма
STEP_INTERVAL_MS = 20 # Интервал в миллисекундах
# STEP_INTERVAL_MS = 100 # Интервал в миллисекундах

# --- 1. Вспомогательные классы ---

class Vector3:
    """Простой класс для 3D-вектора/точки."""
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z

    def __repr__(self):
        return f"Vector3({self.x}, {self.y}, {self.z})"
    
    def __sub__(self, other):
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)

    def cross(self, other):
        return Vector3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x
        )
    
    def dot(self, other):
        return self.x * other.x + self.y * other.y + self.z * other.z
    
    def magnitude(self):
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    
    def normalize(self):
        mag = self.magnitude()
        if mag == 0: return Vector3(0,0,0)
        return Vector3(self.x / mag, self.y / mag, self.z / mag)

class Camera:
    """Камера для управления 3D -> 2D проекцией."""
    def __init__(self, z_pos=500, fov=256):
        self.z_pos = z_pos # Позиция камеры по Z
        self.fov = fov # Поле зрения (влияет на перспективу)

    def project(self, point3d):
        """Проецирует 3D точку на 2D экран."""
        # Коэффициент перспективы
        scale = self.fov / (self.fov + point3d.z)
        
        # Проецируем и центрируем
        screen_x = int(point3d.x * scale + SCREEN_WIDTH / 2)
        screen_y = int(-point3d.y * scale + SCREEN_HEIGHT / 2) # Y инвертирован в Pygame
        
        return (screen_x, screen_y)

# --- 2. Основной класс для полигонов ---

class Polygon3D:
    def __init__(self, vertices, color):
        self.vertices = vertices # Список Vector3
        self.color = color
        self.normal = self._calculate_normal()
        # Ax + By + Cz + D = 0
        self.plane_equation = self._calculate_plane_equation()
        self.projected_vertices = []

    def _calculate_normal(self):
        # Используем первые три вершины для вычисления нормали
        v1 = self.vertices[1] - self.vertices[0]
        v2 = self.vertices[2] - self.vertices[0]
        return v1.cross(v2).normalize()

    def _calculate_plane_equation(self):
        # A, B, C - это компоненты нормали
        A, B, C = self.normal.x, self.normal.y, self.normal.z
        # D = - (Ax0 + By0 + Cz0) для любой точки (x0, y0, z0) на плоскости
        D = -self.normal.dot(self.vertices[0])
        return A, B, C, D

    def get_depth(self, x, y):
        """Вычисляет Z-координату (глубину) для точки (x,y) на 2D-проекции полигона."""
        A, B, C, D = self.plane_equation
        if C == 0: # Полигон перпендикулярен экрану
            return float('-inf')
        # z = (-Ax - By - D) / C
        return (-A * x - B * y - D) / C

# --- 3. Класс алгоритма Варнока ---

class WarnockVisualizer:
    def __init__(self, screen, polygons, camera):
        self.screen = screen
        self.polygons = polygons
        self.camera = camera
        self.font = pygame.font.SysFont("monospace", 16)
        
        # Очередь окон для обработки: (pygame.Rect, список_индексов_полигонов)
        self.windows_to_process = deque()
        self.solved_areas = [] # Список (pygame.Rect, цвет)
        
        # Состояние для демонстрации
        self.current_window = None
        self.current_status = "Нажмите ПРОБЕЛ, чтобы начать"
        self.active_polygons = []

    def start(self):
        """Подготовка к запуску алгоритма."""
        # 1. Проецируем все вершины
        for p in self.polygons:
            p.projected_vertices = [self.camera.project(v) for v in p.vertices]

        # 2. Отсекаем нелицевые грани (back-face culling)
        # Вектор взгляда от полигона к камере примерно (0, 0, 1)
        view_vector = Vector3(0, 0, 1)
        visible_polygons = [p for p in self.polygons if p.normal.dot(view_vector) > 0]
        self.polygons = visible_polygons
        
        # 3. Добавляем в очередь начальное окно (весь экран)
        initial_window = pygame.Rect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT)
        all_poly_indices = list(range(len(self.polygons)))
        self.windows_to_process.append((initial_window, all_poly_indices))

    def step(self):
        """Выполняет один шаг алгоритма."""
        if not self.windows_to_process:
            self.current_status = "Алгоритм завершен!"
            self.current_window = None
            return

        # Берем следующее окно из очереди
        self.current_window, poly_indices = self.windows_to_process.popleft()
        
        # Получаем сами объекты полигонов для удобства
        self.active_polygons = [self.polygons[i] for i in poly_indices]
        
        # Основная логика: классификация и обработка
        self._classify_and_process_window(self.current_window, poly_indices)

    def _classify_and_process_window(self, window, poly_indices):
        # Если окно стало слишком маленьким, решаем тривиально
        if window.width <= MIN_WINDOW_SIZE or window.height <= MIN_WINDOW_SIZE:
            self._solve_by_pixel(window)
            return

        inside, intersecting, surrounding = [], [], []
        
        for i in poly_indices:
            poly = self.polygons[i]
            relation = self._get_polygon_window_relation(poly, window)
            if relation == "INSIDE":
                inside.append(i)
            elif relation == "INTERSECTING":
                intersecting.append(i)
            elif relation == "SURROUNDING":
                surrounding.append(i)

        # --- Проверка на тривиальные случаи ---
        
        # 1. Нет полигонов в окне
        if not inside and not intersecting and not surrounding:
            self.current_status = f"ТРИВИАЛЬНО: Окно пустое. Заливка фоном."
            self.solved_areas.append((window, BACKGROUND_COLOR))
            return
        
        # 2. Один окружающий полигон
        if len(surrounding) == 1 and not inside and not intersecting:
            poly_index = surrounding[0]
            poly = self.polygons[poly_index]
            self.current_status = f"ТРИВИАЛЬНО: Один окружающий полигон. Заливка цветом."
            self.solved_areas.append((window, poly.color))
            return

        # --- Если случай сложный, делим окно ---
        self.current_status = f"СЛОЖНО: {len(poly_indices)} полигонов. Деление окна."
        self._subdivide_window(window, poly_indices)

    def _solve_by_pixel(self, window):
        """Определяет цвет для маленького окна (пикселя)."""
        center_x, center_y = window.center
        
        closest_poly = None
        max_depth = float('-inf')

        for poly in self.active_polygons:
            if is_point_in_polygon((center_x, center_y), poly.projected_vertices):
                # Возьмем Z-координату центра масс полигона как глубину
                avg_z = sum(v.z for v in poly.vertices) / len(poly.vertices)
                
                if avg_z > max_depth:
                    max_depth = avg_z
                    closest_poly = poly
        
        if closest_poly:
            self.current_status = "ТРИВИАЛЬНО: Предел рекурсии. Найден ближайший полигон."
            self.solved_areas.append((window, closest_poly.color))
        else:
            self.current_status = "ТРИВИАЛЬНО: Предел рекурсии. Пустая область."
            self.solved_areas.append((window, BACKGROUND_COLOR))

    def _subdivide_window(self, window, parent_poly_indices):
        """Делит окно на 4 квадранта и добавляет их в очередь."""
        x, y = window.left, window.top
        w, h = window.width / 2, window.height / 2
        
        if w < 1 or h < 1: return # Предотвращаем бесконечное деление

        quadrants = [
            pygame.Rect(x, y, w, h),
            pygame.Rect(x + w, y, w, h),
            pygame.Rect(x, y + h, w, h),
            pygame.Rect(x + w, y + h, w, h),
        ]
        
        # Добавляем в начало очереди, чтобы обработка шла вглубь (LIFO-like)
        for quad in reversed(quadrants):
            # Оптимизация: для каждого квадранта находим только релевантные полигоны
            active_indices_for_quad = []
            for i in parent_poly_indices:
                poly = self.polygons[i]
                # Полигон активен, если он не находится полностью снаружи окна
                if self._get_polygon_window_relation(poly, quad) != "OUTSIDE":
                    active_indices_for_quad.append(i)
            
            self.windows_to_process.appendleft((quad, active_indices_for_quad))

    def _get_polygon_window_relation(self, poly, window):
        """Определяет отношение 2D-проекции полигона к окну."""
        points = poly.projected_vertices
        
        # 1. Проверим, сколько вершин полигона внутри и снаружи окна
        points_inside = [p for p in points if window.collidepoint(p)]
        
        # Случай 1: Все вершины полигона внутри окна.
        # Это однозначно означает, что полигон "INSIDE".
        if len(points_inside) == len(points):
            return "INSIDE"

        # 2. Проверим пересечение ребер с границами окна.
        # Это самый надежный способ найти "INTERSECTING" полигоны.
        for i in range(len(points)):
            p1 = points[i]
            p2 = points[(i + 1) % len(points)]
            if window.clipline(p1, p2):
                return "INTERSECTING"
                
        # 3. Если ребра не пересекаются, остались два случая:
        # - Полигон полностью снаружи ("OUTSIDE")
        # - Полигон полностью окружает окно ("SURROUNDING")
        
        # Если хоть одна вершина была внутри (но не все), но при этом нет пересечений ребер
        # (что почти невозможно, но для полноты логики), это тоже пересечение.
        if points_inside:
            return "INTERSECTING"

        # 4. Если мы дошли сюда, значит, ни одна вершина не внутри и ребра не пересекаются.
        # Проверяем, находится ли центр окна внутри полигона. Если да - это "SURROUNDING".
        if is_point_in_polygon(window.center, points):
            return "SURROUNDING"

        # 5. Если ничего из вышеперечисленного не подошло, полигон точно "OUTSIDE".
        return "OUTSIDE"

    def draw(self):
        """Отрисовывает текущее состояние алгоритма."""
        self.screen.fill(BACKGROUND_COLOR)
        
        # 1. Рисуем решенные области
        for rect, color in self.solved_areas:
            pygame.draw.rect(self.screen, color, rect)

        # 2. Рисуем каркасы всех полигонов для контекста
        for poly in self.polygons:
            pygame.draw.polygon(self.screen, (100, 100, 100), poly.projected_vertices, 1)

        # 3. Выделяем активные полигоны для текущего окна
        for poly in self.active_polygons:
            pygame.draw.polygon(self.screen, (255, 255, 0), poly.projected_vertices, 2)
            
        # 4. Выделяем текущее окно
        if self.current_window:
            pygame.draw.rect(self.screen, (255, 0, 0), self.current_window, 2)
            
        # 5. Выводим статус
        status_text = self.font.render(self.current_status, True, (255, 255, 255))
        self.screen.blit(status_text, (10, 10))
        
        if self.current_window:
            window_info = f"Окно: {self.current_window}"
            info_text = self.font.render(window_info, True, (255, 255, 255))
            self.screen.blit(info_text, (10, 30))


# --- 4. Функции-помощники ---

# def generate_polygons():
#     """Создает сцену из 5 полигонов."""
#     polygons = []
    
#     # Большой зеленый пол
#     polygons.append(Polygon3D([
#         Vector3(-200, -100, -50), Vector3(200, -100, -50),
#         Vector3(200, -100, 250), Vector3(-200, -100, 250)
#     ], (0, 100, 0)))

#     # Красный квадрат стоит на полу
#     polygons.append(Polygon3D([
#         Vector3(-100, -100, 50), Vector3(0, -100, 50),
#         Vector3(0, 0, 50), Vector3(-100, 0, 50)
#     ], (200, 0, 0)))

#     # Синий треугольник, парящий спереди
#     polygons.append(Polygon3D([
#         Vector3(50, 50, 150), Vector3(150, 50, 150), Vector3(100, 150, 150)
#     ], (0, 0, 200)))
    
#     # Желтый прямоугольник, пронзающий красный
#     polygons.append(Polygon3D([
#         Vector3(-50, -50, 0), Vector3(-50, -50, 100),
#         Vector3(-50, 50, 100), Vector3(-50, 50, 0)
#     ], (255, 200, 0)))

#     # Фиолетовый шестиугольник далеко
#     polygons.append(Polygon3D([
#         Vector3(100, -100, -40), Vector3(150, -80, -40), Vector3(150, -20, -40),
#         Vector3(100, 0, -40), Vector3(50, -20, -40), Vector3(50, -80, -40)
#     ], (150, 0, 150)))
    
#     return polygons

def generate_polygons():
    """Создает сцену из 5 полигонов."""
    polygons = []

    # Зеленый 
    polygons.append(Polygon3D([
        Vector3(-200, -100, -50), Vector3(200, -100, -50),
        Vector3(200, -100, 250), Vector3(-200, -100, 250)
    ], (0, 100, 0)))

    # Красный квадрат
    polygons.append(Polygon3D([
        Vector3(-100, -100, 50), Vector3(0, -100, 50),
        Vector3(0, 0, 50), Vector3(-100, 0, 50)
    ], (200, 0, 0)))

    # Синий треугольник
    polygons.append(Polygon3D([
        Vector3(50, 50, 150), Vector3(150, 50, 150), Vector3(100, 150, 150)
    ], (0, 0, 200)))

    # Желтый прямоугольник
    polygons.append(Polygon3D([
        Vector3(-50, -50, 0), Vector3(-50, -50, 100),
        Vector3(-50, 50, 100), Vector3(-50, 50, 0)
    ], (255, 200, 0)))

    # Фиолетовый прямоугольник
    polygons.append(Polygon3D([
        Vector3(-80, -100, 30), Vector3(20, -100, 30),
        Vector3(20, 50, 80), Vector3(-80, 50, 80)
    ], (150, 0, 150)))

    return polygons

def is_point_in_polygon(point, polygon_vertices):
    """Проверяет, находится ли точка внутри 2D-полигона (метод лучей)."""
    x, y = point
    n = len(polygon_vertices)
    inside = False
    
    p1x, p1y = polygon_vertices[0]
    for i in range(n + 1):
        p2x, p2y = polygon_vertices[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
        
    return inside

# --- 5. Основной цикл ---

def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Визуализация алгоритма Варнока (Нажмите ПРОБЕЛ)")
    clock = pygame.time.Clock()

    polygons = generate_polygons()
    camera = Camera()
    visualizer = WarnockVisualizer(screen, polygons, camera)
    visualizer.start()

    is_running_automatically = False

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            # 1. Обрабатываем событие от нашего таймера
            elif event.type == STEP_EVENT:
                # Проверяем, есть ли еще окна для обработки
                if visualizer.windows_to_process:
                    visualizer.step()
                else:
                    # Если работа закончена, отключаем таймер (0 мс)
                    pygame.time.set_timer(STEP_EVENT, 0)
                    is_running_automatically = False # Сбрасываем флаг

            # 2. Обрабатываем нажатия клавиш
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                    running = False
                
                # По пробелу запускаем автоматический режим, если он еще не запущен
                if event.key == pygame.K_SPACE:
                    if not is_running_automatically and visualizer.windows_to_process:
                        print("Запуск автоматического выполнения...")
                        # Делаем первый шаг сразу, чтобы не было задержки
                        visualizer.step() 
                        is_running_automatically = True
                        # Включаем таймер, который будет вызывать STEP_EVENT каждые N мс
                        pygame.time.set_timer(STEP_EVENT, STEP_INTERVAL_MS)

        visualizer.draw()
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()

if __name__ == '__main__':
    main()
