import pygame
import numpy as np
import math

# --- Константы ---
SCREEN_WIDTH, SCREEN_HEIGHT = 1200, 800
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)

# --- Параметры камеры и проекции ---
FOV = math.pi / 2.5
NEAR_PLANE = 0.1
FAR_PLANE = 100
PROJECTION_MATRIX = np.zeros((4, 4))
aspect_ratio = SCREEN_HEIGHT / SCREEN_WIDTH
f = 1 / math.tan(FOV / 2)

PROJECTION_MATRIX[0, 0] = f * aspect_ratio
PROJECTION_MATRIX[1, 1] = f
PROJECTION_MATRIX[2, 2] = (FAR_PLANE + NEAR_PLANE) / (FAR_PLANE - NEAR_PLANE)
PROJECTION_MATRIX[3, 2] = -1.0
PROJECTION_MATRIX[2, 3] = (2 * NEAR_PLANE * FAR_PLANE) / (FAR_PLANE - NEAR_PLANE)

# --- Класс для 3D Объектов ---
class Object3D:
    def __init__(self, nodes, edges, color=WHITE):
        self.nodes = np.array([[*n, 1] for n in nodes])
        self.edges = edges
        self.color = color
        self.transform_matrix = np.identity(4)
        # Центр вычисляем один раз на основе исходных вершин
        self.center = np.mean(self.nodes[:, :3], axis=0)

    def apply_transform(self, matrix):
        """
        Применяет матрицу преобразования.
        """
        self.transform_matrix = self.transform_matrix @ matrix

# --- Функции для создания матриц преобразований (согласно теории) ---
def translation_matrix(dx, dy, dz):
    return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [dx, dy, dz, 1]])

def scale_matrix(sx, sy, sz):
    return np.array([[sx, 0, 0, 0], [0, sy, 0, 0], [0, 0, sz, 0], [0, 0, 0, 1]])

def rotation_matrix_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0, 0], [0, c, s, 0], [0, -s, c, 0], [0, 0, 0, 1]])

def rotation_matrix_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, -s, 0], [0, 1, 0, 0], [s, 0, c, 0], [0, 0, 0, 1]])

def rotation_matrix_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, s, 0, 0], [-s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

# --- Основная функция ---
def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("ЛР №1 Руппель")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 18)

    # --- Создание 3D объектов ---
    thickness = 0.3
    p_nodes_front = [
        (-0.2, -1, thickness/2), (0.2, -1, thickness/2), (0.2, 1, thickness/2), (-0.2, 1, thickness/2),
        (0.2, 1, thickness/2), (0.7, 1, thickness/2), (1, 0.7, thickness/2), (1, 0.3, thickness/2),
        (0.7, 0, thickness/2), (0.2, 0, thickness/2)
    ]
    p_nodes_back = [(x, y, z - thickness) for x, y, z in p_nodes_front]
    p_nodes_all = p_nodes_front + p_nodes_back
    num_front_nodes = len(p_nodes_front)
    edges_front = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9)]
    edges_back = [(s + num_front_nodes, e + num_front_nodes) for s, e in edges_front]
    edges_sides = [(i, i + num_front_nodes) for i in range(num_front_nodes)]
    p_edges_all = edges_front + edges_back + edges_sides
    p_object = Object3D(p_nodes_all, p_edges_all, WHITE)

    axis_nodes = [(0, 0, 0), (3, 0, 0), (0, 3, 0), (0, 0, 3)]
    axis_edges = [(0, 1), (0, 2), (0, 3)]
    axes = Object3D(axis_nodes, axis_edges)

    # --- Матрица вида (камеры) ---
    view_matrix = translation_matrix(-3, -3, -7) @ \
                  rotation_matrix_y(-math.pi / 8) @ \
                  rotation_matrix_x(math.pi / 8)

    # --- Переменные для управления ---
    move_speed = 0.1
    rotation_speed = 0.05
    scale_factor = 1.1

    is_animating = False
    animation_duration = 2.0
    animation_timer = 0.0
    anim_target_scale = np.array([1.5, 0.5, 2.0])
    # Сохраняем состояние трансформации до начала анимации
    transform_before_anim = np.identity(4)

    help_text = [
        "ЛР№1 Вариант 3: Анимированное масштабирование",
        "Управление:",
        "Перемещение: W/S/A/D/Q/E",
        "Вращение: Стрелки, Z/X",
        "Интерактивный масштаб: + / -",
        "Пробел: Анимация масштабирования",
        "R: Сброс"
    ]

    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT: running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE and not is_animating:
                    is_animating = True
                    animation_timer = 0.0
                    # Сохраняем текущую трансформацию перед началом анимации
                    transform_before_anim = p_object.transform_matrix.copy()
                if event.key == pygame.K_r:
                    p_object.transform_matrix = np.identity(4)
                    is_animating = False
                    
        keys = pygame.key.get_pressed()
        
        if keys[pygame.K_d]: p_object.apply_transform(translation_matrix(move_speed, 0, 0))
        if keys[pygame.K_a]: p_object.apply_transform(translation_matrix(-move_speed, 0, 0))
        if keys[pygame.K_w]: p_object.apply_transform(translation_matrix(0, 0, move_speed))
        if keys[pygame.K_s]: p_object.apply_transform(translation_matrix(0, 0, -move_speed))
        if keys[pygame.K_q]: p_object.apply_transform(translation_matrix(0, move_speed, 0))
        if keys[pygame.K_e]: p_object.apply_transform(translation_matrix(0, -move_speed, 0))

        # --- Логика для вращения и масштабирования вокруг своего центра ---
        center_homogeneous = np.array([*p_object.center, 1])
        current_center = center_homogeneous @ p_object.transform_matrix
        T_to_origin = translation_matrix(-current_center[0], -current_center[1], -current_center[2])
        T_back = translation_matrix(current_center[0], current_center[1], current_center[2])
        
        # Масштабирование
        if keys[pygame.K_PLUS] or keys[pygame.K_EQUALS]:
            S = scale_matrix(scale_factor, scale_factor, scale_factor)
            p_object.apply_transform(T_to_origin @ S @ T_back)
        if keys[pygame.K_MINUS]:
            S = scale_matrix(1/scale_factor, 1/scale_factor, 1/scale_factor)
            p_object.apply_transform(T_to_origin @ S @ T_back)
        
        # Вращение
        if keys[pygame.K_UP]: p_object.apply_transform(T_to_origin @ rotation_matrix_x(rotation_speed) @ T_back)
        if keys[pygame.K_DOWN]: p_object.apply_transform(T_to_origin @ rotation_matrix_x(-rotation_speed) @ T_back)
        if keys[pygame.K_LEFT]: p_object.apply_transform(T_to_origin @ rotation_matrix_y(rotation_speed) @ T_back)
        if keys[pygame.K_RIGHT]: p_object.apply_transform(T_to_origin @ rotation_matrix_y(-rotation_speed) @ T_back)
        if keys[pygame.K_z]: p_object.apply_transform(T_to_origin @ rotation_matrix_z(rotation_speed) @ T_back)
        if keys[pygame.K_x]: p_object.apply_transform(T_to_origin @ rotation_matrix_z(-rotation_speed) @ T_back)
        
        screen.fill(BLACK)

        # Анимация масштабирования относительно центра координат (0,0,0)
        if is_animating:
            animation_timer += dt
            progress = min(animation_timer / animation_duration, 1.0)
            # Cubic ease-out: замедление в конце анимации
            eased_progress = 1 - pow(1 - progress, 3)
            # Интерполяция масштабирования от [1,1,1] к целевым коэффициентам
            current_scale = 1.0 + (anim_target_scale - 1.0) * eased_progress
            # Применяем масштабирование относительно центра координат
            scale_anim = scale_matrix(current_scale[0], current_scale[1], current_scale[2])
            p_object.transform_matrix = transform_before_anim @ scale_anim

            if progress >= 1.0:
                is_animating = False
                # Фиксируем финальное состояние
                p_object.transform_matrix = transform_before_anim @ scale_matrix(
                    anim_target_scale[0], anim_target_scale[1], anim_target_scale[2]
                )

        # --- Проецирование и отрисовка ---
        view_projection_matrix = view_matrix @ PROJECTION_MATRIX.T

        # Отрисовка осей
        nodes_transformed_axes = axes.nodes @ view_projection_matrix
        for i, edge in enumerate(axes.edges):
            points = []
            for node_idx in edge:
                node = nodes_transformed_axes[node_idx]
                if node[3] > 0:
                    node_projected = node / node[3]
                    x = (node_projected[0] + 1) * 0.5 * SCREEN_WIDTH
                    y = (1 - (node_projected[1] + 1) * 0.5) * SCREEN_HEIGHT
                    points.append((x, y))
            if len(points) == 2:
                pygame.draw.line(screen, [RED, GREEN, BLUE][i], points[0], points[1], 2)

        # Отрисовка объекта 'P'
        nodes_transformed_p = p_object.nodes @ p_object.transform_matrix @ view_projection_matrix

        for edge in p_object.edges:
            points = []
            for node_idx in edge:
                node = nodes_transformed_p[node_idx]
                if node[3] > 0:
                    node_projected = node / node[3]
                    x = (node_projected[0] + 1) * 0.5 * SCREEN_WIDTH
                    y = (1 - (node_projected[1] + 1) * 0.5) * SCREEN_HEIGHT
                    points.append((x, y))
            if len(points) == 2:
                pygame.draw.line(screen, p_object.color, points[0], points[1], 2)

        # Отрисовка текста
        for i, line in enumerate(help_text):
            text_surface = font.render(line, True, WHITE)
            screen.blit(text_surface, (10, 10 + i * 22))

        pygame.display.flip()

    pygame.quit()

if __name__ == '__main__':
    main()
