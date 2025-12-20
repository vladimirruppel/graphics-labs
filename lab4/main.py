import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import numpy as np
from PIL import Image
import math


WIDTH, HEIGHT = 1280, 720
FPS = 165


class Camera:
    def __init__(self):
        self.position = np.array([0.0, 2.5, 2.0])
        self.yaw = -90.0
        self.pitch = -15.0
        self.speed = 5.0
        self.sensitivity = 0.1

    def get_front(self):
        front = np.array([
            math.cos(math.radians(self.yaw)) * math.cos(math.radians(self.pitch)),
            math.sin(math.radians(self.pitch)),
            math.sin(math.radians(self.yaw)) * math.cos(math.radians(self.pitch))
        ])
        return front / np.linalg.norm(front)

    def get_right(self):
        front = self.get_front()
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(front, up)
        return right / np.linalg.norm(right)

    def process_keyboard(self, keys, dt):
        velocity = self.speed * dt
        front = self.get_front()
        right = self.get_right()

        if keys[K_w]:
            self.position += front * velocity
        if keys[K_s]:
            self.position -= front * velocity
        if keys[K_a]:
            self.position -= right * velocity
        if keys[K_d]:
            self.position += right * velocity
        if keys[K_SPACE]:
            self.position[1] += velocity
        if keys[K_LCTRL]:
            self.position[1] -= velocity

    def process_mouse(self, xoffset, yoffset):
        xoffset *= self.sensitivity
        yoffset *= self.sensitivity

        self.yaw += xoffset
        self.pitch += yoffset

        if self.pitch > 89.0:
            self.pitch = 89.0
        if self.pitch < -89.0:
            self.pitch = -89.0

    def get_view_matrix(self):
        front = self.get_front()
        center = self.position + front
        up = np.array([0.0, 1.0, 0.0])

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(
            self.position[0], self.position[1], self.position[2],
            center[0], center[1], center[2],
            up[0], up[1], up[2]
        )


def init_opengl():
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

    glEnable(GL_TEXTURE_2D)
    glDisable(GL_CULL_FACE)

    glShadeModel(GL_SMOOTH)
    glClearColor(0.5, 0.7, 1.0, 1.0)

    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45, WIDTH / HEIGHT, 0.1, 100.0)
    glMatrixMode(GL_MODELVIEW)


def load_texture(path):
    img = Image.open(path)
    img = img.convert("RGB")
    img = img.transpose(Image.FLIP_TOP_BOTTOM)
    img_data = img.tobytes()

    texture_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, texture_id)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, img.width, img.height, 0, GL_RGB, GL_UNSIGNED_BYTE, img_data)
    # glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    # glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)

    return texture_id


def draw_cube(size=1.0):
    s = size / 2.0

    vertices = [
        [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
        [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s]
    ]

    faces = [
        [0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
        [2, 3, 7, 6], [0, 3, 7, 4], [1, 2, 6, 5]
    ]

    normals = [
        [0, 0, -1], [0, 0, 1], [0, -1, 0],
        [0, 1, 0], [-1, 0, 0], [1, 0, 0]
    ]

    tex_coords = [[0, 0], [1, 0], [1, 1], [0, 1]]

    glBegin(GL_QUADS)
    for i, face in enumerate(faces):
        glNormal3fv(normals[i])
        for j, vertex_idx in enumerate(face):
            glTexCoord2fv(tex_coords[j])
            glVertex3fv(vertices[vertex_idx])
    glEnd()


def draw_box(width, height, depth):
    glPushMatrix()
    glScalef(width, height, depth)
    draw_cube(1.0)
    glPopMatrix()


def draw_floor(size=20.0, texture=None):
    if texture:
        glBindTexture(GL_TEXTURE_2D, texture)

    s = size / 2.0
    tile_repeat = 10.0

    glBegin(GL_QUADS)
    glNormal3f(0, 1, 0)
    glTexCoord2f(0, 0)
    glVertex3f(-s, 0, s)
    glTexCoord2f(tile_repeat, 0)
    glVertex3f(s, 0, s)
    glTexCoord2f(tile_repeat, tile_repeat)
    glVertex3f(s, 0, -s)
    glTexCoord2f(0, tile_repeat)
    glVertex3f(-s, 0, -s)
    glEnd()


def draw_vertical_wall(x1, z1, x2, z2, height, texture=None):
    if texture:
        glBindTexture(GL_TEXTURE_2D, texture)

    tex_scale = 2.0

    dx = x2 - x1
    dz = z2 - z1
    length = (dx*dx + dz*dz)**0.5

    nx = -dz / length
    nz = dx / length

    glBegin(GL_QUADS)
    glNormal3f(nx, 0, nz)
    glTexCoord2f(0, 0)
    glVertex3f(x1, 0, z1)
    glTexCoord2f(tex_scale, 0)
    glVertex3f(x2, 0, z2)
    glTexCoord2f(tex_scale, tex_scale)
    glVertex3f(x2, height, z2)
    glTexCoord2f(0, tex_scale)
    glVertex3f(x1, height, z1)
    glEnd()


def draw_ceiling(size, texture=None):
    if texture:
        glBindTexture(GL_TEXTURE_2D, texture)

    s = size / 2.0
    tile_repeat = 5.0

    glBegin(GL_QUADS)
    glNormal3f(0, -1, 0)
    glTexCoord2f(0, 0)
    glVertex3f(-s, 0, -s)
    glTexCoord2f(0, tile_repeat)
    glVertex3f(-s, 0, s)
    glTexCoord2f(tile_repeat, tile_repeat)
    glVertex3f(s, 0, s)
    glTexCoord2f(tile_repeat, 0)
    glVertex3f(s, 0, -s)
    glEnd()


def draw_table(texture_wood, texture_metal):
    table_height = 0.7
    table_thickness = 0.1
    leg_height = 0.7

    glBindTexture(GL_TEXTURE_2D, texture_wood)
    glPushMatrix()
    glTranslatef(0, table_height, 0)
    draw_box(1.5, table_thickness, 1.0)
    glPopMatrix()

    glBindTexture(GL_TEXTURE_2D, texture_metal)
    leg_y = (table_height - table_thickness/2) - leg_height/2
    leg_positions = [(-0.6, leg_y, -0.4), (0.6, leg_y, -0.4), (-0.6, leg_y, 0.4), (0.6, leg_y, 0.4)]
    for pos in leg_positions:
        glPushMatrix()
        glTranslatef(*pos)
        draw_box(0.1, leg_height, 0.1)
        glPopMatrix()


def draw_chair(texture_wood):
    glBindTexture(GL_TEXTURE_2D, texture_wood)

    seat_height = 0.4
    leg_height = 0.4

    glPushMatrix()
    glTranslatef(0, seat_height, 0)
    draw_box(0.4, 0.05, 0.4)
    glPopMatrix()

    leg_positions = [(-0.15, leg_height/2, -0.15), (0.15, leg_height/2, -0.15),
                     (-0.15, leg_height/2, 0.15), (0.15, leg_height/2, 0.15)]
    for pos in leg_positions:
        glPushMatrix()
        glTranslatef(*pos)
        draw_box(0.05, leg_height, 0.05)
        glPopMatrix()

    glPushMatrix()
    glTranslatef(0, seat_height + 0.3, -0.175)
    draw_box(0.4, 0.6, 0.05)
    glPopMatrix()


def draw_buffet(texture_wood, texture_metal):
    counter_height = 0.9
    counter_width = 3.0
    counter_depth = 0.8
    counter_thickness = 0.05

    # Деревянная столешница
    glBindTexture(GL_TEXTURE_2D, texture_wood)
    glPushMatrix()
    glTranslatef(0, counter_height, 0)
    draw_box(counter_width, counter_thickness, counter_depth)
    glPopMatrix()

    # 4 металлические ножки
    glBindTexture(GL_TEXTURE_2D, texture_metal)
    leg_height = counter_height - counter_thickness/2
    leg_size = 0.08
    leg_positions = [
        (-counter_width/2 + 0.2, leg_height/2, -counter_depth/2 + 0.15),
        (counter_width/2 - 0.2, leg_height/2, -counter_depth/2 + 0.15),
        (-counter_width/2 + 0.2, leg_height/2, counter_depth/2 - 0.15),
        (counter_width/2 - 0.2, leg_height/2, counter_depth/2 - 0.15)
    ]
    for pos in leg_positions:
        glPushMatrix()
        glTranslatef(*pos)
        draw_box(leg_size, leg_height, leg_size)
        glPopMatrix()

    # Деревянные полки внутри
    glBindTexture(GL_TEXTURE_2D, texture_wood)
    shelf_height1 = counter_height * 0.3
    shelf_height2 = counter_height * 0.6
    shelf_width = counter_width - 0.5
    shelf_depth = counter_depth - 0.35

    for shelf_y in [shelf_height1, shelf_height2]:
        glPushMatrix()
        glTranslatef(0, shelf_y, 0)
        draw_box(shelf_width, 0.03, shelf_depth)
        glPopMatrix()

    # Стеклянная витрина (прозрачный куб)
    glDisable(GL_TEXTURE_2D)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glColor4f(0.7, 0.9, 1.0, 0.3)  # Голубоватое полупрозрачное стекло

    vitrine_height = 0.4
    vitrine_width = counter_width - 0.4
    vitrine_depth = counter_depth - 0.2

    glPushMatrix()
    glTranslatef(0, counter_height + vitrine_height/2 + counter_thickness/2, 0)
    draw_box(vitrine_width, vitrine_height, vitrine_depth)
    glPopMatrix()

    glDisable(GL_BLEND)
    glColor4f(1.0, 1.0, 1.0, 1.0)
    glEnable(GL_TEXTURE_2D)

    # Касса (маленький металлический кубик)
    glBindTexture(GL_TEXTURE_2D, texture_metal)
    glPushMatrix()
    glTranslatef(counter_width/2 - 0.4, counter_height + counter_thickness/2 + 0.08, 0)
    draw_box(0.25, 0.15, 0.2)
    glPopMatrix()


def draw_lamp(light_pos):
    """Рисует лампочку в позиции источника света"""
    glDisable(GL_TEXTURE_2D)
    glDisable(GL_LIGHTING)

    # Светящийся жёлтый куб
    glColor3f(1.0, 1.0, 0.6)

    glPushMatrix()
    glTranslatef(light_pos[0], light_pos[1], light_pos[2])
    draw_box(0.2, 0.2, 0.2)
    glPopMatrix()

    # Провод от потолка до лампы
    glColor3f(0.3, 0.3, 0.3)
    glPushMatrix()
    glTranslatef(light_pos[0], (light_pos[1] + 3.0) / 2, light_pos[2])
    draw_box(0.02, 3.0 - light_pos[1], 0.02)
    glPopMatrix()

    glEnable(GL_TEXTURE_2D)
    glEnable(GL_LIGHTING)
    glColor3f(1.0, 1.0, 1.0)


def draw_door(texture_wood, texture_metal, width=1.0, height=1.32):
    glBindTexture(GL_TEXTURE_2D, texture_wood)

    glPushMatrix()
    glTranslatef(0, height/2, 0)
    draw_box(width, height, 0.1)
    glPopMatrix()

    glBindTexture(GL_TEXTURE_2D, texture_metal)
    glPushMatrix()
    glTranslatef(0.35, height * 0.5, 0.06)
    draw_box(0.15, 0.03, 0.03)
    glPopMatrix()


def draw_scene(textures):
    room_size = 12.0
    wall_height = 3.0

    draw_floor(room_size, textures['tile'])

    s = room_size / 2.0

    draw_vertical_wall(-s, -s, s, -s, wall_height, textures['wall'])
    draw_vertical_wall(s, -s, s, s, wall_height, textures['wall'])
    draw_vertical_wall(s, s, -s, s, wall_height, textures['wall'])
    draw_vertical_wall(-s, s, -s, -s, wall_height, textures['wall'])

    glPushMatrix()
    glTranslatef(0, wall_height, 0)
    draw_ceiling(room_size, textures['ceiling'])
    glPopMatrix()

    glPushMatrix()
    glTranslatef(-room_size/2, 0, 3)
    glRotatef(90, 0, 1, 0)
    draw_door(textures['wood'], textures['metal'])
    glPopMatrix()

    table_positions = [(0, 0, 0), (4, 0, 0), (-4, 0, 0),
                       (0, 0, -3), (4, 0, -3), (-4, 0, -3)]
    for pos in table_positions:
        glPushMatrix()
        glTranslatef(*pos)
        draw_table(textures['wood'], textures['metal'])
        glPopMatrix()

        glPushMatrix()
        glTranslatef(pos[0], pos[1], pos[2] + 1.0)
        glRotatef(180, 0, 1, 0)
        draw_chair(textures['wood'])
        glPopMatrix()

        glPushMatrix()
        glTranslatef(pos[0], pos[1], pos[2] - 1.0)
        glRotatef(0, 0, 1, 0)
        draw_chair(textures['wood'])
        glPopMatrix()

    glPushMatrix()
    glTranslatef(0, 0, 4.5)
    draw_buffet(textures['wood'], textures['metal'])
    glPopMatrix()

    # Большой деревянный ящик рядом с буфетом
    glBindTexture(GL_TEXTURE_2D, textures['wood'])
    glPushMatrix()
    glTranslatef(3.0, 0.45, 4.5)
    draw_box(3.0, 0.9, 0.8)
    glPopMatrix()


def setup_lighting():
    light_position = [4.0, 2.5, 4.0, 1.0]
    light_ambient = [0.3, 0.3, 0.3, 1.0]
    light_diffuse = [0.8, 0.8, 0.8, 1.0]
    light_specular = [1.0, 1.0, 1.0, 1.0]

    glLightfv(GL_LIGHT0, GL_POSITION, light_position)
    glLightfv(GL_LIGHT0, GL_AMBIENT, light_ambient)
    glLightfv(GL_LIGHT0, GL_DIFFUSE, light_diffuse)
    glLightfv(GL_LIGHT0, GL_SPECULAR, light_specular)

    return light_position


def get_shadow_matrix(light_pos, plane_y=0.02):
    lx, ly, lz = light_pos[0], light_pos[1], light_pos[2]

    shadow_matrix = [
        ly, 0, 0, 0,
        -lx, 0, -lz, -1,
        0, 0, ly, 0,
        0, 0, 0, ly
    ]

    return shadow_matrix


def draw_shadows(light_pos):
    """Рисует динамические тени от освещения"""
    glDisable(GL_LIGHTING)
    glDisable(GL_TEXTURE_2D)

    # Используем stencil buffer чтобы тени не накладывались друг на друга
    glEnable(GL_STENCIL_TEST)
    glStencilFunc(GL_EQUAL, 0, 0xFF)  # Рисуем только там, где stencil = 0
    glStencilOp(GL_KEEP, GL_KEEP, GL_INCR)  # После рисования увеличиваем stencil

    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glDepthMask(GL_FALSE)

    # Polygon offset решает z-fighting между тенями и полом
    glEnable(GL_POLYGON_OFFSET_FILL)
    glPolygonOffset(-1.0, -1.0)

    glColor4f(0.0, 0.0, 0.0, 0.5)

    glPushMatrix()
    shadow_matrix = get_shadow_matrix(light_pos, plane_y=0.01)
    glMultMatrixf(shadow_matrix)

    # Рисуем упрощённую геометрию для теней (только столы и стулья)
    table_positions = [(0, 0, 0), (4, 0, 0), (-4, 0, 0),
                       (0, 0, -3), (4, 0, -3), (-4, 0, -3)]
    for pos in table_positions:
        glPushMatrix()
        glTranslatef(*pos)
        # Столешница
        glPushMatrix()
        glTranslatef(0, 0.7, 0)
        draw_box(1.5, 0.1, 1.0)
        glPopMatrix()
        # Ножки
        for lx, lz in [(-0.6, -0.4), (0.6, -0.4), (-0.6, 0.4), (0.6, 0.4)]:
            glPushMatrix()
            glTranslatef(lx, 0.35, lz)
            draw_box(0.1, 0.7, 0.1)
            glPopMatrix()
        glPopMatrix()

        # Стулья
        for chair_z, rot in [(1.0, 180), (-1.0, 0)]:
            glPushMatrix()
            glTranslatef(pos[0], pos[1], pos[2] + chair_z)
            glRotatef(rot, 0, 1, 0)
            # Сиденье
            glPushMatrix()
            glTranslatef(0, 0.4, 0)
            draw_box(0.4, 0.05, 0.4)
            glPopMatrix()
            # Спинка
            glPushMatrix()
            glTranslatef(0, 0.7, -0.175)
            draw_box(0.4, 0.6, 0.05)
            glPopMatrix()
            glPopMatrix()

    # Буфет
    glPushMatrix()
    glTranslatef(0, 0, 4.5)
    glPushMatrix()
    glTranslatef(0, 0.9, 0)
    draw_box(3.0, 0.1, 0.8)
    glPopMatrix()
    glPushMatrix()
    glTranslatef(0, 0.4, 0)
    draw_box(2.8, 0.8, 0.6)
    glPopMatrix()
    glPopMatrix()

    # Большой ящик рядом с буфетом
    glPushMatrix()
    glTranslatef(3.0, 0.45, 4.5)
    draw_box(3.0, 0.9, 0.8)
    glPopMatrix()

    glPopMatrix()

    glDisable(GL_STENCIL_TEST)
    glDisable(GL_POLYGON_OFFSET_FILL)
    glDepthMask(GL_TRUE)
    glDisable(GL_BLEND)
    glEnable(GL_LIGHTING)
    glEnable(GL_TEXTURE_2D)
    glColor4f(1.0, 1.0, 1.0, 1.0)


def main():
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_STENCIL_SIZE, 8)
    screen = pygame.display.set_mode((WIDTH, HEIGHT), DOUBLEBUF | OPENGL)
    pygame.display.set_caption("ЛР №4 - Столовая (вариант 3)")
    pygame.mouse.set_visible(False)
    pygame.event.set_grab(True)

    clock = pygame.time.Clock()

    init_opengl()
    camera = Camera()

    textures = {
        'wood': load_texture('textures/wood.jpg'),
        'tile': load_texture('textures/tile.jpeg'),
        'wall': load_texture('textures/wall.jpg'),
        'metal': load_texture('textures/metal.jpeg'),
        'ceiling': load_texture('textures/orange-peel-texture-1.jpg')
    }

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():
            if event.type == QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
                running = False
            elif event.type == MOUSEMOTION:
                camera.process_mouse(event.rel[0], -event.rel[1])

        keys = pygame.key.get_pressed()
        camera.process_keyboard(keys, dt)

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)

        camera.get_view_matrix()
        light_pos = setup_lighting()
        draw_scene(textures)
        draw_lamp(light_pos)
        draw_shadows(light_pos)

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
