import cv2
import mediapipe as mp
import pygame
import random
import numpy as np

# Initializare MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1,
                                  refine_landmarks=True,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)

# Initializare Pygame
pygame.init()
WIDTH, HEIGHT = 640, 480
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Prinde obiectele cu nasul")
clock = pygame.time.Clock()

# Fundal gradient
def draw_background(surface):
    for y in range(HEIGHT):
        color_value = int(255 * (y / HEIGHT))
        pygame.draw.line(surface, (color_value, 200, 255), (0, y), (WIDTH, y))

# Clasa pentru obiectele care cad
class FallingObject:
    def __init__(self, image):
        self.image = image
        self.rect = self.image.get_rect()
        self.rect.x = random.randint(20, WIDTH - self.rect.width)
        self.rect.y = -self.rect.height
        self.speed = random.uniform(2, 5)

    def update(self):
        self.rect.y += self.speed
        if self.rect.top > HEIGHT:
            self.reset()

    def reset(self):
        self.rect.x = random.randint(20, WIDTH - self.rect.width)
        self.rect.y = -self.rect.height
        self.speed = random.uniform(2, 5)

    def draw(self, surface):
        surface.blit(self.image, self.rect)

# Load imagini obiecte si cursor cu redimensionare
obj_img = pygame.image.load('assets/pampers.jpg').convert_alpha()
cursor_img = pygame.image.load('assets/nose_cursor.png').convert_alpha()

# Redimensionare imagini pentru a evita probleme de dimensiune
obj_img = pygame.transform.scale(obj_img, (50, 50))     # 50x50 pixeli pentru obiecte
cursor_img = pygame.transform.scale(cursor_img, (60, 60))  # 60x60 pixeli pentru cursor

objects = [FallingObject(obj_img) for _ in range(5)]

nose_pos = np.array([WIDTH // 2, HEIGHT // 2], dtype=float)
smooth_pos = np.array(nose_pos)

score = 0

cap = cv2.VideoCapture(0)

running = True
while running:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        h, w, _ = frame.shape
        nose_tip = face_landmarks.landmark[1]
        target_pos = np.array([nose_tip.x * WIDTH, nose_tip.y * HEIGHT])

        # Interpolare linieara pentru miscarea lina a cursorului
        smooth_pos += (target_pos - smooth_pos) * 0.3

    # Desenam fundalul
    draw_background(screen)

    for obj in objects:
        obj.update()
        obj.draw(screen)

        # Detectie coliziune cu cursorul
        cursor_rect = cursor_img.get_rect(center=smooth_pos.astype(int))
        if cursor_rect.colliderect(obj.rect):
            score += 1
            obj.reset()

    # Desenam cursorul
    screen.blit(cursor_img, cursor_rect)

    # Afisam scorul
    font = pygame.font.Font(None, 36)
    text = font.render(f'Scor: {score}', True, (10, 10, 10))
    screen.blit(text, (10, 10))

    pygame.display.flip()
    clock.tick(60)  # Mai multe fps pentru fluiditate

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

cap.release()
pygame.quit()
