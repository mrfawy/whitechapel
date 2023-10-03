import pygame
from scipy.interpolate import interp1d

# original dim: 2090x1410
WIDTH = 1280
HEIGHT = 864
fx = interp1d([0, 2070], [0, WIDTH])
fy = interp1d([0, 1410], [0, HEIGHT])

fa = interp1d([0, 1], [0, 255])  # interpolate prob to alpha transparency
