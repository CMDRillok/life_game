"""Numba-ядро действий семени: поиск цели для создания клетки и движения.

Политика (что именно строить) живёт в Simulation, а здесь только дешёвый
поиск валидных клеток по BFS-очереди стеблей.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def _neighbor(x: int, y: int, direction: int, h: int, w: int) -> tuple[int, int]:
    """Сосед по направлению: 0 вверх, 1 вниз, 2 влево, 3 вправо."""
    if direction == 0:
        y -= 1
        if y < 0:
            y = h - 1
    elif direction == 1:
        y += 1
        if y >= h:
            y = 0
    elif direction == 2:
        x -= 1
        if x < 0:
            x = w - 1
    else:
        x += 1
        if x >= w:
            x = 0
    return y, x


@njit(cache=True)
def find_worker_target(
    cell_type: np.ndarray,
    stem_queue: np.ndarray,
    start: int,
    end: int,
    stem_code: int,
    empty_code: int,
    direction_offset: int,
    prefer_sparse: bool,
) -> tuple[int, int, int]:
    """Найти пустую клетку для работника рядом со стеблем организма.

    `stem_queue[start:end]` — стебли только этого организма в обратном порядке
    BFS: сначала самые дальние от семени, чтобы организм рос наружу.
    Запрета на соседство работников нет. Если `prefer_sparse` истинно, ищется
    свободная клетка без единого занятого 8-соседа (кроме стеблей) — именно
    такие клетки дают зелёной 100% выработки. Если подходящей клетки нет,
    работник не создаётся (семя может сходить в другое место). Иначе берётся
    первая свободная клетка.

    Возвращает (found, y, x).
    """
    h, w = cell_type.shape

    for i in range(start, end):
        idx = stem_queue[i]
        sy = idx // w
        sx = idx - sy * w
        if cell_type[sy, sx] != stem_code:
            continue

        for k in range(4):
            direction = (k + direction_offset) & 3
            ny, nx = _neighbor(sx, sy, direction, h, w)
            if cell_type[ny, nx] != empty_code:
                continue

            if not prefer_sparse:
                return 1, ny, nx

            crowding = 0
            for dy in range(-1, 2):
                wy = ny + dy
                if wy < 0:
                    wy = h - 1
                elif wy >= h:
                    wy = 0
                for dx in range(-1, 2):
                    if dy == 0 and dx == 0:
                        continue
                    wx = nx + dx
                    if wx < 0:
                        wx = w - 1
                    elif wx >= w:
                        wx = 0
                    ncode = cell_type[wy, wx]
                    if ncode != empty_code and ncode != stem_code:
                        crowding += 1

            if crowding == 0:
                return 1, ny, nx

    return 0, 0, 0


@njit(cache=True)
def find_move_target(
    cell_type: np.ndarray,
    seed_y: int,
    seed_x: int,
    empty_code: int,
    dir_a: int,
    dir_b: int,
    dir_c: int,
    dir_d: int,
) -> tuple[int, int, int, int]:
    """Найти пустого 4-соседа для перемещения семени.

    Направления проверяются в заданном порядке приоритета: сначала текущее
    направление семени, затем повороты и разворот. Возвращает также
    фактическое направление хода (0 вверх, 1 вниз, 2 влево, 3 вправо).
    """
    h, w = cell_type.shape
    for k in range(4):
        if k == 0:
            direction = dir_a
        elif k == 1:
            direction = dir_b
        elif k == 2:
            direction = dir_c
        else:
            direction = dir_d
        ny, nx = _neighbor(seed_x, seed_y, direction, h, w)
        if cell_type[ny, nx] == empty_code:
            return 1, ny, nx, direction
    return 0, 0, 0, -1


@njit(cache=True)
def find_seed_target(
    cell_type: np.ndarray,
    stem_queue: np.ndarray,
    start: int,
    end: int,
    stem_code: int,
    empty_code: int,
    direction_offset: int,
) -> tuple[int, int, int]:
    """Найти пустую клетку рядом со стеблем организма.

    `stem_queue[start:end]` — стебли только этого организма в обратном
    порядке BFS. Используется внутренним размножением семени: новое семя
    должно попасть в сеть стеблей, чтобы сразу получать энергию. Работники
    при этом не учитываются — рядом с семенем им стоять можно.
    """
    h, w = cell_type.shape
    for i in range(start, end):
        idx = stem_queue[i]
        sy = idx // w
        sx = idx - sy * w
        if cell_type[sy, sx] != stem_code:
            continue

        for k in range(4):
            direction = (k + direction_offset) & 3
            ny, nx = _neighbor(sx, sy, direction, h, w)
            if cell_type[ny, nx] == empty_code:
                return 1, ny, nx

    return 0, 0, 0


@njit(cache=True)
def find_shoot_target(
    cell_type: np.ndarray,
    stem_queue: np.ndarray,
    start: int,
    end: int,
    stem_code: int,
    empty_code: int,
    direction_offset: int,
) -> tuple[int, int, int, int]:
    """Найти пустую клетку рядом со стеблем для отстрела нового организма.

    Возвращает (found, y, x, direction), где direction — направление от
    стебля к новой клетке (0 вверх, 1 вниз, 2 влево, 3 вправо). Семя-потомок
    полетит именно в эту сторону, не оставляя за собой стебли.
    """
    h, w = cell_type.shape
    for i in range(start, end):
        idx = stem_queue[i]
        sy = idx // w
        sx = idx - sy * w
        if cell_type[sy, sx] != stem_code:
            continue

        for k in range(4):
            direction = (k + direction_offset) & 3
            ny, nx = _neighbor(sx, sy, direction, h, w)
            if cell_type[ny, nx] == empty_code:
                return 1, ny, nx, direction

    return 0, 0, 0, 0
