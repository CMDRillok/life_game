"""Numba-ядра действий семени: поиск цели для роста, ветвления и движения.

Политика (что именно строить) живёт в Simulation, а здесь — дешёвый поиск
валидных клеток по BFS-очереди стеблей. Рост ориентирован наружу от основания
организма: работники и новые ветки выбираются на внешнем крае, а семя при
ходе смотрит на свободное место впереди и не заворачивает в собственный след.
"""

from __future__ import annotations

import math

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


@njit(cache=True, inline="always")
def _wrapped_delta(value: int, size: int) -> int:
    """Кратчайшая разность координат на торе."""
    half = size // 2
    if value > half:
        value -= size
    elif value < -half:
        value += size
    return value


@njit(cache=True, inline="always")
def _distance(y: int, x: int, ay: int, ax: int, h: int, w: int) -> float:
    dy = _wrapped_delta(y - ay, h)
    dx = _wrapped_delta(x - ax, w)
    return math.sqrt(float(dy * dy + dx * dx))


@njit(cache=True, inline="always")
def _open_space(
    cell_type: np.ndarray, y: int, x: int, radius: int, empty_code: int
) -> int:
    """Сколько пустых клеток вокруг (квадрат радиуса radius)."""
    h, w = cell_type.shape
    count = 0
    for dy in range(-radius, radius + 1):
        wy = y + dy
        if wy < 0:
            wy += h
        elif wy >= h:
            wy -= h
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            wx = x + dx
            if wx < 0:
                wx += w
            elif wx >= w:
                wx -= w
            if cell_type[wy, wx] == empty_code:
                count += 1
    return count


@njit(cache=True, inline="always")
def _crowd_around(
    cell_type: np.ndarray,
    y: int,
    x: int,
    empty_code: int,
    stem_code: int,
) -> int:
    """Занятые 8-соседи, кроме стеблей (та же метрика, что у зелёной клетки)."""
    h, w = cell_type.shape
    crowd = 0
    for dy in range(-1, 2):
        wy = y + dy
        if wy < 0:
            wy += h
        elif wy >= h:
            wy -= h
        for dx in range(-1, 2):
            if dy == 0 and dx == 0:
                continue
            wx = x + dx
            if wx < 0:
                wx += w
            elif wx >= w:
                wx -= w
            code = cell_type[wy, wx]
            if code != empty_code and code != stem_code:
                crowd += 1
    return crowd


@njit(cache=True, inline="always")
def _ray_free(
    cell_type: np.ndarray,
    y: int,
    x: int,
    direction: int,
    length: int,
    empty_code: int,
) -> int:
    """Сколько пустых клеток подряд впереди по направлению."""
    h, w = cell_type.shape
    count = 0
    cy, cx = y, x
    for _ in range(length):
        cy, cx = _neighbor(cx, cy, direction, h, w)
        if cell_type[cy, cx] != empty_code:
            break
        count += 1
    return count


@njit(cache=True, inline="always")
def _sector(dy: int, dx: int) -> int:
    """Сектор направления от основания: 0 вверх, 1 вниз, 2 влево, 3 вправо."""
    if dy == 0 and dx == 0:
        return -1
    if abs(dx) >= abs(dy):
        return 3 if dx > 0 else 2
    return 1 if dy > 0 else 0


@njit(cache=True, inline="always")
def _outward(dy: int, dx: int, direction: int) -> float:
    """Насколько шаг direction уводит от основания (от -1 до 1)."""
    if direction == 0:
        dot = -dy
    elif direction == 1:
        dot = dy
    elif direction == 2:
        dot = -dx
    else:
        dot = dx
    norm = abs(dy) + abs(dx)
    if norm == 0:
        return 0.0
    return float(dot) / float(norm)


@njit(cache=True)
def find_worker_target(
    cell_type: np.ndarray,
    stem_queue: np.ndarray,
    start: int,
    end: int,
    anchor_y: int,
    anchor_x: int,
    stem_code: int,
    empty_code: int,
    direction_offset: int,
    prefer_sparse: bool,
    open_radius: int,
    dist_weight: float,
    open_weight: float,
    crowd_weight: float,
    scan_limit: int,
) -> tuple[int, int, int]:
    """Найти свободную клетку для работника на внешнем крае организма.

    `stem_queue[start:end]` — стебли только этого организма в обратном порядке
    BFS (дальние от семян первыми). Перебор идёт с начала диапазона — от
    растущих концов к семени: там раньше находится свободное место, а
    `scan_limit` не тратится на плотную внутреннюю часть организма.

    Запрета на соседство работников нет. Кандидат оценивается по расстоянию от
    основания организма (наружу), свободному месту вокруг и числу занятых
    8-соседей (кроме стеблей). При `prefer_sparse` рассматриваются только
    клетки без занятых 8-соседей; если такой нет — работник не создаётся.
    `scan_limit` ограничивает число проверяемых кандидатов ради скорости.

    Возвращает (found, y, x).
    """
    h, w = cell_type.shape
    radius = open_radius

    best_found = 0
    best_y = 0
    best_x = 0
    best_score = -1.0e18
    checked = 0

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

            checked += 1
            if prefer_sparse:
                # Сначала дешёвая проверка 8 соседей: в плотной части
                # организма большинство кандидатов отсеивается, не тратя
                # время на окно открытого места.
                crowd = _crowd_around(
                    cell_type, ny, nx, empty_code, stem_code
                )
                if crowd > 0:
                    if checked >= scan_limit:
                        break
                    continue
                open_count = _open_space(
                    cell_type, ny, nx, radius, empty_code
                )
            else:
                open_count = 0
                crowd = 0
                for dy in range(-radius, radius + 1):
                    wy = ny + dy
                    if wy < 0:
                        wy += h
                    elif wy >= h:
                        wy -= h
                    for dx in range(-radius, radius + 1):
                        if dy == 0 and dx == 0:
                            continue
                        wx = nx + dx
                        if wx < 0:
                            wx += w
                        elif wx >= w:
                            wx -= w
                        code = cell_type[wy, wx]
                        if code == empty_code:
                            open_count += 1
                        elif abs(dy) <= 1 and abs(dx) <= 1 and code != stem_code:
                            crowd += 1

            score = (
                _distance(ny, nx, anchor_y, anchor_x, h, w) * dist_weight
                + float(open_count) * open_weight
                - float(crowd) * crowd_weight
            )
            if score > best_score:
                best_score = score
                best_found = 1
                best_y = ny
                best_x = nx
            if checked >= scan_limit:
                break

        if checked >= scan_limit:
            break

    return best_found, best_y, best_x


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
    """Найти первого пустого 4-соседа в заданном порядке (запасной вариант)."""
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
def find_move_target_scored(
    cell_type: np.ndarray,
    seed_y: int,
    seed_x: int,
    anchor_y: int,
    anchor_x: int,
    heading: int,
    side_a: int,
    side_b: int,
    back: int,
    prefer_turn: bool,
    empty_code: int,
    lookahead: int,
    open_radius: int,
    dist_weight: float,
    open_weight: float,
    ahead_weight: float,
    straight_bonus: float,
) -> tuple[int, int, int, int]:
    """Выбрать направление хода семени по свободному месту и «наружу».

    Прямо, вбок A, вбок B: лучшее направление по числу пустых клеток впереди,
    свободному месту вокруг и расстоянию от основания. Прямое получает бонус,
    а при `prefer_turn` (случайный поворот после прямого отрезка) — наоборот,
    бонус получают боковые. Разворот проверяется только если остальные три
    направления заняты.
    """
    h, w = cell_type.shape
    best_found = 0
    best_y = 0
    best_x = 0
    best_dir = -1
    best_score = -1.0e18

    for k in range(3):
        if prefer_turn:
            if k == 0:
                direction = side_a
            elif k == 1:
                direction = side_b
            else:
                direction = heading
        else:
            if k == 0:
                direction = heading
            elif k == 1:
                direction = side_a
            else:
                direction = side_b

        ny, nx = _neighbor(seed_x, seed_y, direction, h, w)
        if cell_type[ny, nx] != empty_code:
            continue

        ahead = _ray_free(
            cell_type, ny, nx, direction, lookahead, empty_code
        )
        score = (
            _distance(ny, nx, anchor_y, anchor_x, h, w) * dist_weight
            + float(ahead) * ahead_weight
            + float(_open_space(cell_type, ny, nx, open_radius, empty_code))
            * open_weight
        )
        if prefer_turn:
            if direction != heading:
                score += straight_bonus
        else:
            if direction == heading:
                score += straight_bonus

        if score > best_score:
            best_score = score
            best_found = 1
            best_y = ny
            best_x = nx
            best_dir = direction

    if best_found:
        return 1, best_y, best_x, best_dir

    ny, nx = _neighbor(seed_x, seed_y, back, h, w)
    if cell_type[ny, nx] == empty_code:
        return 1, ny, nx, back
    return 0, 0, 0, -1


@njit(cache=True)
def find_seed_target(
    cell_type: np.ndarray,
    stem_queue: np.ndarray,
    start: int,
    end: int,
    anchor_y: int,
    anchor_x: int,
    seed_y: np.ndarray,
    seed_x: np.ndarray,
    seed_count: int,
    stem_code: int,
    empty_code: int,
    direction_offset: int,
    scan_limit: int,
    sector_penalty: float,
    dist_weight: float,
    open_weight: float,
    crowd_weight: float,
    outward_weight: float,
) -> tuple[int, int, int, int]:
    """Найти свободную клетку у стебля для новой ветки (внутреннее семя).

    Предпочитается свободный сектор относительно основания организма (там, где
    ещё нет других его семян), внешняя сторона и свободное место вокруг. В
    клетки вплотную к уже существующим семенам организма не ставим. Возвращает
    (found, y, x, direction), где direction — шаг от стебля к новой клетке:
    новое семя сразу пойдёт наружу в этом направлении.
    """
    h, w = cell_type.shape
    sectors = np.empty(seed_count, dtype=np.int32)
    for i in range(seed_count):
        dy = _wrapped_delta(int(seed_y[i]) - anchor_y, h)
        dx = _wrapped_delta(int(seed_x[i]) - anchor_x, w)
        sectors[i] = _sector(dy, dx)

    best_found = 0
    best_y = 0
    best_x = 0
    best_dir = 0
    best_score = -1.0e18
    checked = 0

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

            near_seed = False
            for j in range(seed_count):
                ddy = _wrapped_delta(ny - int(seed_y[j]), h)
                ddx = _wrapped_delta(nx - int(seed_x[j]), w)
                if abs(ddy) <= 1 and abs(ddx) <= 1:
                    near_seed = True
                    break
            if near_seed:
                continue

            checked += 1
            dy = _wrapped_delta(ny - anchor_y, h)
            dx = _wrapped_delta(nx - anchor_x, w)
            sector = _sector(dy, dx)
            same_sector = 0
            if sector >= 0:
                for j in range(seed_count):
                    if sectors[j] == sector:
                        same_sector += 1

            score = (
                _distance(ny, nx, anchor_y, anchor_x, h, w) * dist_weight
                + float(_open_space(cell_type, ny, nx, 2, empty_code))
                * open_weight
                - float(_crowd_around(cell_type, ny, nx, empty_code, stem_code))
                * crowd_weight
                + _outward(dy, dx, direction) * outward_weight
                - float(same_sector) * sector_penalty
            )
            if score > best_score:
                best_score = score
                best_found = 1
                best_y = ny
                best_x = nx
                best_dir = direction
            if checked >= scan_limit:
                break
        if checked >= scan_limit:
            break

    return best_found, best_y, best_x, best_dir


@njit(cache=True)
def find_shoot_target(
    cell_type: np.ndarray,
    stem_queue: np.ndarray,
    start: int,
    end: int,
    anchor_y: int,
    anchor_x: int,
    stem_code: int,
    empty_code: int,
    direction_offset: int,
    scan_limit: int,
    dist_weight: float,
    open_weight: float,
    crowd_weight: float,
    outward_weight: float,
) -> tuple[int, int, int, int]:
    """Найти открытую клетку у стебля для отстрела нового организма.

    Выбирается внешняя, свободная клетка, направление от стебля к ней уводит
    от основания родителя. Возвращает (found, y, x, direction).
    """
    h, w = cell_type.shape
    best_found = 0
    best_y = 0
    best_x = 0
    best_dir = 0
    best_score = -1.0e18
    checked = 0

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

            checked += 1
            dy = _wrapped_delta(ny - anchor_y, h)
            dx = _wrapped_delta(nx - anchor_x, w)
            score = (
                _distance(ny, nx, anchor_y, anchor_x, h, w) * dist_weight
                + float(_open_space(cell_type, ny, nx, 2, empty_code))
                * open_weight
                - float(_crowd_around(cell_type, ny, nx, empty_code, stem_code))
                * crowd_weight
                + _outward(dy, dx, direction) * outward_weight
            )
            if score > best_score:
                best_score = score
                best_found = 1
                best_y = ny
                best_x = nx
                best_dir = direction
            if checked >= scan_limit:
                break
        if checked >= scan_limit:
            break

    return best_found, best_y, best_x, best_dir
