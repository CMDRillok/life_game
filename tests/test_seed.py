"""Тесты действий семени: создание клеток, движение и плотная застройка."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from game import config
from game.field import Field
from game.sim import Simulation


def make_field(width: int = 9, height: int = 9) -> Field:
    return Field(width, height)


def put_seed(field: Field, x: int, y: int, energy: float = 0.0, org: int = 1) -> None:
    field.cell_type[y, x] = config.SEED
    field.organism_id[y, x] = org
    field.energy[y, x] = energy
    field.touch()


def put_stem(field: Field, x: int, y: int, energy: float = 0.0, org: int = 1) -> None:
    field.cell_type[y, x] = config.STEM
    field.organism_id[y, x] = org
    field.capacity[y, x] = config.STEM_CAPACITY
    field.energy[y, x] = energy
    field.touch()


def put_worker(
    field: Field, x: int, y: int, code: int, energy: float = 0.0, org: int = 1
) -> None:
    field.cell_type[y, x] = code
    field.organism_id[y, x] = org
    field.energy[y, x] = energy
    field.touch()


class SeedCreateTests(unittest.TestCase):
    def test_seed_cannot_create_stem_directly(self) -> None:
        field = make_field(9, 9)
        put_seed(field, 4, 4, energy=80.0)
        put_stem(field, 4, 5)

        sim = Simulation(field)
        with self.assertRaises(ValueError):
            sim.seed_create_auto(config.STEM)

        # Стебель появляется только при ходе семени.
        self.assertEqual(int(field.cell_type[4, 4]), config.SEED)
        self.assertAlmostEqual(float(field.energy[4, 4]), 80.0, places=5)
        self.assertEqual(
            int((field.cell_type != config.EMPTY).sum()),
            2,
        )

    def test_worker_creation_can_be_far_from_seed(self) -> None:
        field = make_field(9, 9)
        put_seed(field, 0, 0, energy=200.0)
        for x in (1, 2, 3):
            put_stem(field, x, 0)

        sim = Simulation(field)
        self.assertTrue(sim.seed_create_auto(config.GREEN))

        # Клетка снаружи от дальнего стебля (x=3, y=0), а не рядом с семенем.
        self.assertEqual(int(field.cell_type[0, 4]), config.GREEN)
        # Новая клетка не обязана соседствовать с семенем.
        self.assertNotIn((0, 4), ((0, 1), (1, 0)))

    def test_create_worker_next_to_stem(self) -> None:
        field = make_field(9, 9)
        put_seed(field, 4, 4, energy=80.0)
        put_stem(field, 4, 5)

        sim = Simulation(field)
        self.assertTrue(sim.seed_create_auto(config.GREEN))

        self.assertEqual(int(field.cell_type[6, 4]), config.GREEN)
        self.assertEqual(int(field.organism_id[6, 4]), 1)
        self.assertAlmostEqual(
            float(field.capacity[6, 4]), config.WORKER_CAPACITY, places=5
        )
        self.assertAlmostEqual(
            float(field.energy[4, 4]), 80.0 - config.WORKER_CREATE_COST, places=5
        )
        self.assertEqual(sim.worker_count, 1)
        self.assertEqual(
            int(sim.worker_idx[0]), 6 * field.width + 4
        )

    def test_worker_creation_allows_diagonal_neighbor(self) -> None:
        field = make_field(11, 11)
        put_seed(field, 5, 5, energy=80.0)
        put_stem(field, 5, 6)
        put_worker(field, 5, 7, config.GREEN)

        sim = Simulation(field)
        sim.seeds[0].genome.crowding_avoidance = 0.0
        # Запрета соседства нет: работник появляется вплотную.
        self.assertTrue(sim.seed_create_auto(config.GREEN))
        self.assertAlmostEqual(
            float(field.energy[5, 5]),
            80.0 - config.WORKER_CREATE_COST,
            places=5,
        )
        self.assertEqual(int((field.cell_type == config.GREEN).sum()), 2)
        sim.rebuild_workers()
        self.assertEqual(sim.worker_count, 2)

    def test_crowding_avoidance_prefers_free_side(self) -> None:
        field = make_field(11, 11)
        put_seed(field, 5, 5, energy=80.0)
        put_stem(field, 6, 5)

        sim = Simulation(field)
        sim.seeds[0].genome.crowding_avoidance = 1.0
        self.assertTrue(sim.seed_create_auto(config.GREEN))

        # Соседи (4,6) и (6,6) диагональны семени (занятый сосед -> 50%),
        # а (5,7) свободен со всех сторон (100%). Ген выбирает его.
        self.assertEqual(int(field.cell_type[5, 7]), config.GREEN)
        self.assertEqual(int(field.cell_type[4, 6]), config.EMPTY)
        self.assertEqual(int(field.cell_type[6, 6]), config.EMPTY)

    def test_crowding_avoidance_zero_uses_open_outer_side(self) -> None:
        field = make_field(11, 11)
        put_seed(field, 5, 5, energy=80.0)
        put_stem(field, 6, 5)

        sim = Simulation(field)
        sim.seeds[0].genome.crowding_avoidance = 0.0
        self.assertTrue(sim.seed_create_auto(config.GREEN))

        # Даже без требования разреженности оценка «наружу + свободно»
        # выбирает клетку снаружи от стебля, а не диагональ у семени.
        self.assertEqual(int(field.cell_type[5, 7]), config.GREEN)

    def test_worker_prefers_outer_side_over_gap_between_stems(self) -> None:
        field = make_field(21, 21)
        put_seed(field, 5, 10, energy=200.0)
        # П-образный организм: две параллельные ветви и зазор между ними.
        for x in range(6, 13):
            put_stem(field, x, 10)
        for y in (8, 9):
            put_stem(field, 12, y)
        for x in range(6, 12):
            put_stem(field, x, 7)

        sim = Simulation(field)
        sim.seeds[0].genome.crowding_avoidance = 0.0
        self.assertTrue(sim.seed_create_auto(config.GREEN))

        # Работник выбран снаружи, у правого края, а не в щели между
        # стеблями (там вокруг слишком много занятых клеток).
        self.assertEqual(int(field.cell_type[10, 13]), config.GREEN)
        for y in (8, 9):
            for x in range(6, 12):
                self.assertNotEqual(int(field.cell_type[y, x]), config.GREEN)

    def test_crowding_avoidance_skips_crowded_placement(self) -> None:
        field = make_field(11, 11)
        put_seed(field, 5, 5, energy=80.0)
        put_stem(field, 5, 6)
        put_worker(field, 5, 7, config.GREEN)

        sim = Simulation(field)
        sim.seeds[0].genome.crowding_avoidance = 1.0
        # Оба свободных места диагональны работнику и семени: подходящей
        # клетки с нулём занятых соседей нет, поэтому работник не строится.
        self.assertFalse(sim.seed_create_auto(config.GREEN))
        self.assertAlmostEqual(float(field.energy[5, 5]), 80.0, places=5)
        self.assertEqual(int((field.cell_type == config.GREEN).sum()), 1)

    def test_create_fails_without_energy(self) -> None:
        field = make_field(9, 9)
        put_seed(field, 4, 4, energy=config.WORKER_CREATE_COST - 0.1)
        put_stem(field, 4, 5)

        sim = Simulation(field)
        self.assertFalse(sim.seed_create_auto(config.GREEN))
        self.assertAlmostEqual(
            float(field.energy[4, 4]), config.WORKER_CREATE_COST - 0.1, places=5
        )
        self.assertEqual(int(field.cell_type[5, 4]), config.STEM)

    def test_move_leaves_new_stem_in_bfs(self) -> None:
        field = make_field(9, 9)
        put_seed(field, 4, 4, energy=80.0)
        put_stem(field, 4, 5)

        sim = Simulation(field)
        self.assertTrue(sim.seed_move(-1, 0))
        self.assertEqual(sim.rebuild_bfs(), 3)
        self.assertEqual(int(field.dist_seed[4, 3]), 0)
        self.assertEqual(int(field.dist_seed[4, 4]), 1)
        self.assertEqual(int(field.dist_seed[5, 4]), 2)


class SeedMoveTests(unittest.TestCase):
    def test_move_leaves_stem_and_carries_energy(self) -> None:
        field = make_field(7, 7)
        put_seed(field, 3, 3, energy=50.0)

        sim = Simulation(field)
        self.assertTrue(sim.seed_move(1, 0))

        self.assertEqual((sim.seed_x, sim.seed_y), (4, 3))
        self.assertEqual(int(field.cell_type[3, 3]), config.STEM)
        self.assertAlmostEqual(
            float(field.capacity[3, 3]), config.STEM_CAPACITY, places=5
        )
        self.assertAlmostEqual(float(field.energy[3, 3]), 0.0, places=5)
        self.assertEqual(int(field.cell_type[3, 4]), config.SEED)
        self.assertAlmostEqual(
            float(field.energy[3, 4]), 50.0 - config.SEED_MOVE_COST, places=5
        )
        self.assertEqual(int(field.organism_id[3, 3]), 1)
        self.assertEqual(int(field.organism_id[3, 4]), 1)
        self.assertTrue(sim.dirty)

        self.assertEqual(sim.rebuild_bfs(), 2)
        self.assertEqual(int(field.dist_seed[3, 3]), 1)

    def test_policy_builds_worker_when_stems_enough(self) -> None:
        field = make_field(11, 11)
        put_seed(field, 5, 5, energy=200.0)
        for x, y in ((5, 6), (6, 5), (5, 4)):
            put_stem(field, x, y)

        sim = Simulation(field)
        sim.seeds[0].genome.move_bias = 0.0
        sim.seeds[0].genome.duplicate_threshold = 10_000.0
        sim.seeds[0].genome.crowding_avoidance = 0.0
        action = sim.seed_step()

        # Трёх стеблей при нуле работников достаточно: семя стоит на месте,
        # а не тянет новый стебель, и создаёт работника.
        self.assertEqual(action, config.GREEN)
        self.assertEqual((sim.seed_x, sim.seed_y), (5, 5))
        self.assertEqual(int(field.cell_type[5, 5]), config.SEED)
        # Наружная сторона нижнего стебля (x=5, y=6) — дальше от семени.
        # Перебор теперь начинается с дальних от семени стеблей, поэтому при
        # равной оценке выбирается первый внешний край.
        self.assertEqual(int(field.cell_type[7, 5]), config.GREEN)

    def test_move_requires_energy_for_left_stem(self) -> None:
        field = make_field(7, 7)
        put_seed(field, 3, 3, energy=config.SEED_MOVE_COST - 0.1)

        sim = Simulation(field)
        self.assertFalse(sim.seed_move(1, 0))
        self.assertEqual((sim.seed_x, sim.seed_y), (3, 3))
        self.assertEqual(int(field.cell_type[3, 3]), config.SEED)
        self.assertAlmostEqual(
            float(field.energy[3, 3]), config.SEED_MOVE_COST - 0.1, places=5
        )

    def test_move_into_occupied_cell_fails(self) -> None:
        field = make_field(7, 7)
        put_seed(field, 3, 3, energy=50.0)
        put_stem(field, 4, 3)

        sim = Simulation(field)
        self.assertFalse(sim.seed_move(1, 0))
        self.assertEqual((sim.seed_x, sim.seed_y), (3, 3))
        self.assertAlmostEqual(float(field.energy[3, 3]), 50.0, places=5)

    def test_lone_seed_bootstraps_by_moving(self) -> None:
        field = make_field(7, 7)
        put_seed(field, 3, 3, energy=50.0)

        sim = Simulation(field)
        action = sim.seed_step()

        self.assertEqual(action, config.SEED_ACTION_MOVE)
        self.assertEqual(sim.last_seed_action, config.SEED_ACTION_MOVE)
        self.assertEqual(int(field.cell_type[3, 3]), config.STEM)
        self.assertEqual(int(field.cell_type[2, 3]), config.SEED)
        self.assertEqual((sim.seed_x, sim.seed_y), (3, 2))
        self.assertAlmostEqual(
            float(field.energy[2, 3]), 50.0 - config.SEED_MOVE_COST, places=5
        )

    def test_one_cell_action_per_tick(self) -> None:
        field = make_field(11, 11)
        put_seed(field, 5, 5, energy=200.0)
        put_stem(field, 5, 6)
        # Работник удерживает старый стебель от pruning, пока семя растёт.
        put_worker(field, 5, 7, config.GREEN)

        sim = Simulation(field)
        sim.seeds[0].genome.duplicate_threshold = 10_000.0
        filled_before = int((field.cell_type != config.EMPTY).sum())
        sim.tick()
        filled_after_one = int((field.cell_type != config.EMPTY).sum())
        self.assertEqual(filled_after_one, filled_before + 1)
        self.assertEqual(sim.last_seed_action, config.SEED_ACTION_MOVE)
        self.assertEqual(int(field.cell_type[5, 5]), config.STEM)

        sim.tick()
        filled_after_two = int((field.cell_type != config.EMPTY).sum())
        self.assertEqual(filled_after_two, filled_after_one + 1)
        self.assertEqual(sim.last_seed_action, config.SEED_ACTION_MOVE)

    def _growing_seed_sim(self) -> tuple[Field, Simulation]:
        field = make_field(31, 31)
        put_seed(field, 15, 15, energy=500.0)
        sim = Simulation(field)
        genome = sim.seeds[0].genome
        genome.shoot_threshold = 10_000.0
        genome.duplicate_threshold = 10_000.0
        genome.stems_per_worker = 10_000.0
        genome.stem_slack = 10_000.0
        genome.move_bias = 0.0
        return field, sim

    def test_seed_keeps_straight_heading(self) -> None:
        field, sim = self._growing_seed_sim()
        with mock.patch.object(config, "SEED_TURN_CHANCE", 0.0):
            for _ in range(5):
                self.assertEqual(sim.seed_step(), config.SEED_ACTION_MOVE)

        # Первое семя (uid=0) стартует вверх и продолжает идти прямо.
        self.assertEqual((sim.seed_y, sim.seed_x), (10, 15))
        ys, xs = np.nonzero(field.cell_type == config.STEM)
        self.assertEqual(set(xs.tolist()), {15})
        self.assertEqual(len(ys), 5)

    def test_seed_turns_only_after_min_straight_run(self) -> None:
        field, sim = self._growing_seed_sim()
        with mock.patch.object(config, "SEED_MIN_STRAIGHT", 3), mock.patch.object(
            config, "SEED_TURN_CHANCE", 1.0
        ):
            for _ in range(3):
                self.assertEqual(sim.seed_step(), config.SEED_ACTION_MOVE)
            self.assertEqual((sim.seed_y, sim.seed_x), (12, 15))

            self.assertEqual(sim.seed_step(), config.SEED_ACTION_MOVE)

        # После трёх клеток по прямой можно повернуть вбок, но не назад.
        self.assertEqual(sim.seed_y, 12)
        self.assertIn(sim.seed_x, (14, 16))

    def test_seed_turns_when_straight_ahead_is_blocked(self) -> None:
        field, sim = self._growing_seed_sim()
        sim.seeds[0].move_dir = 0
        sim.seeds[0].straight_steps = 1
        put_stem(field, 15, 14)

        self.assertEqual(sim.seed_step(), config.SEED_ACTION_MOVE)
        self.assertEqual(sim.seed_y, 15)
        self.assertIn(sim.seed_x, (14, 16))

    def test_seed_chooses_more_open_side(self) -> None:
        field = make_field(15, 15)
        put_seed(field, 7, 7, energy=100.0)
        put_stem(field, 7, 6)  # прямо впереди занято
        # Слева от семени тесно, справа — свободно.
        for x, y in ((5, 6), (5, 7), (5, 8), (6, 6), (6, 8), (7, 8)):
            put_stem(field, x, y)

        sim = Simulation(field, rng_seed=3)
        sim.seeds[0].move_dir = 0
        sim.seeds[0].straight_steps = 1

        self.assertEqual(sim.seed_step(), config.SEED_ACTION_MOVE)
        self.assertEqual((sim.seed_x, sim.seed_y), (8, 7))


class GrowthTests(unittest.TestCase):
    def test_growth_keeps_worker_list_consistent(self) -> None:
        field = Field(48, 48)
        from game.demo import seed_demo

        seed_demo(field)
        sim = Simulation(field, rng_seed=123)
        # Демо-семя стартует с 80 энергии; для проверки роста на 40 тиков
        # даём запас и отключаем размножение, чтобы исход зависел только от
        # роста организма, а не от случайного голода или отстрела.
        for state in sim.seeds:
            field.energy[state.y, state.x] = 10_000.0
            state.genome.shoot_threshold = 1_000_000.0
            state.genome.duplicate_threshold = 1_000_000.0
        stems_before = int((field.cell_type == config.STEM).sum())

        for _ in range(40):
            sim.tick()

        self.assertGreater(int((field.cell_type == config.STEM).sum()), stems_before)
        self.assertGreater(sim.worker_count, 0)
        self.assertGreater(sim.tick_count, 0)

        workers = np.argwhere(
            (field.cell_type == config.GREEN)
            | (field.cell_type == config.ORANGE)
            | (field.cell_type == config.BLUE)
        )
        # Инкрементальный список не должен содержать мёртвых или дубликаты:
        # иначе производство/инъекция обработают клетку дважды.
        self.assertEqual(sim.worker_count, len(workers))
        self.assertEqual(
            set(int(i) for i in sim.worker_idx[: sim.worker_count]),
            {int(y) * field.width + int(x) for y, x in workers},
        )

        # Каждый работник стоит вплотную к стеблю своего организма.
        height, width = field.shape
        for y, x in workers:
            org = int(field.organism_id[y, x])
            adjacent = False
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = (y + dy) % height, (x + dx) % width
                if (
                    field.cell_type[ny, nx] == config.STEM
                    and int(field.organism_id[ny, nx]) == org
                ):
                    adjacent = True
                    break
            self.assertTrue(adjacent)

        self.assertFalse((field.energy < 0).any())

    def test_workers_grow_along_outer_end_of_ray(self) -> None:
        field = Field(151, 151)
        put_seed(field, 75, 130, energy=10_000.0)
        sim = Simulation(field, rng_seed=1)
        state = sim.seeds[0]
        state.genome.shoot_threshold = 1_000_000.0
        state.genome.duplicate_threshold = 1_000_000.0
        state.genome.crowding_avoidance = 0.7

        with mock.patch.object(config, "SEED_TURN_CHANCE", 0.0):
            for _ in range(80):
                sim.tick()

        self.assertLess(sim.seeds[0].y, 110)
        ct = field.cell_type
        stems = np.argwhere(ct == config.STEM)
        workers = np.argwhere(
            (ct == config.GREEN) | (ct == config.ORANGE) | (ct == config.BLUE)
        )
        self.assertGreater(len(stems), 20)
        self.assertGreater(len(workers), 5)

        anchor_y, anchor_x = sim.org_anchor[1]
        stem_dist = np.hypot(stems[:, 0] - anchor_y, stems[:, 1] - anchor_x)
        worker_dist = np.hypot(workers[:, 0] - anchor_y, workers[:, 1] - anchor_x)
        # Листья доходят почти до верхушки луча, а не кучкуются у основания.
        self.assertGreaterEqual(worker_dist.max(), stem_dist.max() * 0.7)
        self.assertGreater(
            workers[:, 0].max() - workers[:, 0].min(),
            (stems[:, 0].max() - stems[:, 0].min()) * 0.5,
        )
        # Луч узкий: организм растёт вдоль, а не сбивается в ширину.
        self.assertLessEqual(workers[:, 1].max() - workers[:, 1].min(), 6)


if __name__ == "__main__":
    unittest.main()
