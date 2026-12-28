"""
test module for the axolotl.utis.data module
"""

import unittest

import torch
from torch.optim import SGD

from axolotl.utils.schedulers import (
    JaggedLRRestartScheduler,
    get_cosine_schedule_with_min_lr,
    get_cosine_schedule_with_warmup_decay_constant,
)


class TestCosineConstantLr(unittest.TestCase):
    """
    test class for encode pretraining and md5 helper
    """

    def setUp(self):
        self.train_steps = 1000
        self.warmup_steps = 10
        self.min_lr_ratio = 0.1
        self.constant_lr_ratio = 0.8
        self._lr = 0.01
        self.optimizer = SGD([torch.tensor(1)], lr=self._lr)
        self.lr_scheduler = get_cosine_schedule_with_warmup_decay_constant(
            self.optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=self.train_steps,
            min_lr_ratio=self.min_lr_ratio,
            constant_lr_ratio=self.constant_lr_ratio,
        )

    def test_schedulers(self):
        self.assertEqual(self.lr_scheduler.get_last_lr()[0], 0)
        for _ in range(self.warmup_steps):
            self.optimizer.step()
            self.lr_scheduler.step()
        self.assertEqual(self.lr_scheduler.get_last_lr()[0], self._lr)
        constant_step = int(self.train_steps * self.constant_lr_ratio)
        remaining_step = self.train_steps - constant_step
        for _ in range(constant_step):
            self.optimizer.step()
            self.lr_scheduler.step()
        self.assertEqual(
            self.lr_scheduler.get_last_lr()[0], self._lr * self.min_lr_ratio
        )
        for _ in range(remaining_step):
            self.optimizer.step()
            self.lr_scheduler.step()
        self.assertEqual(
            self.lr_scheduler.get_last_lr()[0], self._lr * self.min_lr_ratio
        )


class TestCosineMinLr(unittest.TestCase):
    def test_clamps_to_min_lr_after_training_steps(self):
        base_lr = 0.01
        min_lr_ratio = 0.1
        warmup_steps = 10
        train_steps = 50
        optimizer = SGD([torch.tensor(1.0)], lr=base_lr)
        scheduler = get_cosine_schedule_with_min_lr(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=train_steps,
            min_lr_ratio=min_lr_ratio,
        )

        self.assertAlmostEqual(scheduler.get_last_lr()[0], 0.0)
        for _ in range(warmup_steps):
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(scheduler.get_last_lr()[0], base_lr)

        # Advance to end of training steps
        for _ in range(train_steps - warmup_steps):
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(scheduler.get_last_lr()[0], base_lr * min_lr_ratio)

        # Stepping past num_training_steps must stay at min_lr, not rebound to max_lr
        for _ in range(train_steps):
            optimizer.step()
            scheduler.step()
            self.assertAlmostEqual(scheduler.get_last_lr()[0], base_lr * min_lr_ratio)

    def test_warmup_equals_training_steps_does_not_oscillate(self):
        base_lr = 0.01
        min_lr_ratio = 0.1
        optimizer = SGD([torch.tensor(1.0)], lr=base_lr)
        scheduler = get_cosine_schedule_with_min_lr(
            optimizer,
            num_warmup_steps=5,
            num_training_steps=5,
            min_lr_ratio=min_lr_ratio,
        )

        for _ in range(5):
            optimizer.step()
            scheduler.step()
        for _ in range(5):
            self.assertAlmostEqual(scheduler.get_last_lr()[0], base_lr * min_lr_ratio)
            optimizer.step()
            scheduler.step()


class TestJaggedLRRestartScheduler(unittest.TestCase):
    def test_load_state_dict_does_not_mutate_input(self):
        optimizer = SGD([torch.tensor(1.0)], lr=0.01)
        inner = get_cosine_schedule_with_min_lr(
            optimizer, num_warmup_steps=2, num_training_steps=20, min_lr_ratio=0.1
        )
        scheduler = JaggedLRRestartScheduler(
            optimizer,
            inner,
            jagged_restart_steps=5,
            jagged_restart_warmup_steps=2,
            jagged_restart_anneal_steps=1,
            min_lr_scale=0.01,
        )
        for _ in range(6):
            optimizer.step()
            scheduler.step()

        saved = scheduler.state_dict()
        self.assertIn("inner_schedule_state", saved)

        opt2 = SGD([torch.tensor(1.0)], lr=0.01)
        inner2 = get_cosine_schedule_with_min_lr(
            opt2, num_warmup_steps=2, num_training_steps=20, min_lr_ratio=0.1
        )
        sched2 = JaggedLRRestartScheduler(
            opt2,
            inner2,
            jagged_restart_steps=5,
            jagged_restart_warmup_steps=2,
            jagged_restart_anneal_steps=1,
            min_lr_scale=0.01,
        )
        sched2.load_state_dict(saved)
        self.assertIn("inner_schedule_state", saved)

        # Loading the same state_dict a second time must still succeed
        sched2.load_state_dict(saved)
        self.assertEqual(sched2.last_epoch, scheduler.last_epoch)
        self.assertEqual(sched2.get_last_lr(), scheduler.get_last_lr())


if __name__ == "__main__":
    unittest.main()
