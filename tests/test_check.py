"""The gate passes a sound submission and names what is wrong with one that is not; it leaves no run behind."""
from pathlib import Path
import pytest
from harness import flops
from harness.check import Result, check
from tests.test_run import LEARNER, world                                  # noqa: F401  (world is a fixture)

STRETCH: int = 3000                                                        # half way is 1500: carried on from 1024


def gate(world: tuple[Path, Path, Path], config: str = 'a') -> dict[str, Result]:                # noqa: F811
    folder, dataset_file, data_file = world
    return {r.name: r for r in check(folder, config, dataset_file, data_file, STRETCH)}


def rewrite(world: tuple[Path, Path, Path], old: str, new: str) -> None:                         # noqa: F811
    """Change the submission's code: `old` must be in it."""
    assert old in LEARNER
    (world[0] / 'algorithm.py').write_text(LEARNER.replace(old, new))


def test_a_sound_submission_passes_every_check(world: tuple[Path, Path, Path]) -> None:          # noqa: F811
    results = gate(world)
    assert list(results) == ['runs', 'determinism', 'resume', 'flops']
    assert all(r.passed for r in results.values())
    assert '1024 bytes' in results['resume'].detail and 'the harness counted' in results['flops'].detail


def test_nothing_is_left_in_the_submission(world: tuple[Path, Path, Path]) -> None:              # noqa: F811
    gate(world)
    assert sorted(p.name for p in world[0].iterdir()) == ['algorithm.py', 'configs']
    assert not (world[0].parent / 'ckpts').exists()


def test_a_run_that_differs_from_one_time_to_the_next_fails_determinism(
        world: tuple[Path, Path, Path]) -> None:                                                 # noqa: F811
    results = gate(world, 'wild')
    assert results['runs'].passed and results['determinism'].passed is False
    assert 'where the first run has' in results['determinism'].detail


def test_a_state_that_leaves_something_out_fails_resume(world: tuple[Path, Path, Path]) -> None:  # noqa: F811
    rewrite(world, "self.table, self.last, self.seen = state['table'], state['last'], state['seen']",
            "self.last, self.seen = state['last'], state['seen']")         # the table is not taken up again
    results = gate(world)
    assert results['determinism'].passed and results['resume'].passed is False


def test_without_state_dict_resume_does_not_apply(world: tuple[Path, Path, Path]) -> None:       # noqa: F811
    rewrite(world, 'def state_dict(self)', 'def not_state_dict(self)')
    results = gate(world)
    assert results['resume'].passed is None and all(r.passed is not False for r in results.values())


def test_a_report_far_below_the_count_fails_flops(world: tuple[Path, Path, Path],                # noqa: F811
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(flops, 'TOLERANCE', 0.01)                          # as if it reported a hundredth
    results = gate(world)
    assert results['determinism'].passed and results['flops'].passed is False
    assert 'the harness counted' in results['flops'].detail


def test_a_run_that_diverges_fails_at_once(world: tuple[Path, Path, Path]) -> None:              # noqa: F811
    results = gate(world, 'blowup')
    assert list(results) == ['runs'] and results['runs'].passed is False
    assert 'diverged' in results['runs'].detail
