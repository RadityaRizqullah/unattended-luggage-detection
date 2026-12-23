"""Unit tests for the video unattended luggage persistence tracker."""

from __future__ import annotations

from luggage_detector.inference.tracker import UnattendedPersistenceTracker


def test_persistence_confirmation_and_pruning() -> None:
    tracker = UnattendedPersistenceTracker(
        min_persistence_frames=3,
        min_persistence_seconds=0.2,
        max_disappeared_frames=2,
        fps=10.0,
    )

    # Frame 0: track 1 appears (1 frame, 0.0s) -> not confirmed
    s0 = tracker.update(0, [1])
    assert not s0[1].confirmed

    # Frame 1: track 1 seen again (2 frames, 0.1s) -> not confirmed
    s1 = tracker.update(1, [1])
    assert not s1[1].confirmed

    # Frame 2: track 1 seen 3rd time (3 frames, 0.2s) -> confirmed!
    s2 = tracker.update(2, [1])
    assert s2[1].confirmed
    assert s2[1].seen_frames == 3

    # Frames 3..6: track 1 disappears for > max_disappeared_frames (2) -> pruned
    tracker.update(3, [])
    tracker.update(4, [])
    tracker.update(5, [])

    # Frame 6: track 1 reappears as a fresh track -> not confirmed yet
    s6 = tracker.update(6, [1])
    assert not s6[1].confirmed
    assert s6[1].seen_frames == 1
