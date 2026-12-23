"""Temporal persistence tracker for confirming unattended luggage alerts in video."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrackState:
    """Internal state for a tracked object."""

    track_id: int
    first_frame: int
    last_frame: int
    seen_frames: int = 1
    confirmed: bool = False


@dataclass(frozen=True)
class TrackStatus:
    """Public status returned after updating a track."""

    track_id: int
    seen_frames: int
    elapsed_seconds: float
    confirmed: bool


class UnattendedPersistenceTracker:
    """Filters transient false-positive unattended luggage detections over time.

    A tracked ``unattended_luggage`` object is only marked ``confirmed=True`` after it
    persists for at least ``min_persistence_frames`` frames and ``min_persistence_seconds``
    seconds (whichever is larger when both are > 0). Brief occlusions shorter than
    ``max_disappeared_frames`` do not reset the track.
    """

    def __init__(
        self,
        min_persistence_frames: int = 10,
        min_persistence_seconds: float = 1.5,
        max_disappeared_frames: int = 15,
        fps: float = 30.0,
    ) -> None:
        self.min_persistence_frames = max(1, int(min_persistence_frames))
        self.min_persistence_seconds = max(0.0, float(min_persistence_seconds))
        self.max_disappeared_frames = max(1, int(max_disappeared_frames))
        self.fps = max(1e-3, float(fps))
        self._tracks: dict[int, TrackState] = {}

    def update(self, frame_idx: int, active_track_ids: list[int]) -> dict[int, TrackStatus]:
        """Update tracker with track IDs observed in the current frame."""
        statuses: dict[int, TrackStatus] = {}
        seen_now = set(active_track_ids)

        for tid in active_track_ids:
            if tid not in self._tracks:
                self._tracks[tid] = TrackState(track_id=tid, first_frame=frame_idx, last_frame=frame_idx)
            else:
                state = self._tracks[tid]
                state.last_frame = frame_idx
                state.seen_frames += 1

            state = self._tracks[tid]
            elapsed_seconds = (frame_idx - state.first_frame) / self.fps
            frames_ok = state.seen_frames >= self.min_persistence_frames
            time_ok = elapsed_seconds >= self.min_persistence_seconds
            if frames_ok and time_ok:
                state.confirmed = True

            statuses[tid] = TrackStatus(
                track_id=tid,
                seen_frames=state.seen_frames,
                elapsed_seconds=elapsed_seconds,
                confirmed=state.confirmed,
            )

        # Prune stale tracks that disappeared for too long
        stale_ids = [
            tid
            for tid, state in self._tracks.items()
            if tid not in seen_now and (frame_idx - state.last_frame) > self.max_disappeared_frames
        ]
        for tid in stale_ids:
            del self._tracks[tid]

        return statuses
