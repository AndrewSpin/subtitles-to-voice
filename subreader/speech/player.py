"""Playback from the queue through a permanently open audio stream.

Synthesis puts chunks via push() and does not wait for playback: the audio is taken
in the sound card callback (fill). If the synthesis thread wrote to the stream with a
blocking write(), the sound would come in jerks (verified in the PoC with XTTS).
"""

import threading
import time
from collections import deque
from typing import Callable

import numpy as np


class _Piece:
    __slots__ = ("audio", "pos", "on_start", "on_end", "start_at")

    def __init__(self, audio, on_start, on_end, start_at=None):
        self.audio = audio
        self.pos = 0
        self.on_start = on_start
        self.on_end = on_end
        self.start_at = start_at  # perf_counter: do not start earlier (audio headroom before a phrase starts)


class AudioPlayer:
    def __init__(self, sample_rate: int, device: int | str | None = None,
                 keepalive_db: float | None = None, clock: Callable[[], float] = time.perf_counter):
        self.sample_rate = sample_rate
        self.device = device
        self.clock = clock
        # inaudible noise in the pauses (dB from full scale): otherwise built-in speakers
        # and Bluetooth fall asleep from digital zeros, and the first phrase is 1-2 s late
        self._keepalive = None if keepalive_db is None else float(10 ** (keepalive_db / 20))
        self._rng = np.random.default_rng()
        self._pieces: deque[_Piece] = deque()
        self._lock = threading.Lock()
        self._stream = None
        # underrun in the middle of an utterance: the sound ran out, but the end of the utterance (the chunk with on_end) has not come yet
        self._open = False          # the utterance is sounding, its end has not arrived yet
        self._in_gap = False
        self._gaps, self._gap_sec = 0, 0.0
        self.last_gaps: tuple[int, float] = (0, 0.0)  # for the last utterance to finish playing: (gaps, seconds)

    def push(self, audio: np.ndarray, on_start: Callable[[], None] | None = None,
             on_end: Callable[[], None] | None = None, start_at: float | None = None) -> _Piece:
        """Put a chunk in the queue. Callbacks are called from the audio thread - they must be fast.

        start_at (clock() time) - the chunk will not start sounding earlier: the player builds up audio headroom while
        synthesis is slower than speech. It waits only when its turn comes; release() - start at once."""
        piece = _Piece(np.asarray(audio, dtype=np.float32).reshape(-1), on_start, on_end, start_at)
        with self._lock:
            self._pieces.append(piece)
        return piece

    def release(self, piece: _Piece) -> None:
        """Remove the wait from a chunk (phrase synthesis finished - nothing more to accumulate)."""
        with self._lock:
            piece.start_at = None

    def clear(self) -> None:
        with self._lock:
            self._pieces.clear()

    @property
    def remaining_sec(self) -> float:
        with self._lock:
            samples = sum(len(p.audio) - p.pos for p in self._pieces)
        return samples / self.sample_rate

    def fill(self, outdata: np.ndarray) -> None:
        """Fill the sound card buffer (frames x 1); the missing part is silence."""
        frames = len(outdata)
        written = 0
        callbacks = []
        with self._lock:
            while written < frames and self._pieces:
                p = self._pieces[0]
                if p.pos == 0 and p.start_at is not None:
                    if self.clock() < p.start_at:
                        break  # building up headroom: silence, not a gap (the utterance has not started yet)
                    p.start_at = None
                if p.pos == 0 and p.on_start:
                    callbacks.append(p.on_start)
                n = min(frames - written, len(p.audio) - p.pos)
                if n:
                    self._open, self._in_gap = True, False
                outdata[written:written + n, 0] = p.audio[p.pos:p.pos + n]
                p.pos += n
                written += n
                if p.pos >= len(p.audio):
                    self._pieces.popleft()
                    if p.on_end:
                        self.last_gaps = (self._gaps, self._gap_sec)
                        self._open, self._in_gap, self._gaps, self._gap_sec = False, False, 0, 0.0
                        callbacks.append(p.on_end)
            if written < frames and self._open:
                if not self._in_gap:
                    self._gaps += 1
                    self._in_gap = True
                self._gap_sec += (frames - written) / self.sample_rate
        if self._keepalive is None or written == frames:
            outdata[written:, 0] = 0
        else:
            outdata[written:, 0] = self._rng.uniform(-self._keepalive, self._keepalive, frames - written)
        for cb in callbacks:
            cb()

    def start(self) -> None:
        import sounddevice as sd

        self._stream = sd.OutputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32", latency="low",
            device=self.device, callback=lambda outdata, frames, t, status: self.fill(outdata))
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
