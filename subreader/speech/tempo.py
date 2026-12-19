"""Потоковая обработка речи Qwen: сокращение пауз, темп без изменения высоты, сдвиг высоты.

PauseTrimmer — тишина длиннее max_pause урезается (паузы — 20–48 % звука Qwen, замер 14.12.2026).
TempoStream — фильтры ffmpeg через PyAV: asetrate (высота) -> atempo (WSOLA — тот же, на котором
слушали образцы ×1,15) -> aresample -> float32.
На вход — куски int16 по мере синтеза, на выход — float32 с частотой плеера.
Первый звук на выходе появляется после ~50–70 мс входа (окно atempo).
"""

import numpy as np


class PauseTrimmer:
    """Потоково урезает тишину: внутри фразы оставляет не больше max_pause, в начале — lead."""

    def __init__(self, rate: int, max_pause: float = 0.15, lead: float = 0.03, threshold: float = 300.0):
        self.frame = max(1, rate // 100)          # 10 мс
        self.max_keep = int(max_pause * rate)
        self.lead_keep = int(lead * rate)
        self.threshold = threshold                # RMS int16 (~−40 дБ)
        self._buf = np.zeros(0, dtype=np.int16)
        self._silent = 0
        self._started = False

    def feed(self, pcm16: np.ndarray, trim: bool = True) -> np.ndarray:
        """trim=False — паузы внутри фразы не трогать (мало звука в запасе: пауза лучше обрыва слова)."""
        buf = np.concatenate([self._buf, np.asarray(pcm16, dtype=np.int16).reshape(-1)])
        n = len(buf) // self.frame * self.frame
        self._buf = buf[n:]
        out = []
        for i in range(0, n, self.frame):
            fr = buf[i:i + self.frame]
            if np.sqrt(np.mean(fr.astype(np.float32) ** 2)) < self.threshold:
                if not self._started:
                    keep = self.lead_keep - self._silent
                else:
                    keep = (self.max_keep if trim else len(fr) + self._silent) - self._silent
                if keep > 0:
                    out.append(fr[:keep])
                self._silent += len(fr)
            else:
                self._started = True
                self._silent = 0
                out.append(fr)
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int16)

    def flush(self) -> np.ndarray:
        rest, self._buf = self._buf, np.zeros(0, dtype=np.int16)
        return rest if self._started and self._silent == 0 else np.zeros(0, dtype=np.int16)


class LeadTrimmer:
    """Потоково срезает тишину только в начале фразы; паузы внутри не трогает.

    У клонов Qwen 1.7B Base фраза начинается с ~0,48 с тишины (дубли песочницы, 15.12.2026) —
    плеер честно её играл, и слово звучало на 0,4 с позже. Поиск начала речи — один проход numpy
    по 10-мс кусочкам (~0,03 мс на первый кусок сервера), после первой речи звук идёт без проверки.
    """

    def __init__(self, rate: int, keep: float = 0.03, max_cut: float = 0.6, threshold: float = 300.0):
        self.rate = rate
        self.frame = max(1, rate // 100)          # 10 мс
        self.keep = int(keep * rate)              # тишины оставить перед словом
        self.max_cut = int(max_cut * rate)        # больше не срезать (тихое начало слова не потерять)
        self.threshold = threshold                # RMS int16 (~−40 дБ), как у PauseTrimmer
        self._buf = np.zeros(0, dtype=np.int16)
        self._cut = 0
        self.done = False

    @property
    def cut_sec(self) -> float:
        return self._cut / self.rate

    def feed(self, pcm16: np.ndarray) -> np.ndarray:
        pcm16 = np.asarray(pcm16, dtype=np.int16).reshape(-1)
        if self.done:
            return pcm16
        buf = np.concatenate([self._buf, pcm16])
        n = len(buf) // self.frame * self.frame
        fr = buf[:n].reshape(-1, self.frame).astype(np.float32)
        loud = np.flatnonzero(np.sqrt((fr * fr).mean(axis=1)) >= self.threshold)
        silent_end = int(loud[0]) * self.frame if len(loud) else n
        drop = min(max(0, silent_end - self.keep), self.max_cut - self._cut)
        self._cut += drop
        if len(loud) or self._cut >= self.max_cut:
            self.done = True
            self._buf = np.zeros(0, dtype=np.int16)
            return buf[drop:]
        self._buf = buf[drop:]  # оставленная тишина и неразобранный хвост — до следующего куска
        return np.zeros(0, dtype=np.int16)

    def flush(self) -> np.ndarray:
        """Конец фразы: если речь так и не началась — вся фраза тишина, отдавать нечего."""
        rest, self._buf = self._buf, np.zeros(0, dtype=np.int16)
        return rest if self.done else np.zeros(0, dtype=np.int16)


class TempoStream:
    def __init__(self, in_rate: int, out_rate: int, tempo: float = 1.0, pitch: float = 0.0):
        """tempo — множитель скорости; pitch — сдвиг высоты в полутонах (тембр сдвигается вместе с ней)."""
        import av.filter

        if not 0.5 <= tempo <= 2.0:
            raise ValueError(f"темп {tempo} вне 0.5..2.0")
        if not -12 <= pitch <= 12:
            raise ValueError(f"сдвиг высоты {pitch} вне -12..12 полутонов")
        self.in_rate = in_rate
        self._slice = max(1, in_rate // 50)
        self._pts = 0
        g = av.filter.Graph()
        nodes = [g.add_abuffer(format="s16", sample_rate=in_rate, layout="mono", time_base=f"1/{in_rate}")]
        k = 2 ** (pitch / 12)
        if abs(k - 1.0) > 1e-3:
            # asetrate ускоряет и повышает в k раз; atempo возвращает скорость, высота остаётся
            nodes.append(g.add("asetrate", str(round(in_rate * k))))
            tempo /= k
        if abs(tempo - 1.0) > 1e-3:
            nodes.append(g.add("atempo", f"{tempo:.4f}"))
        if out_rate != in_rate or abs(k - 1.0) > 1e-3:
            nodes.append(g.add("aresample", str(out_rate)))
        nodes.append(g.add("aformat", "sample_fmts=flt:channel_layouts=mono"))
        nodes.append(g.add("abuffersink"))
        for a, b in zip(nodes, nodes[1:]):
            a.link_to(b)
        g.configure()
        self._graph = g

    def feed(self, pcm16: np.ndarray) -> np.ndarray:
        """Добавить кусок int16; вернуть то, что уже готово (может быть пусто)."""
        import av

        pcm16 = np.ascontiguousarray(pcm16, dtype=np.int16).reshape(1, -1)
        if pcm16.shape[1] == 0:
            return np.zeros(0, dtype=np.float32)
        out = []
        # граф отдаёт звук с опозданием на один поданный кадр: большой кусок (у сервера ~0,1–0,2 с)
        # ждал бы следующего целиком, поэтому подаём по 20 мс
        for i in range(0, pcm16.shape[1], self._slice):
            part = np.ascontiguousarray(pcm16[:, i:i + self._slice])
            frame = av.AudioFrame.from_ndarray(part, format="s16", layout="mono")
            frame.sample_rate = self.in_rate
            frame.pts = self._pts
            self._pts += part.shape[1]
            self._graph.push(frame)
            out.append(self._pull())
        return np.concatenate(out)

    def flush(self) -> np.ndarray:
        """Конец фразы: отдать остаток."""
        self._graph.push(None)
        return self._pull()

    def _pull(self) -> np.ndarray:
        import av

        out = []
        while True:
            try:
                frame = self._graph.pull()
            except (av.BlockingIOError, av.EOFError):
                break
            out.append(frame.to_ndarray().reshape(-1))
        return np.concatenate(out).astype(np.float32, copy=False) if out else np.zeros(0, dtype=np.float32)
