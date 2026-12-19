"""Видео, карта захвата или камера телефона -> текст субтитров -> реплики -> озвучка.

    python -m subreader.app capture|camera|ipcam [--show] [--no-audio] [--roi x0,y0,x1,y1] [--config config.yaml]
    python -m subreader.app ВИДЕО  [--show] [--no-audio] [--fast]
    python -m subreader.app --list-cameras | --list-devices

capture         HDMI-карта захвата (секция capture в config.yaml);
camera          камера телефона через scrcpy (секция camera в config.yaml);
ipcam           камера телефона через приложение IP Webcam, фокус и экспозиция фиксированы (секция ipcam);
--show          окно с кадром, найденными строками и областью поиска (навести телефон);
                R в окне — заново выделить область поиска мышью;
--roi           область поиска субтитров, доли кадра (иначе с камеры — выделить мышью
                на первом кадре; Esc — искать во всём кадре ниже vision.search_from);
--fast          для файла: без реального темпа (кадры подряд, как можно быстрее);
--no-audio      не озвучивать (не грузить Silero и Qwen), только печатать.
--no-game-audio capture: не выводить звук игры с карты захвата на колонки (секция game_audio).
Область поиска в config.yaml не хранится: задаётся при каждом запуске.
Выход: Ctrl+C в консоли или Esc/q в окне.
"""

import argparse
import sys
import time

import cv2
import numpy as np

from subreader.app.config import AppConfig
from subreader.app.metrics import LatencyTracker
from subreader.speech import SpeechConfig
from subreader.text import TextConfig, build_processor
from subreader.vision import SubtitleReader, VisionConfig
from subreader.vision.camera import CameraConfig, ScrcpyCameraSource, list_cameras
from subreader.vision.detect import TextDetector
from subreader.vision.ocr import make_engine, make_recognizer
from subreader.vision.source import VideoFileSource

WINDOW = "sub-reader"


def _roi_arg(text: str) -> tuple[float, float, float, float]:
    try:
        v = tuple(float(x) for x in text.split(","))
    except ValueError:
        v = ()
    if len(v) != 4:
        raise argparse.ArgumentTypeError("нужно четыре числа через запятую: x0,y0,x1,y1")
    return v


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="subreader.app", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="capture (карта захвата), camera (scrcpy), ipcam (IP Webcam) или путь к видеофайлу")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--no-audio", action="store_true", help="не озвучивать, только печатать")
    ap.add_argument("--no-game-audio", action="store_true", help="capture: не выводить звук игры на колонки")
    ap.add_argument("--fast", action="store_true", help="файл: без реального темпа видео")
    ap.add_argument("--show", action="store_true", help="окно предпросмотра")
    ap.add_argument("--record", metavar="ПУТЬ.mkv", help="capture/ipcam: писать поток JPEG как есть в mkv (потом: python -m subreader.app ПУТЬ.mkv --fast)")
    ap.add_argument("--debug-dir", help="сохранять сюда кадры (раз в 2 с и при каждом OCR)")
    ap.add_argument("--roi", type=_roi_arg, help="область поиска субтитров: x0,y0,x1,y1 (доли кадра)")
    ap.add_argument("--list-cameras", action="store_true", help="показать камеры телефона и выйти")
    ap.add_argument("--list-devices", action="store_true", help="показать устройства видеозахвата Windows и выйти")
    a = ap.parse_args(argv)
    if not a.source and not a.list_cameras and not a.list_devices:
        ap.error("укажите capture, camera, ipcam или путь к видео")
    if a.record and a.source not in ("capture", "ipcam"):
        ap.error("--record работает только с capture и ipcam")
    return a


def limit_fps(frames, max_fps: float):
    """Пропускать кадры чаще max_fps (по времени кадра t); 0 — все кадры."""
    if not max_fps or max_fps <= 0:
        yield from frames
        return
    period = 1.0 / max_fps
    last = None
    try:
        for frame, t in frames:
            # допуск 10 %: у файла 30 кадр/с при пределе 15 берётся ровно каждый второй
            if last is None or t - last >= period * 0.9:
                last = t
                yield frame, t
    finally:
        if hasattr(frames, "close"):
            frames.close()  # закрыть источник (камеру), когда закрывают нас


LIVE_SOURCES = ("capture", "camera", "ipcam")


def make_source(source: str, camera_cfg: CameraConfig, fast: bool, ipcam_cfg=None, max_fps: float = 0.0,
                capture_cfg=None, decoder=None, recorder=None):
    if source == "capture":
        from subreader.vision.capture import CaptureConfig, CaptureSource

        src = CaptureSource(capture_cfg or CaptureConfig(), log=lambda m: print(m, flush=True), max_fps=max_fps,
                            decoder=decoder)
        src.recorder = recorder
        return src
    if source == "ipcam":
        from subreader.vision.ipcam import IpCamConfig, IpCamSource

        src = IpCamSource(ipcam_cfg or IpCamConfig(), log=lambda m: print(m, flush=True), max_fps=max_fps,
                          decoder=decoder)
        src.recorder = recorder
        return src
    if source == "camera":
        return ScrcpyCameraSource(camera_cfg, log=lambda m: print(m, flush=True))
    return VideoFileSource(source, realtime=not fast)


def reconnecting(make, log=print, delay: float = 2.0, max_retries: int | None = None):
    """Кадры из источника; живую камеру при обрыве (телефон погас, просел Wi-Fi)
    переподключаем, а не выходим. Файл читается один раз."""
    retries = 0
    while True:
        source = make()
        try:
            yield from source
        except (RuntimeError, TimeoutError, OSError) as e:
            if not getattr(source, "live", False):
                raise
            log(f"Камера: {e}")
        finally:
            if hasattr(source, "stop"):
                source.stop()
        if not getattr(source, "live", False):
            return
        if max_retries is not None and retries >= max_retries:
            return
        retries += 1
        log(f"Переподключаюсь к камере (попытка {retries})...")
        time.sleep(delay)


class DebugSaver:
    """--debug-dir: снимок кадра раз в every_sec и кадр каждого запуска OCR — чтобы
    потом посмотреть, что видела камера, когда реплика не распозналась."""

    def __init__(self, folder, every_sec: float = 2.0):
        from pathlib import Path

        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.every = every_sec
        self._next = None
        self._n = 0

    def tick(self, frame: np.ndarray, t: float, n_boxes: int) -> str | None:
        if self._next is not None and t < self._next:
            return None
        self._next = t + self.every
        self._n += 1
        name = f"snap_{self._n:05d}.jpg"
        cv2.imwrite(str(self.dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return f"[отладка] {name}: строк текста {n_boxes}"

    def ocr(self, frame: np.ndarray, n: int) -> None:
        cv2.imwrite(str(self.dir / f"ocr_{n:04d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])


def roi_from_selection(rect, scale: float, shape) -> tuple[float, float, float, float] | None:
    """Прямоугольник (x, y, w, h) из окна предпросмотра (масштаб scale) -> доли кадра."""
    x, y, w, h = rect
    if w <= 0 or h <= 0:
        return None
    H, W = shape[:2]
    return tuple(round(v, 3) for v in (x / scale / W, y / scale / H, (x + w) / scale / W, (y + h) / scale / H))


def make_decoder(source: str, cfg: VisionConfig, show: bool):
    """Карта захвата и IP Webcam шлют JPEG: распаковывать только область поиска (jpeg.py).
    None — распаковывать целиком, как раньше."""
    if source not in ("capture", "ipcam") or not cfg.decode_roi:
        return None
    from subreader.vision.jpeg import FrameDecoder, load_turbojpeg

    tj = load_turbojpeg(cfg.turbojpeg_dll or None, log=lambda m: print(m, flush=True))
    if tj is None:
        return None
    return FrameDecoder(tj, full_every=cfg.full_frame_every if show else 0)


def decode_area(cfg: VisionConfig) -> tuple[float, float, float, float]:
    """Что распаковывать: область поиска или, если её нет, всё ниже search_from (как SubtitleReader)."""
    return tuple(cfg.roi) if cfg.roi else (0.0, cfg.search_from, 1.0, 1.0)


def ask_roi(frame: np.ndarray, current=None):
    """Выделить мышью область поиска субтитров на кадре. Enter — готово; Esc или пустое
    выделение — оставить current (при запуске — None: весь кадр ниже search_from)."""
    scale = 960 / frame.shape[1]
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    print("Обведите мышью область, где бывают субтитры (с запасом), Enter — готово, "
          "Esc — оставить как было.", flush=True)
    title = "sub-reader: область субтитров"
    rect = cv2.selectROI(title, small, showCrosshair=False)
    cv2.destroyWindow(title)
    roi = roi_from_selection(rect, scale, frame.shape)
    if roi is None:
        print("Область не изменена." if current else "Область не задана: ищу во всём кадре ниже search_from.",
              flush=True)
        return current
    print(f"Область поиска: --roi {','.join(f'{v:g}' for v in roi)}", flush=True)
    return roi


def draw_overlay(frame: np.ndarray, boxes, text: str, width: int = 960, roi=None) -> np.ndarray:
    """Уменьшенная копия кадра с найденными строками (текст печатается в консоль: OpenCV не пишет кириллицу)."""
    k = width / frame.shape[1]
    out = cv2.resize(frame, (width, round(frame.shape[0] * k)), interpolation=cv2.INTER_AREA)
    if roi:
        from subreader.vision.roi import roi_pixels

        x0, y0, x1, y1 = roi_pixels(frame.shape, roi)
        cv2.rectangle(out, (int(x0 * k), int(y0 * k)), (int(x1 * k) - 1, int(y1 * k) - 1), (0, 255, 255), 1)
    for b in boxes:
        cv2.rectangle(out, (int(b.x0 * k), int(b.y0 * k)), (int(b.x1 * k), int(b.y1 * k)), (0, 255, 0), 2)
    cv2.putText(out, f"lines: {len(boxes)}   R - area", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return out


def start_game_audio(args):
    """Звук приставки приходит только в карту захвата: вывести его на колонки."""
    if args.source != "capture" or args.no_game_audio:
        return None
    from subreader.speech.passthrough import GameAudio, GameAudioConfig

    cfg = GameAudioConfig.from_yaml(args.config)
    if not cfg.enabled:
        return None
    ga = GameAudio(cfg, log=lambda m: print(m, flush=True))
    try:
        ga.start()
    except Exception as e:  # без звука игры распознавание и озвучка всё равно нужны
        print(f"Звук игры не выведен: {e}", flush=True)
        ga.stop()
        return None
    return ga


def build_engine_for(args, speech_cfg: SpeechConfig, tracker: LatencyTracker):
    """Движок озвучки (Silero + Qwen) или None при --no-audio."""
    if args.no_audio:
        return None
    from subreader.speech import build_engine

    print("Загрузка Silero...", flush=True)
    engine = build_engine(speech_cfg, on_event=tracker.on_event, log=lambda m: print(m, flush=True))
    qwen_router = getattr(engine.router, "qwen", None)
    if qwen_router is not None:
        qwen_router.tts.log_ahead = True  # замер рывков: какой запас звука был нужен
    if speech_cfg.engine == "qwen" and args.source not in LIVE_SOURCES:
        # видео не ждёт: без этого первые реплики файла прозвучат голосом Silero
        print("Жду Qwen...", flush=True)
        if not engine.router.qwen.tts.wait_ready(speech_cfg.qwen.startup_timeout_sec):
            print("Qwen не готов, озвучка Silero", flush=True)
    return engine


def build_reader(vision_cfg: VisionConfig) -> SubtitleReader:
    """Читатель субтитров: детектор строк RapidOCR + распознавание (Windows OCR или RapidOCR)."""
    print("Загрузка OCR...", flush=True)
    ocr_engine = make_engine(vision_cfg)  # RapidOCR: детектор строк (и распознавание, если ocr_engine: rapid)
    recognizer = make_recognizer(vision_cfg, ocr_engine, log=lambda m: print(m, flush=True))
    print(f"Распознавание строк: {'Windows OCR' if type(recognizer).__name__ == 'WindowsRecognizer' else 'RapidOCR'}",
          flush=True)
    return SubtitleReader(vision_cfg, recognizer, TextDetector(vision_cfg, ocr_engine))


def handle_subtitle(raw, frame_live: bool, t_first: float, processor, engine, tracker: LatencyTracker) -> tuple[int, str]:
    """Устоявшийся субтитр -> реплики -> озвучка; печатает строки о задержке.
    Возвращает (число реплик, текст последней или пустая строка)."""
    now = time.perf_counter()
    # у камеры t — уже perf_counter приёма кадра; у файла — время видео,
    # смена случилась на (t_settled - t_changed) раньше текущего момента
    t_change_clock = raw.t_changed if frame_live else now - (raw.t_settled - raw.t_changed)
    utts = processor.process(raw.text, t_detected=t_change_clock)
    settle_ms = (raw.t_settled - raw.t_changed) * 1000
    stamp = f"{now - t_first:6.2f} с" if frame_live else f"{raw.t_settled:6.2f} с"
    text_ms = (time.perf_counter() - t_change_clock) * 1000
    print(f"[{stamp}] смена -> устоялось {settle_ms:.0f} мс, OCR {raw.ocr_ms:.0f} мс, "
          f"смена -> текст {text_ms:.0f} мс", flush=True)
    if not utts:
        print(f"    отброшено (повтор или подсказка меню): {raw.text!r}", flush=True)
    last_text = ""
    for u in utts:
        last_text = f"{u.speaker or '-'}: {u.text}"
        print(f"    #{u.seq} {last_text}", flush=True)
        if engine is not None:
            engine.say(u)
            tracker.expect(u.seq, t_change_clock, text_ms)
    return len(utts), last_text


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    camera_cfg = CameraConfig.from_yaml(args.config)
    from subreader.vision.ipcam import IpCamConfig

    ipcam_cfg = IpCamConfig.from_yaml(args.config)
    if args.list_cameras:
        print(list_cameras(camera_cfg))
        return
    if args.list_devices:
        from subreader.vision.capture import list_devices

        for name, kind in list_devices():
            print(f"{kind}: {name}")
        return
    from subreader.vision.capture import CaptureConfig

    capture_cfg = CaptureConfig.from_yaml(args.config)

    app_cfg = AppConfig.from_yaml(args.config)
    vision_cfg = VisionConfig.from_yaml(args.config)
    vision_cfg.roi = args.roi  # область только на этот запуск, из config.yaml не берётся
    speech_cfg = SpeechConfig.from_yaml(args.config)
    processor = build_processor(TextConfig.from_yaml(args.config),
                                known_names=list(speech_cfg.speakers))

    engine = None
    tracker = LatencyTracker(lambda: engine)

    from subreader.app.keepawake import allow_sleep, keep_awake

    if keep_awake():  # иначе ноутбук через время засыпает и всё начинает тормозить
        print("Сон и отключение экрана запрещены, пока программа работает", flush=True)
    game_audio = start_game_audio(args)
    engine = build_engine_for(args, speech_cfg, tracker)
    reader = build_reader(vision_cfg)
    live = args.source in LIVE_SOURCES
    decoder = make_decoder(args.source, vision_cfg, show=args.show or bool(args.debug_dir))

    def set_roi(roi) -> None:
        reader.set_roi(roi)
        if decoder is not None:
            decoder.roi = decode_area(reader.cfg)

    if decoder is not None:
        print("Распаковка кадра: только область поиска (libjpeg-turbo)", flush=True)
        if vision_cfg.roi is not None:  # иначе первый кадр целиком: на нём выделяют область
            decoder.roi = decode_area(vision_cfg)
    recorder = None
    if args.record:
        from subreader.vision.record import StreamRecorder

        recorder = StreamRecorder(args.record, app_cfg.record_max_minutes, log=lambda m: print(m, flush=True))
        print(f"Запись потока: {args.record} (JPEG как есть, ~60 кадр/с; объём по факту покажу через пару секунд, "
              f"предел {app_cfg.record_max_minutes:g} мин)", flush=True)
    source = limit_fps(reconnecting(lambda: make_source(args.source, camera_cfg, args.fast, ipcam_cfg,
                                                        vision_cfg.max_fps, capture_cfg, decoder, recorder),
                                    log=lambda m: print(m, flush=True), delay=app_cfg.reconnect_delay_sec),
                      vision_cfg.max_fps)
    if live:
        print(f"Подключаюсь к источнику {args.source}...", flush=True)
    else:
        print(f"Читаю {args.source} ({'как можно быстрее' if args.fast else 'в реальном темпе'}).", flush=True)

    debug = DebugSaver(args.debug_dir, app_cfg.debug_every_sec) if args.debug_dir else None
    frames = 0
    n_utt = 0
    proc_total = 0.0
    last_text = ""
    t_first = None
    cpu0, wall0 = time.process_time(), time.perf_counter()  # процессор всего процесса (все потоки)
    try:
        for frame, t in source:
            if frames == 0:
                t_first = time.perf_counter()
                if live:
                    print(f"Камера работает: {frame.shape[1]}x{frame.shape[0]}. Ctrl+C — выход.", flush=True)
                    if args.roi is None:
                        set_roi(ask_roi(frame))
            t_start = time.perf_counter()
            raw = reader.process(frame, t)
            frames += 1
            if raw is not None:
                n, text = handle_subtitle(raw, live, t_first, processor, engine, tracker)
                n_utt += n
                last_text = text or last_text
            proc_total += time.perf_counter() - t_start
            if debug is not None:
                if raw is not None:
                    debug.ocr(frame, reader.ocr_runs)
                msg = debug.tick(frame, time.perf_counter(), len(reader.last_boxes))
                if msg:
                    print(msg, flush=True)
            if args.show:
                cv2.imshow(WINDOW, draw_overlay(frame, reader.last_boxes, last_text, roi=reader.cfg.roi))
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key in (ord("r"), ord("R"), 0xEA, 0xCA):  # R или «к» в русской раскладке
                    set_roi(ask_roi(frame, reader.cfg.roi))
            tracker.report_ready()
        if engine is not None and tracker.pending:
            time.sleep(app_cfg.finish_wait_sec)  # дать озвучке дойти до конца
            tracker.report_rest()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, TimeoutError, FileNotFoundError) as e:
        print(f"Ошибка: {e}", flush=True)
    finally:
        source.close()
        if recorder is not None:
            recorder.close()
        if game_audio is not None:
            game_audio.stop()
        if args.show:
            cv2.destroyAllWindows()
        if engine is not None:
            engine.stop()
            engine.player.stop()
        allow_sleep()
    avg = proc_total / frames * 1000 if frames else 0.0
    fps = ""
    if live and t_first and frames > 1:
        fps = f", {frames / (time.perf_counter() - t_first):.1f} кадр/с"
    print(f"Итого: кадров {frames}{fps}, в среднем {avg:.1f} мс на кадр (с OCR), "
          f"запусков OCR {reader.ocr_runs}, реплик {n_utt}.", flush=True)
    for line in tracker.summary_lines():
        print(line, flush=True)
    wall = time.perf_counter() - wall0
    if wall > 0:
        print(f"Процессор: {time.process_time() - cpu0:.0f} с за {wall:.0f} с работы "
              f"(≈{(time.process_time() - cpu0) / wall:.1f} ядра, без сервера Qwen).", flush=True)


if __name__ == "__main__":
    main()
