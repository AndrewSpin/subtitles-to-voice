import pytest
from pathlib import Path

import numpy as np

from subreader.app.__main__ import draw_overlay, make_source, parse_args
from subreader.vision.box import Box
from subreader.vision.camera import CameraConfig, ScrcpyCameraSource
from subreader.vision.source import VideoFileSource


def test_parse_args_camera_and_flags():
    a = parse_args(["camera", "--show", "--no-audio"])
    assert a.source == "camera"
    assert a.show and a.no_audio


def test_make_source_camera():
    src = make_source("camera", CameraConfig(), fast=False)
    assert isinstance(src, ScrcpyCameraSource)
    assert src.live


def test_make_source_file_realtime_unless_fast(tmp_path: Path):
    f = tmp_path / "v.mp4"
    f.write_bytes(b"")
    assert make_source(str(f), CameraConfig(), fast=False).realtime is True
    src = make_source(str(f), CameraConfig(), fast=True)
    assert isinstance(src, VideoFileSource)
    assert src.realtime is False
    assert not getattr(src, "live", False)


def test_draw_overlay_returns_scaled_copy_with_box_drawn():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    out = draw_overlay(frame, [Box(100, 800, 900, 900)], "Лусия: привет", width=960)
    assert out.shape == (540, 960, 3)
    assert frame.sum() == 0      # the source frame is untouched
    assert out[400, 50:450].any()  # the plate box (y 800 -> 400 at half scale)


class FakeLive:
    live = True

    def __init__(self, frames, fail=None):
        self.frames, self.fail = frames, fail
        self.stopped = False

    def __iter__(self):
        yield from self.frames
        if self.fail:
            raise self.fail

    def stop(self):
        self.stopped = True


def test_reconnecting_restarts_live_source_after_stream_ends():
    from subreader.app.__main__ import reconnecting

    made = []

    def make():
        src = FakeLive([(f"f{len(made)}", 0.0)], fail=RuntimeError("обрыв") if len(made) == 1 else None)
        made.append(src)
        return src

    logs = []
    got = []
    for frame, _ in reconnecting(make, log=logs.append, delay=0, max_retries=3):
        got.append(frame)
    assert got == ["f0", "f1", "f2", "f3"]  # the first start + 3 reconnects
    assert sum("Переподключ" in m for m in logs) == 3
    assert "Камера: обрыв" in logs  # the reason for the drop is visible in the console


def test_reconnecting_file_source_runs_once():
    from subreader.app.__main__ import reconnecting

    class File:
        live = False

        def __iter__(self):
            yield ("a", 0.0)

    calls = []

    def make():
        calls.append(1)
        return File()

    assert [f for f, _ in reconnecting(make, log=print, delay=0)] == ["a"]
    assert len(calls) == 1


def test_roi_from_selection_in_preview_scale():
    from subreader.app.__main__ import roi_from_selection

    # a selection in a window of width 960 on a 1920x1080 frame
    assert roi_from_selection((96, 270, 768, 216), scale=0.5, shape=(1080, 1920)) == (0.1, 0.5, 0.9, 0.9)


def test_roi_from_empty_selection_is_none():
    from subreader.app.__main__ import roi_from_selection

    assert roi_from_selection((0, 0, 0, 0), scale=0.5, shape=(1080, 1920)) is None


def test_draw_overlay_shows_roi():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    out = draw_overlay(frame, [], "", width=960, roi=(0.1, 0.5, 0.9, 0.9))
    assert out[270, 200].any()      # the top edge of the region (y 0.5 -> 270 in a 960x540 window)
    assert not out[100, 200].any()  # above the region it is empty


def test_parse_args_roi():
    assert parse_args(["ipcam", "--roi", "0.1,0.3,0.9,0.7"]).roi == (0.1, 0.3, 0.9, 0.7)
    assert parse_args(["ipcam"]).roi is None
    with pytest.raises(SystemExit):
        parse_args(["ipcam", "--roi", "0.1,0.3"])


def test_debug_saver_snapshots_periodically(tmp_path):
    from subreader.app.__main__ import DebugSaver

    d = DebugSaver(tmp_path, every_sec=2.0)
    frame = np.zeros((108, 192, 3), np.uint8)
    lines = [d.tick(frame, t, n_boxes=1) for t in (0.0, 0.5, 2.1, 2.5, 4.3)]
    assert [l is not None for l in lines] == [True, False, True, False, True]
    assert "строк текста 1" in lines[0]
    assert len(list(tmp_path.glob("snap_*.jpg"))) == 3


def test_debug_saver_saves_ocr_frames(tmp_path):
    from subreader.app.__main__ import DebugSaver

    d = DebugSaver(tmp_path)
    d.ocr(np.zeros((108, 192, 3), np.uint8), n=7)
    assert (tmp_path / "ocr_0007.jpg").is_file()


def test_make_source_ipcam():
    from subreader.vision.ipcam import IpCamConfig, IpCamSource

    src = make_source("ipcam", CameraConfig(), fast=False, ipcam_cfg=IpCamConfig(url="http://x:8080"))
    assert isinstance(src, IpCamSource)
    assert src.live and src.cfg.url == "http://x:8080"


def test_limit_fps_takes_every_second_frame_of_30fps():
    from subreader.app.__main__ import limit_fps

    frames = [(i, i / 30) for i in range(30)]
    got = [f for f, _ in limit_fps(iter(frames), 15)]
    assert got == list(range(0, 30, 2))


def test_limit_fps_zero_keeps_all_and_closes_source():
    from subreader.app.__main__ import limit_fps

    closed = []

    def src():
        try:
            for i in range(100):
                yield i, i / 60
        finally:
            closed.append(True)

    assert len(list(limit_fps(src(), 0))) == 100
    g = limit_fps(src(), 15)
    assert [f for f, _ in (next(g), next(g))] == [0, 4]  # 60 fps -> every fourth
    g.close()
    assert closed == [True, True]


def test_ipcam_source_gets_frame_limit():
    from subreader.vision.ipcam import IpCamConfig

    src = make_source("ipcam", CameraConfig(), fast=False, ipcam_cfg=IpCamConfig(), max_fps=15)
    assert src.min_interval == pytest.approx(1 / 15)


def test_make_source_capture():
    from subreader.vision.capture import CaptureConfig, CaptureSource

    src = make_source("capture", CameraConfig(), fast=False, max_fps=15,
                      capture_cfg=CaptureConfig(device="Cam Link"))
    assert isinstance(src, CaptureSource)
    assert src.live and src.cfg.device == "Cam Link"
    assert src.min_interval == pytest.approx(1 / 15)


def test_list_devices_needs_no_source():
    assert parse_args(["--list-devices"]).list_devices


def test_game_audio_only_for_capture():
    from subreader.app.__main__ import start_game_audio

    assert start_game_audio(parse_args(["ipcam"])) is None
    assert start_game_audio(parse_args(["capture", "--no-game-audio"])) is None


def test_decode_area_is_roi_or_below_search_from():
    from subreader.app.__main__ import decode_area
    from subreader.vision import VisionConfig

    cfg = VisionConfig.from_dict({"search_from": 0.3})
    assert decode_area(cfg) == (0.0, 0.3, 1.0, 1.0)
    cfg.roi = (0.1, 0.7, 0.9, 0.95)
    assert decode_area(cfg) == (0.1, 0.7, 0.9, 0.95)


def test_make_decoder_only_for_jpeg_sources():
    from subreader.app.__main__ import make_decoder
    from subreader.vision import VisionConfig

    assert make_decoder("camera", VisionConfig(), show=False) is None
    assert make_decoder("video.mp4", VisionConfig(), show=False) is None
    assert make_decoder("capture", VisionConfig.from_dict({"decode_roi": False}), show=False) is None
    dec = make_decoder("capture", VisionConfig.from_dict({"turbojpeg_dll": "C:/нет/turbojpeg.dll"}), show=False)
    assert dec is None  # without the dll - whole, as before
