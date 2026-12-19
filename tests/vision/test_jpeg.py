import cv2
import numpy as np
import pytest

from subreader.vision.capture import CaptureConfig, CaptureSource
from subreader.vision.jpeg import FrameDecoder, default_dll, load_turbojpeg
from subreader.vision.roi import roi_pixels

TJ = load_turbojpeg(log=lambda m: None)
needs_tj = pytest.mark.skipif(TJ is None, reason=f"нет {default_dll()}")
ROI = (0.1, 0.75, 0.9, 0.95)


def card_jpeg(seed: int = 0, w: int = 640, h: int = 360) -> bytes:
    """A JPEG like the capture card's: 4:2:2, a restart marker after each block."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3), np.uint8), (5, 5), 0)
    cv2.putText(img, f"frame {seed}", (60, int(h * 0.88)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90,
                                      cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422,
                                      cv2.IMWRITE_JPEG_RST_INTERVAL, 1])[1].tobytes()


def full(buf: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)


def test_without_turbojpeg_decodes_whole_frame():
    dec = FrameDecoder(None)
    dec.roi = ROI
    buf = card_jpeg()
    assert np.array_equal(dec(buf), full(buf))


def test_missing_dll_is_none():
    logs = []
    assert load_turbojpeg("C:/нет/turbojpeg.dll", log=logs.append) is None
    assert logs


@needs_tj
def test_full_decode_matches_opencv():
    buf = card_jpeg()
    out = FrameDecoder(TJ)(buf)
    assert out.shape == (360, 640, 3)
    assert np.abs(out.astype(int) - full(buf)).max() <= 2


@needs_tj
def test_region_decoded_in_frame_coordinates_rest_kept_from_last_full():
    dec = FrameDecoder(TJ)
    first = dec(card_jpeg(1)).copy()       # roi is not set - whole
    dec.roi = ROI
    buf = card_jpeg(2)
    out = dec(buf)
    assert out.shape == first.shape
    x0, y0, x1, y1 = roi_pixels(out.shape, ROI)
    # the region is the fresh frame, as in the whole decoded one (+-2 at the edges from color smoothing)
    assert np.abs(out[y0:y1, x0:x1].astype(int) - full(buf)[y0:y1, x0:x1]).max() <= 2
    # above the region - the background from the first frame
    assert np.array_equal(out[:y0 - 16], first[:y0 - 16])


@needs_tj
def test_unaligned_left_edge_still_covers_roi():
    dec = FrameDecoder(TJ)
    dec(card_jpeg(1))
    dec.roi = (0.123, 0.5, 0.777, 0.9)   # x0 = 78.7 px, not a multiple of 16
    buf = card_jpeg(3)
    out = dec(buf)
    x0, y0, x1, y1 = roi_pixels(out.shape, dec.roi)
    assert np.abs(out[y0:y1, x0:x1].astype(int) - full(buf)[y0:y1, x0:x1]).max() <= 2


@needs_tj
def test_full_every_and_request_full():
    dec = FrameDecoder(TJ, full_every=3)
    dec.roi = ROI
    a = dec(card_jpeg(1))       # the first - whole (there is no canvas yet)
    b = dec(card_jpeg(2))
    c = dec(card_jpeg(3))
    assert b is a               # the region - into the same canvas
    d = dec(card_jpeg(4))       # the third after a whole one - whole again, a new canvas
    assert d is not a and c is a
    dec.request_full()
    assert dec(card_jpeg(5)) is not d


@needs_tj
def test_frame_size_change_decodes_whole_new_frame():
    dec = FrameDecoder(TJ)
    dec.roi = ROI
    dec(card_jpeg(1))
    out = dec(card_jpeg(2, w=320, h=180))
    assert out.shape == (180, 320, 3)


@needs_tj
def test_garbage_is_skipped():
    dec = FrameDecoder(TJ)
    assert dec(b"not a jpeg") is None


@needs_tj
def test_capture_source_uses_decoder():
    from tests.vision.test_capture import FakeReader

    dec = FrameDecoder(TJ)
    dec.roi = ROI
    packets = [card_jpeg(i) for i in range(5)]
    src = CaptureSource(CaptureConfig(), log=lambda m: None, decoder=dec,
                        opener=lambda cfg: FakeReader(cfg, packets=packets))
    frames = [f.shape for f, _ in src]
    assert frames and all(s == (360, 640, 3) for s in frames)
