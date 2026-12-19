"""Parameters moved from code into config.yaml: read from yaml, the defaults are the same as before."""

from pathlib import Path

from subreader.app.config import AppConfig
from subreader.qwenlab.config import QwenLabConfig
from subreader.speech.qwen_config import QwenConfig
from subreader.vision.camera import CameraConfig
from subreader.vision.capture import CaptureConfig
from subreader.vision.ipcam import IpCamConfig
from subreader.voicelab.config import VoicelabConfig


def write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_defaults_keep_old_values(tmp_path):
    p = tmp_path / "нет.yaml"
    a = AppConfig.from_yaml(p)
    assert (a.reconnect_delay_sec, a.finish_wait_sec, a.debug_every_sec) == (2.0, 3.0, 2.0)
    v = VoicelabConfig.from_yaml(p)
    assert v.port == 8092 and v.samples_dir.endswith("voice_samples")
    q = QwenLabConfig.from_yaml(p)
    assert (q.port, q.server_port, q.app_server_port) == (8094, 8093, 8091)
    assert (q.server_start_timeout_sec, q.request_timeout_sec, q.transcribe_timeout_sec) == (1800, 300, 600)
    qc = QwenConfig()
    assert (qc.probe_timeout_sec, qc.warmup_timeout_sec, qc.port_release_sec) == (2.0, 60.0, 10.0)
    c = CameraConfig()
    assert (c.adb_timeout_sec, c.connect_timeout_sec, c.frame_timeout_sec) == (30.0, 15.0, 5.0)
    assert CaptureConfig().silence_timeout_sec == 5.0 and IpCamConfig().silence_timeout_sec == 5.0


def test_app_voicelab_qwenlab_read_from_yaml(tmp_path):
    p = write(tmp_path, """
app: {reconnect_delay_sec: 0.5, finish_wait_sec: 1, debug_every_sec: 9}
voicelab: {port: 9092, samples_dir: "%TEMP%/vs"}
qwenlab: {port: 9094, server_port: 9093, request_timeout_sec: 10, data_dir: "D:/lab"}
speech: {qwen: {port: 9091}}
""")
    a = AppConfig.from_yaml(p)
    assert (a.reconnect_delay_sec, a.finish_wait_sec, a.debug_every_sec) == (0.5, 1, 9)
    v = VoicelabConfig.from_yaml(p)
    assert v.port == 9092 and v.samples_dir.endswith("/vs")
    q = QwenLabConfig.from_yaml(p)
    assert (q.port, q.server_port, q.request_timeout_sec, q.data_dir) == (9094, 9093, 10, "D:/lab")
    assert q.app_server_port == 9091  # the program server's port is taken from speech.qwen.port


def test_qwen_camera_capture_ipcam_read_from_yaml():
    q = QwenConfig.from_dict({"probe_timeout_sec": 1, "warmup_timeout_sec": 5, "port_release_sec": 3})
    assert (q.probe_timeout_sec, q.warmup_timeout_sec, q.port_release_sec) == (1, 5, 3)
    c = CameraConfig.from_dict({"adb_timeout_sec": 7, "connect_timeout_sec": 8, "frame_timeout_sec": 9})
    assert (c.adb_timeout_sec, c.connect_timeout_sec, c.frame_timeout_sec) == (7, 8, 9)
    assert CaptureConfig.from_dict({"silence_timeout_sec": 2}).silence_timeout_sec == 2.0
    assert IpCamConfig.from_dict({"silence_timeout_sec": 3}).silence_timeout_sec == 3.0


def test_project_config_yaml_parses_with_new_sections():
    p = Path(__file__).parent.parent / "config.yaml"
    assert AppConfig.from_yaml(p).finish_wait_sec == 3.0
    assert VoicelabConfig.from_yaml(p).port == 8092
    assert QwenLabConfig.from_yaml(p).server_start_timeout_sec == 1800
    assert CaptureConfig.from_yaml(p).silence_timeout_sec == 5.0
