"""Phase 9: lts setup / lts check, the configurable port, the Quit button and the install scripts."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from test_app_services import controller

from local_transcription_studio import cli, doctor
from local_transcription_studio.instance import InstanceLock, read_lock_info
from local_transcription_studio.ui import app as ui

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A clean user: no settings, data or models yet."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("LTS_MODELS_DIR", raising=False)
    old = os.umask(0o022)
    yield tmp_path
    os.umask(old)  # setup() switches to private permissions for this process


# ====================================================================== lts setup


def test_setup_creates_folders_settings_and_database(home):
    done = doctor.setup()
    data = home / "data" / "local-transcription-studio"
    cfg = home / "config" / "local-transcription-studio"
    assert (data / "sessions.db").is_file() and (data / "models").is_dir() and (data / "sessions").is_dir()
    assert (data / "logs").is_dir() and (cfg / "app.json").is_file() and (cfg / "vocabulary.txt").is_file()
    assert any("database" in line for line in done)
    assert oct(data.stat().st_mode & 0o777) == "0o700" and oct(cfg.stat().st_mode & 0o777) == "0o700"
    assert doctor.check_database().status == doctor.OK


def test_setup_is_safe_to_repeat_and_keeps_user_files(home):
    doctor.setup()
    cfg = home / "config" / "local-transcription-studio"
    (cfg / "vocabulary.txt").write_text("[Mine]\nTerraform\n", encoding="utf-8")
    assert doctor.setup() == []  # nothing to do the second time
    assert (cfg / "vocabulary.txt").read_text(encoding="utf-8") == "[Mine]\nTerraform\n"


def test_setup_replaces_a_damaged_database_but_keeps_the_old_file(home):
    data = home / "data" / "local-transcription-studio"
    data.mkdir(parents=True)
    (data / "sessions.db").write_bytes(b"this is not a database" * 100)
    done = doctor.setup()
    assert any("damaged" in line for line in done)
    assert list(data.glob("sessions.db.damaged*")) or list(data.glob("*damaged*"))


# ====================================================================== lts check


def test_check_reports_missing_database_and_models_as_warnings(home, monkeypatch, pw_manager):
    monkeypatch.setattr("local_transcription_studio.audio.devices.detect_backend", lambda: pw_manager.backend)
    checks = {c.name: c for c in doctor.run_checks()}
    assert checks["Database"].status == doctor.WARN and "created on first start" in checks["Database"].detail
    assert checks["Speech models"].status == doctor.WARN and "lts models download small" in checks["Speech models"].detail
    assert checks["Python"].status == doctor.OK and checks["Privacy switches"].status == doctor.OK
    assert checks["Media decoder (FFmpeg)"].status == doctor.OK  # PyAV, no system ffmpeg needed
    assert checks["System audio"].status == doctor.OK and "System audio:" not in checks["System audio"].detail


def test_check_fails_without_an_audio_server(home, monkeypatch):
    from local_transcription_studio.audio.devices import AudioBackendUnavailableError

    def none():
        raise AudioBackendUnavailableError("No supported audio capture tools were found.")

    monkeypatch.setattr("local_transcription_studio.audio.devices.detect_backend", none)
    audio = doctor.check_audio()
    assert audio[0].status == doctor.FAIL and "audio capture tools" in audio[0].detail


def test_check_disk_thresholds(home, monkeypatch):
    monkeypatch.setattr(doctor, "_free_mb", lambda p: 50)
    assert doctor.check_disk().status == doctor.FAIL
    monkeypatch.setattr(doctor, "_free_mb", lambda p: 600)
    assert doctor.check_disk().status == doctor.WARN
    monkeypatch.setattr(doctor, "_free_mb", lambda p: 20000)
    c = doctor.check_disk()
    assert c.status == doctor.OK and "hours of audio" in c.detail


def test_check_port_busy_free_and_already_running(home):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        busy = s.getsockname()[1]
        assert doctor.check_port(busy).status == doctor.FAIL
    assert doctor.check_port(busy).status == doctor.OK  # released
    with InstanceLock().acquire(url="http://127.0.0.1:7999"):
        c = doctor.check_port(7999)
        assert c.status == doctor.OK and "already running at http://127.0.0.1:7999" in c.detail


def test_check_command_exit_code(home, monkeypatch, pw_manager, capsys):
    monkeypatch.setattr("local_transcription_studio.audio.devices.detect_backend", lambda: pw_manager.backend)
    assert cli.main(["check", "--no-port"]) == 0  # warnings only
    monkeypatch.setattr(doctor, "_free_mb", lambda p: 10)
    assert cli.main(["check", "--no-port"]) == 1
    assert "FAIL" in capsys.readouterr().out


# ====================================================================== lock reader


def test_read_lock_info(tmp_path):
    assert read_lock_info(tmp_path) is None  # never started
    lock = InstanceLock(tmp_path).acquire(url="http://127.0.0.1:7860")
    info = read_lock_info(tmp_path)
    assert info["url"] == "http://127.0.0.1:7860" and info["pid"] == os.getpid()
    lock.release()
    assert read_lock_info(tmp_path) is None  # file left behind, but nobody holds it
    with InstanceLock(tmp_path):  # reading never blocks a later start
        pass


# ====================================================================== port


def test_port_from_flag_env_or_default(monkeypatch):
    monkeypatch.delenv("LTS_PORT", raising=False)
    assert cli.gui_port(None) == 7860
    monkeypatch.setenv("LTS_PORT", "7870")
    assert cli.gui_port(None) == 7870
    assert cli.gui_port(7880) == 7880  # the flag wins
    for bad in ("abc", "80", "70000"):
        monkeypatch.setenv("LTS_PORT", bad)
        with pytest.raises(ValueError, match="LTS_PORT"):
            cli.gui_port(None)


def test_bad_port_flag_is_a_usage_error(capsys):
    with pytest.raises(SystemExit):
        cli.main(["gui", "--port", "99"])
    assert "invalid port value" in capsys.readouterr().err


def test_auto_audio_backend_value(monkeypatch):
    from local_transcription_studio.audio import devices

    monkeypatch.setenv("LTS_AUDIO_BACKEND", "auto")
    have = {"pw-dump", "pw-record"}
    backend = devices.detect_backend(which=lambda n: f"/usr/bin/{n}" if n in have else None)
    assert isinstance(backend, devices.PipeWireBackend)


# ====================================================================== Quit button


def _fn(demo, name):
    return next(f.fn for f in demo.fns.values() if f.fn is not None and f.fn.__name__ == name)


def test_quit_button_only_when_the_app_can_quit(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path)
    demo = ui.build_app(ctl)
    quit_btn = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "btn-quit")
    assert quit_btn.visible is False  # nothing to call: no button shown
    calls = []
    demo = ui.build_app(ctl, on_quit=lambda: calls.append(1))
    quit_btn = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "btn-quit")
    assert quit_btn.visible is True
    box, text = _fn(demo, "ask_quit")()
    assert box["visible"] is True and "Quit" in text and not calls  # asks first
    _fn(demo, "do_quit")()
    assert calls == [1]


def test_quit_warns_about_a_running_recording(pw_manager, tmp_path):
    ctl = controller(pw_manager, tmp_path, speed=20)
    demo = ui.build_app(ctl, on_quit=lambda: None)
    ctl.start()
    try:
        _, text = _fn(demo, "ask_quit")()
        assert "stopped and saved first" in text
    finally:
        ctl.cancel(discard=True, confirmed=True)


def test_quit_button_stops_the_gui_process(tmp_path):
    """The real `lts gui`: clicking Quit (here: calling the same callback) ends the process cleanly."""
    code = (
        "import threading, sys\n"
        "from local_transcription_studio import cli\n"
        "from local_transcription_studio.ui import app as ui\n"
        "real = ui.launch\n"
        "def launch(*a, on_quit=None, **k):\n"
        "    out = real(*a, on_quit=on_quit, **k)\n"
        "    threading.Timer(2.0, on_quit).start()  # as if the user confirmed Quit after 2 s\n"
        "    return out\n"
        "ui.launch = launch\n"
        "sys.exit(cli.main(['gui', '--no-browser', '--port', sys.argv[1]]))\n"
    )
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "XDG_CONFIG_HOME": str(tmp_path / "c"), "XDG_DATA_HOME": str(tmp_path / "d"),
           "XDG_RUNTIME_DIR": str(tmp_path / "run")}
    (tmp_path / "run").mkdir(mode=0o700)
    p = subprocess.run([sys.executable, "-c", code, str(port)], env=env, capture_output=True, text=True, timeout=90)
    assert p.returncode == 0, p.stderr
    assert f"running at http://127.0.0.1:{port}" in p.stderr and "Quit button" in p.stderr


# ====================================================================== scripts


@pytest.mark.parametrize("script", ["install.sh", "run.sh", "uninstall.sh", "start.sh", "stop.sh"])
def test_scripts_are_valid_executable_bash(script):
    path = ROOT / script
    assert os.access(path, os.X_OK)
    subprocess.run(["bash", "-n", str(path)], check=True)
    out = subprocess.run([str(path), "--help"], capture_output=True, text=True, check=True).stdout
    assert out.strip()


def test_desktop_icon_and_requirements_exist():
    assert (ROOT / "assets" / "local-transcription-studio.svg").is_file()
    reqs = (ROOT / "requirements.txt").read_text()
    for pkg in ("faster-whisper==", "av==", "gradio==", "numpy==", "onnxruntime=="):
        assert pkg in reqs
    assert "pytest" not in reqs  # test tools are only in requirements-dev.txt


def test_privacy_check_accepts_equivalent_values(monkeypatch):
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "True")  # how huggingface_hub rewrites it
    assert doctor.check_privacy().status == doctor.OK
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")
    c = doctor.check_privacy()
    assert c.status == doctor.FAIL and "ORT_DISABLE_TELEMETRY" in c.detail


# ====================================================================== start.sh / stop.sh / model and Ollama checks


def test_start_sh_refuses_a_folder_that_is_not_the_project(tmp_path):
    (tmp_path / "start.sh").write_bytes((ROOT / "start.sh").read_bytes())
    (tmp_path / "start.sh").chmod(0o755)
    p = subprocess.run([str(tmp_path / "start.sh"), "--check"], capture_output=True, text=True,
                       env={**os.environ, "XDG_DATA_HOME": str(tmp_path / "data")})
    assert p.returncode == 1 and "does not look like the Local Transcription Studio folder" in p.stderr


def test_start_sh_uses_exec_and_never_installs_globally():
    text = (ROOT / "start.sh").read_text()
    assert "set -Eeuo pipefail" in text and "exec lts gui" in text  # Ctrl+C reaches the app itself
    assert "sudo" not in text.replace("without sudo", "").replace("sudo apt", "")  # only advice, never run
    assert "pip install" not in text  # libraries only via install.sh, into .venv


def test_stop_sh_when_nothing_runs(tmp_path):
    p = subprocess.run([str(ROOT / "stop.sh")], capture_output=True, text=True,
                       env={**os.environ, "XDG_DATA_HOME": str(tmp_path / "data")})
    assert p.returncode == 0 and "not running" in p.stdout


def test_stop_sh_stops_only_the_locked_app(tmp_path):
    env = {**os.environ, "XDG_DATA_HOME": str(tmp_path / "data")}
    # a process that is not the app holds the lock: it must not be signalled
    holder = subprocess.Popen([sys.executable, "-c", (
        "import time; from local_transcription_studio.instance import InstanceLock; "
        "l = InstanceLock().acquire(url='x'); print('ready', flush=True); time.sleep(30)")],
        env=env, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "ready"
        p = subprocess.run([str(ROOT / "stop.sh")], capture_output=True, text=True, env=env)
        assert p.returncode == 1 and "not Local Transcription Studio" in p.stderr
        assert holder.poll() is None
    finally:
        holder.kill()
        holder.wait()


def test_model_check_names_the_model_chosen_in_settings(home, monkeypatch):
    from local_transcription_studio.transcription.models import ModelManager
    from local_transcription_studio.transcription.settings import TranscriptionSettings, save_settings

    save_settings(TranscriptionSettings(model="medium"))
    c = doctor.check_models()
    assert c.status == doctor.WARN and "lts models download medium" in c.detail
    monkeypatch.setattr(ModelManager, "downloaded", lambda self: ["small"])
    c = doctor.check_models()
    assert c.status == doctor.WARN and "'medium'" in c.detail and "small" in c.detail
    save_settings(TranscriptionSettings(model="small"))
    assert doctor.check_models().status == doctor.OK


def test_refinement_check_needs_ollama_only_for_the_llm_step(home, monkeypatch):
    from local_transcription_studio.app.app_settings import AppSettings, save_app_settings
    from local_transcription_studio.refine import ollama

    save_app_settings(AppSettings(refine_engine="terms"))
    assert doctor.check_refinement().status == doctor.OK and "not needed" in doctor.check_refinement().detail
    save_app_settings(AppSettings(refine_engine="terms_llm"))
    monkeypatch.setattr(ollama, "DEFAULT_URL", "http://127.0.0.1:9")  # nothing listens: Ollama stopped
    monkeypatch.setattr(ollama.OllamaClient.__init__, "__defaults__", ("http://127.0.0.1:9", 600.0))
    c = doctor.check_refinement()
    assert c.status == doctor.WARN and "not running" in c.detail
    monkeypatch.setattr(ollama.OllamaClient, "models", lambda self: [ollama.OllamaModel("granite4.1:8b", 1)])
    c = doctor.check_refinement()
    assert c.status == doctor.OK and "granite4.1:8b" in c.detail
