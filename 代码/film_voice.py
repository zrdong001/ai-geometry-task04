"""Render Mandarin narration locally with Kokoro v1.1-zh via sherpa-onnx.

Use --install-model to obtain the pinned model. Write measurements in spoken
Chinese. The earlier Windows voice is available via THU_TTS_BACKEND=sapi.
"""
import base64
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import wave


REVISION = "1355334be009ccce397060ee639a874137a128fa"
MODEL_NAME = "kokoro-int8-multi-lang-v1_1"
MODEL_URL = f"https://huggingface.co/csukuangfj/{MODEL_NAME}/resolve/{REVISION}"
MODEL_FILES = {
    "model.int8.onnx": "05d793700b0b507f760c183c0e39bdd6a97b43d32fdc7bf7b54a5179f1b11222",
    "voices.bin": "e64a5a581d8c2a350d848f51c3121657cd83aa07ed6109172177345874a7244c",
    "lexicon-zh.txt": "fea060803db3e59193987f1a3436f56917bda09f3b3595b6588e46ae60cebf93",
    "lexicon-us-en.txt": "7daaab53a181be9885b853a8582bf1838186317e5dadacbcef9c426d6fa0da14",
    "tokens.txt": "931ab2df2400cd65d580a22402024c2347ced8ae9ea300e545144b1aacc48e14",
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "README.md": "e2d39356ea4d67ac15c39a7e5a238ea12b0f6fb8a55bb0c87bc2f659eb1cf7ac",
}
CACHE = Path(os.environ.get("LOCALAPPDATA", Path.home()/".cache")) / "THU-GeometryVoice"


def model_dir():
    return Path(os.environ.get("THU_TTS_MODEL", CACHE/MODEL_NAME)).resolve()


def install_model():
    dest = model_dir()
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        for name, expected in MODEL_FILES.items():
            path = dest/name
            if path.is_file() and sha256(path.read_bytes()).hexdigest() == expected:
                continue
            staged = Path(tmp)/name
            with urlopen(MODEL_URL + "/" + name, timeout=120) as response, staged.open("wb") as f:
                shutil.copyfileobj(response, f)
            if sha256(staged.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Model checksum mismatch for {name}")
            staged.replace(path)
    print("Kokoro v1.1-zh Chinese model ready:", dest)


def neural_python():
    given = os.environ.get("THU_TTS_PYTHON")
    if given:
        return given
    if find_spec("sherpa_onnx") is not None:
        return sys.executable
    cached = CACHE / "runtime" / ("Scripts/python.exe" if os.name=="nt" else "bin/python")
    if cached.is_file():
        return str(cached)
    raise RuntimeError("请安装 sherpa-onnx==2.0.3，或用 THU_TTS_PYTHON 指定已安装该包的 Python。")


def neural_worker():
    import numpy as np
    import sherpa_onnx as sherpa
    job = json.load(sys.stdin)
    model = Path(job["model"])
    kokoro = sherpa.OfflineTtsKokoroModelConfig(model=str(model/"model.int8.onnx"),
            lexicon=",".join(str(model/name) for name in ("lexicon-us-en.txt","lexicon-zh.txt")),
            voices=str(model/"voices.bin"), tokens=str(model/"tokens.txt"))
    config = sherpa.OfflineTtsConfig(
        model=sherpa.OfflineTtsModelConfig(kokoro=kokoro, num_threads=4, provider="cpu"),silence_scale=.64)
    if not config.validate():
        raise RuntimeError("Kokoro v1.1-zh model configuration failed validation")
    engine = sherpa.OfflineTts(config)
    for clip in job["clips"]:
        recording = engine.generate(clip["text"], sid=66, speed=job["speed"])
        samples = np.asarray(recording.samples)
        if samples.size == 0 or not np.isfinite(samples).all():
            raise RuntimeError("Kokoro returned no valid speech samples")
        with wave.open(clip["wav"],"wb") as f:
            f.setparams((1,2,recording.sample_rate,0,"NONE",""))
            f.writeframes(np.rint(np.clip(samples,-1,1)*32767).astype("<i2").tobytes())


def shorten_long_silences(samples, sample_rate):
    """Shorten only sustained near-silence. Keep both quiet edges around phonemes."""
    import numpy as np
    window=max(1,round(.01*sample_rate))
    padded=np.pad(samples, (0,(-len(samples))%window))
    quiet=np.max(np.abs(padded.reshape(-1,window)),axis=1)<max(6.,np.max(np.abs(samples))*.002)
    boundaries=np.flatnonzero(np.diff(np.r_[False,quiet,False].astype(np.int8)))
    pieces=[]; start=0
    for left,right in zip(boundaries[::2],boundaries[1::2]):
        a,b=left*window,min(len(samples),right*window)
        if a==0 or b==len(samples) or b-a<.46*sample_rate:
            continue
        keep=round(.145*sample_rate)
        pieces.append(samples[start:a+keep])
        start=b-keep
    pieces.append(samples[start:])
    return np.concatenate(pieces)


def render_neural(texts, paths, rate):
    import numpy as np
    from scipy.signal import resample_poly
    model = model_dir()
    if not all((model/name).is_file() for name in ("model.int8.onnx","lexicon-zh.txt","lexicon-us-en.txt","tokens.txt","voices.bin")):
        raise RuntimeError("缺少普通话神经模型。请从代码目录运行 python film_voice.py --install-model。")
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=paths[0].parent) as tmp:
        native = [Path(tmp)/f"native-{i}.wav" for i in range(len(texts))]
        job = {"model":str(model),"speed":float(1.07*1.08**rate),
               "clips":[{"text":s,"wav":str(p)} for s,p in zip(texts,native)]}
        result = subprocess.run([neural_python(),"-X","utf8",str(Path(__file__).resolve()),"--worker"],
                input=json.dumps(job).encode("ascii"),capture_output=True,
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8",errors="replace").strip())
        ready = []
        for i,path in enumerate(native):
            with wave.open(str(path)) as f:
                rate_in = f.getframerate()
                data = np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float64)
            data=shorten_long_silences(data,rate_in)
            divisor = int(np.gcd(22050,rate_in))
            if rate_in != 22050:
                data = resample_poly(data,22050//divisor,rate_in//divisor)
            encoded = np.rint(np.clip(data,-32768,32767)).astype("<i2")
            output = Path(tmp)/f"ready-{i}.wav"
            with wave.open(str(output),"wb") as f:
                f.setparams((1,2,22050,0,"NONE",""));f.writeframes(encoded.tobytes())
            ready.append(output)
        for staged, dest in zip(ready, paths):
            staged.replace(dest)


SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$job = [Console]::In.ReadToEnd() | ConvertFrom-Json
Add-Type -AssemblyName System.Speech
$speaker = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $voices = @($speaker.GetInstalledVoices() | Where-Object {
        $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'zh-CN'
    })
    if ($voices.Count -eq 0) { throw 'Install a Chinese (Simplified, China) desktop speech voice.' }
    $voice = $voices | Where-Object { $_.VoiceInfo.Name -like '*Huihui*' } | Select-Object -First 1
    if (-not $voice) { $voice = $voices[0] }
    $speaker.SelectVoice($voice.VoiceInfo.Name)
    $speaker.Rate = $job.rate
    $speaker.Volume = 100
    $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
        22050, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono)
    foreach ($clip in $job.clips) {
        $speaker.SetOutputToWaveFile($clip.path, $format)
        $speaker.Speak([string]$clip.text)
        $speaker.SetOutputToNull()
    }
} finally { $speaker.Dispose() }
"""


def _render(texts, paths, rate):
    if type(rate) is not int or not -10 <= rate <= 10:
        raise ValueError("rate must be an integer from -10 through +10")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Every narration segment must contain spoken text")
    backend = os.environ.get("THU_TTS_BACKEND","kokoro").lower()
    if backend=="kokoro":
        return render_neural(texts,paths,rate)
    if backend!="sapi":
        raise ValueError("THU_TTS_BACKEND must be kokoro or sapi")
    shell = shutil.which("powershell.exe")
    if not shell:
        raise RuntimeError("Chinese narration requires Windows PowerShell and an installed zh-CN desktop voice")

    paths[0].parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=paths[0].parent) as temp:
        scratch = [Path(temp) / f"{i:02d}.wav" for i in range(len(paths))]
        clips = [{"text": text, "path": str(path.resolve())} for text, path in zip(texts, scratch)]
        encoded = base64.b64encode(SCRIPT.encode("utf-16-le")).decode("ascii")
        result = subprocess.run(
            [shell, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            input=json.dumps({"rate": rate, "clips": clips}).encode("ascii"),
            capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip())
        for path in scratch:
            with wave.open(str(path)) as clip:
                if (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) != (1, 2, 22050) or not clip.getnframes():
                    raise RuntimeError("Unexpected PCM format or empty synthesis output")
        for staged, final in zip(scratch, paths):
            staged.replace(final)


def synthesize_segments(texts, temp_dir, rate=0):
    """Return one 22.05 kHz mono PCM WAV path per segment, in input order."""
    texts = list(texts)
    paths = [Path(temp_dir).resolve() / f"narration-{i:02d}.wav" for i in range(len(texts))]
    if texts:
        _render(texts, paths, rate)
    return paths


def synthesize(text, path, rate=0):
    """Write a single Mandarin segment to the requested local WAV path."""
    dest = Path(path).resolve()
    _render([text], [dest], rate)
    return dest


if __name__=="__main__":
    if sys.argv[1:]==["--worker"]:
        neural_worker()
    elif sys.argv[1:]==["--install-model"]:
        install_model()
    else:
        raise SystemExit("Usage: python film_voice.py --install-model")
