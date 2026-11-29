"""《量线之间》：为家具间距演示创作的原创无词器乐。音色全部由振荡器与噪声合成。"""

import argparse
import math
import wave
from pathlib import Path

import numpy as np


RATE = 48_000
TAU = 2 * math.pi

# Each measure has a bass note, a close keyboard voicing and a written lead line.
# Lead tuples are (start in beats, MIDI pitch, held beats).
BARS = {
    "d": (38, (57, 60, 64, 65), ((0.5, 69, .65), (1.5, 76, .43), (2.25, 74, 1.1))),
    "b": (34, (53, 57, 60, 62), ((0, 72, .75), (1.5, 69, .42), (2.5, 65, 1.05))),
    "f": (41, (57, 60, 62, 67), ((.25, 67, .55), (1, 69, .36), (1.75, 72, .78), (3.25, 69, .47))),
    "c": (36, (55, 60, 62, 64), ((0, 67, 1.25), (2, 64, .68), (3, 67, .52))),
    "g": (43, (53, 57, 58, 62), ((.5, 70, .68), (1.5, 74, .32), (2, 77, .75), (3.25, 76, .4))),
    "e": (40, (55, 58, 62, 65), ((0, 74, 1.2), (1.75, 70, .5), (2.75, 67, .68))),
    "a": (33, (55, 57, 61, 64), ((.25, 69, .65), (1.5, 67, .45), (2.25, 64, .45), (3.25, 73, .38))),
    "h": (38, (53, 57, 62, 64), ((0, 74, 1.25), (2, 69, .5), (2.75, 65, .85))),
    "z": (38, (53, 57, 62, 64), ((0, 74, 2.8),)),
}
PHRASES = ("dbfc", "gbcd", "gbea", "dbfc", "gbfa")


def render(seconds):
    frames = round(seconds * RATE)
    if frames < 1:
        raise ValueError("时长须至少为一个采样点")
    mix = np.zeros((frames, 2), np.float32)
    rng = np.random.default_rng(47209)
    tail = min(1.25, seconds * .055)
    count = max(1, round((seconds - tail) / 10.0))
    beat = (seconds - tail) / (16 * count)

    def play(voice, start, midi, held, gain, pan):
        release = {"keys": .72, "lead": .95, "air": .58, "bass": .22,
                   "tap": .11, "brush": .055}[voice]
        length = held + release
        offset = round(start * RATE)
        samples = min(round(length * RATE), frames - offset)
        if samples <= 0:
            return
        t = np.arange(samples, dtype=np.float64) / RATE
        phase = TAU * 440 * 2 ** ((midi - 69) / 12) * t
        fade = np.clip((length - t) / release, 0, 1)
        fade = fade * fade * (3 - 2 * fade)
        if voice == "keys":
            tone = (np.sin(phase) + .39 * np.exp(-2.5 * t) * np.sin(2 * phase)
                    + .17 * np.exp(-4 * t) * np.sin(3.008 * phase))
            env = (1 - np.exp(-155 * t)) * np.exp(-2.1 * t)
        elif voice == "lead":
            # A soft struck tine, followed by a slowly opening vibrato.
            vib = .0024 * np.minimum(t, .9) * np.sin(TAU * 4.7 * t)
            tone = (np.sin(phase + vib * 22) + .27 * np.exp(-2.5 * t) * np.sin(2 * phase)
                    + .21 * np.exp(-6.5 * t) * np.sin(4.012 * phase))
            env = (1 - np.exp(-85 * t)) * np.exp(-.98 * t)
        elif voice == "air":
            tone = (.60 * np.sin(phase) + .40 * np.sin(1.0018 * phase)
                    + .12 * np.sin(2 * phase))
            env = (1 - np.exp(-4.4 * t)) * (.83 + .17 * np.cos(2.2 * t))
        elif voice == "bass":
            tone = np.sin(phase) + .44 * np.sin(2 * phase) + .15 * np.sin(3 * phase)
            env = (1 - np.exp(-63 * t)) * np.exp(-1.8 * t)
        elif voice == "tap":
            tone = np.sin(TAU * (66 * t + 2.5 * (1 - np.exp(-24 * t))))
            env = (1 - np.exp(-160 * t)) * np.exp(-15 * t)
        else:
            noise = rng.normal(0, .5, samples)
            tone = noise - np.roll(noise, 1)
            env = (1 - np.exp(-340 * t)) * np.exp(-46 * t)
        sound = (gain * tone * env * fade).astype(np.float32)
        angle = (pan + 1) * math.pi / 4
        mix[offset:offset + samples, 0] += math.cos(angle) * sound
        mix[offset:offset + samples, 1] += math.sin(angle) * sound

    for part in range(count):
        closing = part == count - 1
        phrase = "geaz" if closing else PHRASES[part % len(PHRASES)]
        energy = (.56, .76, .96, .66, 1)[part % len(PHRASES)] if not closing else .70
        for bar, symbol in enumerate(phrase):
            root, chord, theme = BARS[symbol]
            start = (part * 16 + bar * 4) * beat
            final = symbol == "z"
            play("bass", start, root, (3.0 if final else 1.45) * beat, .26, -.05)
            if energy > .70 and not final:
                play("bass", start + 2.55 * beat, root + 7, .64 * beat, .13, .04)
            pad_hold = 4 * beat + .50 * tail if final else 3.8 * beat
            for i, pitch in enumerate(chord):
                play("air", start + i * .011, pitch, pad_hold,
                     .044 * (.72 + energy * .28), (i - 1.5) * .35)
            order = (0, 2, 1, 3, 2) if bar % 2 == 0 else (1, 3, 0, 2, 1)
            steps = (0, .75, 1.5, 2.5, 3.25)
            for i, (step, idx) in enumerate(zip(steps, order)):
                if (final and i > 2) or (part == 0 and bar == 0 and i == 4):
                    continue
                play("keys", start + step * beat + .008 * (i % 2), chord[idx],
                     .48 * beat, (.19 if i in (0, 3) else .14) * (.60 + energy * .40),
                     -.30 + idx * .12)
            for i, (step, pitch, held) in enumerate(theme):
                play("lead", start + step * beat, pitch, held * beat,
                     (.26 if i == 0 else .22) * (.9 + .1 * energy), .14)
            if not final:
                for step in (0, 2):
                    play("tap", start + step * beat, 36, .1, .15 * energy, -.02)
                if part > 0:
                    for i, step in enumerate((.5, 1, 1.5, 2.5, 3, 3.5)):
                        play("brush", start + step * beat + .012, 0, .06,
                             (.063 if i in (1, 4) else .029) * energy, .36 * (-1) ** i)

    # Short, decorrelated reflections leave the melody clear at the centre.
    dry = mix.copy()
    for delay, gain, flip in ((.041, .11, True), (.087, .075, False),
                               (.149, .052, True), (.219, .033, False), (.312, .021, True)):
        lag = round(delay * RATE)
        if lag < frames:
            mix[lag:] += gain * (dry[:-lag, ::-1] if flip else dry[:-lag])
    fade_in = min(frames, round(.035 * RATE))
    fade_out = min(frames, round(min(1.0, seconds * .09) * RATE))
    mix[:fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32)[:, None]
    if fade_out:
        mix[-fade_out:] *= np.linspace(1, 0, fade_out, dtype=np.float32)[:, None]
    peak = np.max(np.abs(mix))
    if peak > 0:
        mix *= .80 / peak
    return mix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, required=True, help="片长，单位为秒")
    parser.add_argument("--output", type=Path, required=True, help="输出立体声 PCM WAV")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration 需要大于零的有限数值")
    audio = render(args.duration)
    pcm = np.rint(audio * 8388607).astype("<i4")
    packed = pcm.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.output), "wb") as dest:
        dest.setparams((2, 3, RATE, 0, "NONE", "not compressed"))
        dest.writeframes(packed)


if __name__ == "__main__":
    main()
