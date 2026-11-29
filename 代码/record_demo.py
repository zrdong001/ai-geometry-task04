"""Export the narrated animation or the shorter, caption-led cut for music."""
import argparse
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import os
import tempfile
import wave

import av
import numpy as np
from PIL import ImageDraw, ImageFont
from scipy.signal import resample_poly


ROOT = Path(__file__).resolve().parent.parent
FPS = 30
AUDIO_HZ = 48000


@dataclass(frozen=True)
class Cue:
    # The visual time is continuous across cues. Speech can lengthen an interval
    # without jumping over or duplicating the geometry at a scene boundary.
    end: float
    caption: str
    spoken: str


CUES = (
    Cue(5, "门边这把椅子，摆得合格吗？题目要求门口至少留出 1 米。",
        "门边这把椅子，摆得合格吗？题目要求，门口至少留出一米。"),
    Cue(10, "从上往下看，找椅子占地边缘和门洞底边之间最近的两个点。",
        "怎么量呢？从上往下看，找椅子边缘和门口这条线之间，最近的两个点。"),
    Cue(14, "实测 47 厘米，还差 53 厘米。",
        "你看，只有四十七厘米，比要求少了五十三厘米。"),
    Cue(17, "有家具，没越界，也没穿墙。只有门距这一项没过。",
        "房间里有椅子，没有越界，也没有穿墙。问题就出在离门太近。"),
    Cue(20, "既然程序会量距离，为什么还需要 AI？看另一个房间。",
        "既然程序会量，为什么还需要人工智能呢？换个房间看看。"),
    Cue(23, "远处的椅子存成一件；门边这把，拆成了八个零件。",
        "远处那把椅子，在文件里是一件。门边这把，却拆成了八个零件。"),
    Cue(27, "看这个接头：椅腿和座板之间留了 4 毫米的缝。",
        "看这里，椅腿的顶端和座板之间，还有四毫米的空隙。"),
    Cue(30, "按 1 毫米容差拼接，这把椅子没有被拼起来。",
        "程序只把相隔一毫米以内的零件连起来。这把椅子，就没拼起来。"),
    Cue(38, "程序只量到远椅：约 2.51 米，判定通过。门边那把被漏查了。",
        "程序量的是远处那把椅子。两米五，当然够了。问题是，门边还有一把没有查。"),
    Cue(43, "AI 看座板四角与椅腿的对应关系，把这些零件归成一把椅子。",
        "换人工智能来认。座板的四个角下面，各有一条椅腿。它把这些零件归成一把椅子。"),
    Cue(48, "先锁定分组，再用同一程序量：近椅只有 76 厘米，房间不通过。",
        "先记下这个分组，再用刚才的程序量。门边只有七十六厘米，没有留够一米。这次判定不通过。"),
    Cue(55, "12 例总体判定：按接触关系拼接答对 9 例，AI 分组答对 12 例。",
        "十二个测试里，按接触关系拼，判对九个。先让人工智能认家具，十二个都对了。"),
    Cue(62, "看过答案再补规则，传统方法也能答对 11 例。改进在于先找全家具。",
        "看过答案再补规则，传统方法也能判对十一个。人工智能帮的忙，就是让程序把该查的家具都找出来。"),
)


@dataclass(frozen=True)
class CaptionBeat:
    end_seconds: float
    scene_end: float
    text: str
    accent: str = ""
    accent_color: str = "#71e8e1"

    @property
    def end_frame(self):
        return round(self.end_seconds * FPS)


def caption_cut_cues(data):
    """Pair reading time with the point reached on the original geometry timeline."""
    from film_scene import AMBER

    official = data["official"]
    hit = official["furniture"][0]["doorChecks"][0]
    threshold = f'{official["checks"]["doorClearance"]["thresholdM"]:g} 米'
    distance = f'{hit["distanceM"] * 100:.0f} 厘米'
    missing = f'{hit["shortfallM"] * 100:.0f} 厘米'
    components = f'{len(data["near"])} 个零件'
    gap = f'{data["gap"] * 1000:.0f} 毫米'
    runs = data["case"]["runs"]
    far = f'{runs["connected"]["minimumM"]:.3f} 米'
    near = f'{runs["ai"]["minimumM"] * 100:.0f} 厘米'
    scores = data["score"]["metrics"]
    count = len(data["score"]["cases"])
    fixed, ai = (scores[k]["overallCorrect"] for k in ("connected", "ai"))
    corrected = data["score"]["semanticControl"]["metrics"]["overallCorrect"]
    return (
        CaptionBeat(3.3, 3.45, f"题目要求，椅子离门口至少 {threshold}。", threshold),
        CaptionBeat(7.7, 12.65, "从椅子占地边缘，量到门洞底边。"),
        CaptionBeat(12, 17, f"实测 {distance}，还差 {missing}。", f"还差 {missing}", AMBER),
        CaptionBeat(15.8, 22.5, f"远椅是整件，近椅分成 {components}。", components, AMBER),
        CaptionBeat(19.1, 26.55, "放大近椅，看看椅腿和座板的接头。"),
        CaptionBeat(22.1, 30, f"接头相隔 {gap}，超出 1 毫米的拼接容差。", gap),
        CaptionBeat(25.4, 34.95, "只按接触关系拼接，就漏掉了近椅。", "漏掉了近椅", AMBER),
        CaptionBeat(28.8, 38, f"远椅距门 {far}，程序误判房间通过。", far),
        CaptionBeat(32.9, 44.0, "AI 根据座板与四条腿的位置，认出近椅。", "认出近椅", AMBER),
        CaptionBeat(36.3, 48, f"同一程序再量近椅，只有 {near}，不通过。", near),
        CaptionBeat(39.9, 53.9, f"{count} 个测试房间，共用同一套测量程序。"),
        CaptionBeat(42.9, 55, f"接触规则判对 {fixed} 例，AI 分组判对 {ai} 例。", f"AI 分组判对 {ai} 例"),
        CaptionBeat(45.5, 60.2, "看过答案后，放宽容差，再允许标记「待定」。"),
        CaptionBeat(48, 62, f"补完这两条规则，传统方法判对 {corrected} 例。", f"{corrected} 例"),
    )


def caption_cut_frame(frame_idx, data, cues):
    from film_scene import render_caption_scene

    if not 0 <= frame_idx < cues[-1].end_frame:
        raise ValueError("帧编号超出字幕剪辑范围")
    start_frame, scene_start = 0, 0.0
    for cue in cues:
        if frame_idx < cue.end_frame:
            offset = frame_idx - start_frame
            scene_t = scene_start + (cue.scene_end - scene_start) * offset / (cue.end_frame - start_frame)
            return render_caption_scene(scene_t, data, cue.text, cue.accent, cue.accent_color, offset / FPS)
        start_frame, scene_start = cue.end_frame, cue.scene_end


def read_audio(path):
    with wave.open(str(path)) as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1,2,22050):
            raise ValueError("Narration must be 22.05 kHz mono PCM")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
    audible = np.flatnonzero(np.abs(samples) > max(.001, np.max(np.abs(samples))*.007))
    if not len(audible):
        raise ValueError("The local voice returned silence")
    margin = 1000
    samples = samples[max(0,audible[0]-margin):min(len(samples),audible[-1]+margin+1)]
    return resample_poly(samples, 320, 147).astype(np.float32)


def timeline(temp_dir, silent, wavs=None):
    if silent:
        clips = [np.zeros(0, dtype=np.float32)] * len(CUES)
    else:
        if wavs is None:
            from film_voice import synthesize_segments
            wavs = synthesize_segments([c.spoken for c in CUES], temp_dir, rate=1)
        if len(wavs)!=len(CUES):
            raise ValueError("配音片段数与分镜不一致")
        clips = [read_audio(p) for p in wavs]
    per_frame = AUDIO_HZ // FPS
    start = 0
    segments, pieces = [], []
    for index,(cue, clip) in enumerate(zip(CUES, clips, strict=True)):
        # Leave discernible breaks at topic changes and a small musical opening.
        lead = .68 if index == 0 else .08
        tail = .38 if cue.end in (17,30,48,55) else .22
        if index == len(CUES)-1:
            tail = 1.05
        seconds = max(cue.end - start, len(clip)/AUDIO_HZ + lead + tail)
        frames = int(np.ceil(seconds * FPS))
        segments.append((start, cue, frames))
        if not silent:
            part = np.zeros(frames*per_frame, dtype=np.float32)
            onset = round(lead*AUDIO_HZ)
            part[onset:onset+len(clip)] = clip
            pieces.append(part)
        start = cue.end
    if silent:
        return segments, None
    track = np.concatenate(pieces)
    active = track[np.abs(track) > .012]
    gain = min(.93/np.max(np.abs(track)), .15/np.sqrt(np.mean(active**2)))
    return segments, track * gain


@lru_cache(maxsize=1)
def caption_font():
    return ImageFont.truetype(str(Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"msyh.ttc"), 27)


def caption(image, text):
    draw = ImageDraw.Draw(image)
    w,h = image.size
    font = caption_font()
    # A fixed baseline and generous separation keep labels in the drawing visible.
    draw.rectangle((0,h-95,w,h),fill="#0b1526")
    draw.line((42,h-84,w-42,h-84), fill="#35495f",width=1)
    if draw.textlength(text,font=font) > w-88:
        raise ValueError("Caption is too wide: "+text)
    draw.text((w/2,h-45),text,font=font,anchor="mm",fill="#f2f5f4")


def encode_frames(target, frames, audio=None):
    target = target.resolve()
    with tempfile.TemporaryDirectory(dir=target.parent) as t:
        tmp = Path(t)
        movie = tmp/"task04.mp4"
        with av.open(str(movie),"w",options={"movflags":"+faststart"}) as out:
            video = out.add_stream("libx264",rate=FPS)
            video.width,video.height,video.pix_fmt = 1280,720,"yuv420p"
            video.options = {"crf":"18","preset":"fast"}
            if audio is not None:
                narration = out.add_stream("aac",rate=AUDIO_HZ)
                narration.layout="mono"
                narration.bit_rate=96000
            count = 0
            for frame_idx, frame_img in enumerate(frames):
                if frame_img.size != (1280,720): raise ValueError("Unexpected geometry canvas")
                vf=av.VideoFrame.from_image(frame_img); vf.pts=frame_idx;vf.time_base=Fraction(1,FPS)
                for packet in video.encode(vf):out.mux(packet)
                if audio is not None:
                    lo,hi=frame_idx*(AUDIO_HZ//FPS),(frame_idx+1)*(AUDIO_HZ//FPS)
                    af=av.AudioFrame.from_ndarray(np.ascontiguousarray(audio[None,lo:hi]),format="flt",layout="mono")
                    af.pts=lo;af.sample_rate=AUDIO_HZ;af.time_base=Fraction(1,AUDIO_HZ)
                    for packet in narration.encode(af):out.mux(packet)
                count += 1
            for packet in video.encode():out.mux(packet)
            if audio is not None:
                for packet in narration.encode():out.mux(packet)
        movie.replace(target)
    print(f"{count} frames / {FPS} fps / {count/FPS:.2f} seconds; " + ("captioned" if audio is None else "Mandarin AAC + captions"))


def render_tracks(target, segments, audio):
    from film_scene import DURATION, load_scene, render_frame

    if abs(segments[-1][1].end - DURATION) > 1e-6:
        raise ValueError("旁白和动画时间轴的结尾不一致")
    data = load_scene()

    def narrated_frames():
        for start, cue, frames in segments:
            for offset in range(frames):
                visual_t = start + (cue.end-start)*offset/frames
                image = render_frame(visual_t, data)
                caption(image, cue.caption)
                yield image

    encode_frames(target, narrated_frames(), audio)


def export_caption_cut(target):
    from film_scene import load_scene

    data = load_scene()
    cues = caption_cut_cues(data)
    frames = (caption_cut_frame(i, data, cues) for i in range(cues[-1].end_frame))
    encode_frames(target, frames)


def join_picture_tracks(prefix, suffix, target, prefix_seconds):
    """Append encoded H.264 packets, keeping the prefix's exact picture and timestamps."""
    target = target.resolve()
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        joined = Path(scratch) / "joined.mp4"
        with av.open(str(prefix)) as left, av.open(str(suffix)) as right:
            first, last = left.streams.video[0], right.streams.video[0]
            expected = ("h264", 1280, 720, FPS)
            for stream in (first, last):
                if (stream.codec_context.name, stream.width, stream.height, stream.average_rate) != expected:
                    raise ValueError("Expected 1280x720 H.264 at 30 fps on both sides of the edit")
                if stream.start_time != 0 or stream.duration is None:
                    raise ValueError("Expected two picture tracks starting at zero")
            if first.frames != prefix_seconds * FPS or first.duration * first.time_base != prefix_seconds:
                raise ValueError(f"The supplied opening must be the {prefix_seconds}-second explainer")
            if first.codec_context.extradata != last.codec_context.extradata or first.time_base != last.time_base:
                raise ValueError("The H.264 streams have different coding parameters. Omit --reuse-picture to render both.")
            with av.open(str(joined), "w", options={"movflags": "+faststart"}) as out:
                video = out.add_stream_from_template(first)
                for source, stream, offset in ((left, first, 0), (right, last, first.duration)):
                    for packet in source.demux(stream):
                        if packet.dts is None:
                            continue
                        packet.pts += offset
                        packet.dts += offset
                        packet.stream = video
                        out.mux(packet)
        joined.replace(target)


def export_explainer(target, new_chairs=False, prefix=None):
    from film_explainer import frames, load_explainer, shots

    scene = load_explainer(new_chairs)
    edit = shots(scene)
    if prefix is None:
        encode_frames(target, frames(scene, edit, FPS))
        return
    original_end = scene["blind_start"]
    with tempfile.TemporaryDirectory(dir=target.resolve().parent) as scratch:
        ending = Path(scratch) / "ending.mp4"
        encode_frames(ending, frames(scene, edit, FPS, start_at=original_end))
        join_picture_tracks(prefix, ending, target, original_end)
    print(f"Joined {original_end}s opening and {edit[-1].end-original_end}s ending: {target}")


def export(target, silent=False):
    with tempfile.TemporaryDirectory() as voice_dir:
        segments, audio = timeline(Path(voice_dir), silent)
        render_tracks(target, segments, audio)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--explainer", action="store_true", help="Render the 108-second Task 04 and S12 explanation with Chinese captions, without audio")
    mode.add_argument("--caption-cut",action="store_true",help="Render the 48-second picture edit with short captions and no audio track")
    mode.add_argument("--silent",action="store_true",help="Render only the picture and Chinese captions")
    mode.add_argument("--music",type=Path,help="Mix a supplied music file below the Mandarin voice")
    cli.add_argument("--new-chairs", action="store_true", help="Append the scored new-chair blind test to --explainer")
    cli.add_argument("--reuse-picture", type=Path, help="Copy the existing 108-second explainer picture when appending the blind test")
    cli.add_argument("--music-start",type=float,default=0,help="Start offset in the supplied audio, in seconds")
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    if args.new_chairs and not args.explainer:
        cli.error("--new-chairs requires --explainer")
    if args.reuse_picture and not args.new_chairs:
        cli.error("--reuse-picture requires --explainer --new-chairs")
    if args.explainer:
        name = "家具摆放检查_新椅盲测画面.mp4" if args.new_chairs else "家具摆放检查_讲解画面.mp4"
        export_explainer(args.output or ROOT/name, args.new_chairs, args.reuse_picture)
    elif args.caption_cut:
        export_caption_cut(args.output or ROOT/"家具摆放检查_短字幕画面.mp4")
    elif args.music:
        from mix_bgm import mix
        target=args.output or ROOT/"家具摆放检查.mp4"
        with tempfile.TemporaryDirectory(dir=target.resolve().parent) as scratch:
            master=Path(scratch)/"narration.mp4"
            export(master)
            mix(master,args.music,target,args.music_start)
    else:
        name="家具摆放检查_仅字幕版.mp4" if args.silent else "家具摆放检查_旁白版.mp4"
        export(args.output or ROOT/name,args.silent)
