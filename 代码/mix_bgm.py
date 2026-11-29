"""Add a music-only soundtrack, or mix music below an existing narration.

The picture is remuxed, including its baked-in captions. No music is fetched.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile

import av
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.io import wavfile


RATE = 48000
EXCERPT_S = 60.0
SPEECH_MARGIN_DB = 13.5
# Matching 0.46 s passages in the verified Vibe excerpt. Measured L/R
# correlations are 0.918/0.940. The separation is one repeating musical phrase.
RETURN_S, LEAVE_S, CROSSFADE_S = 37.4935, 54.5, .46
ROOT = Path(__file__).resolve().parent.parent


def decode_audio(path, layout):
    convert = av.AudioResampler(format="fltp", layout=layout, rate=RATE)
    pieces = []
    with av.open(str(path)) as container:
        audio, = container.streams.audio
        for frame in container.decode(audio):
            pieces.extend(f.to_ndarray() for f in convert.resample(frame))
        pieces.extend(f.to_ndarray() for f in convert.resample(None))
    if not pieces:
        raise ValueError(f"No audio samples in {path.name}")
    return np.concatenate(pieces, axis=1)


def rms(samples):
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def arrange_score(score, samples):
    if score.shape[1] >= samples:
        return score[:, :samples].copy()
    back, leave, width = [round(t*RATE) for t in (RETURN_S, LEAVE_S, CROSSFADE_S)]
    if leave+width > score.shape[1]:
        return score.copy()
    tail, head = score[:,leave:leave+width], score[:,back:back+width]
    # Do not apply this track-specific splice to material without the same phrase.
    norm = np.sqrt(np.sum(head**2, axis=1) * np.sum(tail**2, axis=1))
    if np.any(norm < 1e-8) or np.min(np.sum(head*tail,axis=1) / np.maximum(norm,1e-8)) < .80:
        return score.copy()
    weight = .5-.5*np.cos(np.linspace(0,np.pi,width,dtype=np.float32))
    crossfade = tail*(1-weight) + head*weight
    repeats = int(np.ceil((samples-score.shape[1])/(leave-back)))
    chunks = [score[:,:leave]]
    for index in range(repeats):
        chunks += [crossfade,score[:,back+width:(leave if index<repeats-1 else score.shape[1])]]
    return np.concatenate(chunks,axis=1)[:,:samples]


def arrange_vibe_preview(source, seconds, dest):
    """Extend the supplied 60-second Vibe excerpt at its matched musical phrase."""
    score = decode_audio(source, "stereo")[:, :round(EXCERPT_S * RATE)]
    needed = round(seconds * RATE)
    bed = arrange_score(score, needed)
    if bed.shape[1] != needed:
        raise ValueError("输入片段未匹配到 Vibe 版的乐句接点，无法接续到指定时长")
    wavfile.write(dest, RATE, np.ascontiguousarray(bed.T, dtype=np.float32))


def yield_music_headroom(voice, bed):
    # A voice peak should reduce only the music around that instant. Keep the
    # stereo image intact and leave the dialogue samples untouched.
    ceiling = .955
    required = np.where(np.abs(bed)>1e-7,
                        (ceiling-np.sign(bed)*voice)/np.maximum(np.abs(bed),1e-7),1)
    required = np.clip(required.min(axis=0),0,1)
    if required.min()>=1:
        return
    hop=RATE//100
    frames=np.pad(required,(0,(-len(required))%hop),constant_values=1).reshape(-1,hop).min(axis=1)
    smooth=gaussian_filter1d(minimum_filter1d(frames,size=11,mode="nearest"),sigma=1.5,mode="nearest")
    centers=(np.arange(len(frames))+.5)*hop
    bed *= np.minimum(required,np.interp(np.arange(len(voice)),centers,smooth))


def prepare_mix(source, music, samples, start_s=0, speech_margin_db=SPEECH_MARGIN_DB):
    if not np.isfinite(start_s) or start_s < 0:
        raise ValueError("音乐起点必须是非负且有限的秒数")
    if not np.isfinite(speech_margin_db) or speech_margin_db <= 0:
        raise ValueError("讲话时的音乐衰减必须为正的有限分贝数")
    voice = decode_audio(source, "mono")[0, :samples]
    if len(voice) != samples:
        raise ValueError("原片旁白短于视频时长")
    score = decode_audio(music, "stereo")
    start = round(start_s*RATE)
    score = score[:, start:start+round(EXCERPT_S*RATE)]
    if score.shape[1] < 2*RATE or rms(score) < 1e-5:
        raise ValueError("所选音乐段落为空、太短或静音")

    score=arrange_score(score,samples)
    # The supplied preview is sub-bass heavy. A gentle low shelf gives the
    # melody a larger share of the final music level, especially on laptops.
    bass=sosfiltfilt(butter(2,95,btype="lowpass",fs=RATE,output="sos"),score,axis=1).astype(np.float32)
    score -= (1-10**(-3.5/20))*bass
    # Give 1.2–3.5 kHz a little extra space only while the presenter speaks.
    presence=sosfiltfilt(butter(2,(1200,3500),btype="bandpass",fs=RATE,output="sos"),score,axis=1).astype(np.float32)
    hop = RATE//50
    padded = np.pad(voice, (0, (-samples)%hop))
    levels = np.sqrt(np.mean(padded.reshape(-1,hop)**2, axis=1))
    db = 20*np.log10(np.maximum(levels, 1e-8))
    active = np.repeat(db > -39, hop)[:samples]
    if not np.any(active):
        raise ValueError("未检测到足够强度的旁白")
    activity = np.clip((db+49)/21, 0, 1)
    speech = gaussian_filter1d(maximum_filter1d(activity,size=7,mode="nearest"),sigma=2,mode="nearest")
    centers = (np.arange(len(levels))+.5)*hop
    duck = np.interp(np.arange(samples),centers,speech)
    bed = np.zeros((2,samples), np.float32)
    t = np.arange(score.shape[1])/RATE
    fades = np.minimum(np.clip(t/.50,0,1), np.clip((len(t)/RATE-t)/1.6,0,1))
    fades = .5-.5*np.cos(np.pi*fades)
    bed[:,:len(t)] = (score-(1-10**(-1.6/20))*presence*duck[:len(t)])*fades
    bed *= (10**(-5.5*duck/20)).astype(np.float32)
    active_rms = rms(voice[active])
    # Calibrate against the actual music while the narrator is speaking.
    bed *= active_rms*10**(-speech_margin_db/20)/max(rms(bed[:,active]),1e-8)
    yield_music_headroom(voice,bed)
    return voice, bed, active


def mix(source, music, output, start_s=0, speech_margin_db=SPEECH_MARGIN_DB):
    source,music,output = [Path(p).resolve() for p in (source,music,output)]
    if output in (source,music):
        raise ValueError("输入请选纯旁白原片，输出请用独立文件名")
    with av.open(str(source)) as inp, tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        vsrc, = inp.streams.video
        seconds = float(vsrc.duration*vsrc.time_base)
        n = round(seconds*RATE)
        voice, bed, active = prepare_mix(source,music,n,start_s,speech_margin_db)
        mixed = np.ascontiguousarray(voice[None,:]+bed)
        staging = Path(scratch)/"mixed.mp4"
        with av.open(str(staging),"w",options={"movflags":"+faststart"}) as out:
            picture = out.add_stream_from_template(vsrc)
            sound = out.add_stream("aac",rate=RATE)
            sound.layout="stereo"
            sound.bit_rate=160000
            sound.metadata["language"]="zho"
            at = 0
            def feed_audio(until):
                nonlocal at
                while at < min(until,n):
                    end=min(at+1024,n)
                    frame=av.AudioFrame.from_ndarray(np.ascontiguousarray(mixed[:,at:end]),format="fltp",layout="stereo")
                    frame.sample_rate=RATE;frame.time_base=Fraction(1,RATE);frame.pts=at
                    for packet in sound.encode(frame):
                        out.mux(packet)
                    at=end
            for packet in inp.demux(vsrc):
                if packet.dts is None:
                    continue
                feed_audio(round(float(packet.dts*packet.time_base)*RATE))
                packet.stream=picture
                out.mux(packet)
            feed_audio(n)
            for packet in sound.encode():out.mux(packet)
        with av.open(str(staging)) as check:
            if check.streams.video[0].frames != vsrc.frames or len(check.streams.audio)!=1:
                raise ValueError("输出帧数或音轨数量异常")
        staging.replace(output)
    difference = 20*np.log10(rms(voice[active])/rms(bed[:,active]))
    print(f"{seconds:.3f} s; speech-active music {difference:.2f} dB below narration; peak {np.max(abs(mixed)):.4f}")


def music_only(video, music, output, start_s=0, preserve_intro=False):
    """Copy the captioned video and build its sole audio track from music."""
    video, music, output = [Path(p).resolve() for p in (video, music, output)]
    if output in (video, music):
        raise ValueError("输入和输出需使用不同的路径")
    if not np.isfinite(start_s) or start_s < 0:
        raise ValueError("音乐起点必须是非负且有限的秒数")
    with av.open(str(video)) as movie, av.open(str(music)) as album:
        picture = movie.streams.video[0]
        sound = album.streams.audio[0]
        duration = float(picture.duration * picture.time_base)
        if sound.duration is not None and float(sound.duration * sound.time_base) + .02 < start_s + duration:
            raise ValueError(f"音乐需从所选起点连续覆盖 {duration:.3f} 秒")

    fade_in, fade_out = min(.45, duration / 4), min(1.55, duration / 3)
    opening = "" if preserve_intro else f"afade=t=in:d={fade_in},"
    selection = (
        f"atrim=start={start_s}:duration={duration},asetpts=PTS-STARTPTS,"
        f"aresample={RATE},{opening}"
        f"afade=t=out:st={duration-fade_out}:d={fade_out}"
    )
    target = "loudnorm=I=-17:TP=-1.5:LRA=11"
    analysis = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(music),
         "-map", "0:a:0", "-af", f"{selection},{target}:print_format=json", "-f", "null", "-"],
        capture_output=True, encoding="utf-8", errors="replace", check=True
    )
    report, _ = json.JSONDecoder().raw_decode(analysis.stderr[analysis.stderr.rindex("{"):])
    keys = {"measured_I":"input_i", "measured_TP":"input_tp", "measured_LRA":"input_lra",
            "measured_thresh":"input_thresh", "offset":"target_offset"}
    measured = {param:float(report[field]) for param,field in keys.items()}
    if not all(np.isfinite(v) for v in measured.values()):
        raise ValueError("无法测得所选音乐段落的响度")
    params = ":".join(f"{param}={value}" for param,value in measured.items())
    with tempfile.TemporaryDirectory(dir=output.parent) as temp_dir:
        staging = Path(temp_dir) / "captioned_music.mp4"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(video),
             "-i", str(music), "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1",
             "-c:v", "copy", "-af", f"{selection},{target}:{params}:linear=true",
             "-c:a", "aac", "-ar", str(RATE), "-ac", "2", "-b:a", "192k",
             "-metadata:s:a:0", "title=Music", "-movflags", "+faststart", str(staging)],
            check=True
        )
        with av.open(str(staging)) as result:
            track, = result.streams.audio
            if abs(float(track.duration * track.time_base) - duration) > .04:
                raise ValueError("配乐时长与动画不一致")
        staging.replace(output)
    print(f"Music only, {duration:.3f} s: {output}")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video",type=Path)
    cli.add_argument("music",type=Path)
    cli.add_argument("--music-only",action="store_true",help="Use only the music track, with fades and loudness matching (requires FFmpeg)")
    cli.add_argument("--preserve-intro",action="store_true",help="Keep the recording's original attack without an extra fade-in")
    cli.add_argument("--loop-vibe",action="store_true",help="For local review, extend the supplied Vibe excerpt at its verified phrase boundary")
    cli.add_argument("--music-start",type=float,default=0,help="Source offset in seconds")
    cli.add_argument("--speech-margin-db",type=float,default=SPEECH_MARGIN_DB,help="RMS narration-to-music gap while speech is active (default 13.5 dB)")
    cli.add_argument("--output",type=Path,default=ROOT/"家具摆放检查.mp4")
    args=cli.parse_args()
    if args.preserve_intro and not args.music_only:
        cli.error("--preserve-intro 需要 --music-only")
    if args.loop_vibe:
        if not args.music_only or args.music_start != 0:
            cli.error("--loop-vibe 需配合 --music-only 使用，输入为从试听片段开头截取的音源")
        if args.music.resolve() == args.output.resolve():
            cli.error("输出文件与输入音源重名")
        with av.open(str(args.video)) as movie:
            picture = movie.streams.video[0]
            duration = float(picture.duration * picture.time_base)
        with tempfile.TemporaryDirectory() as tmp:
            score = Path(tmp) / "arranged.wav"
            arrange_vibe_preview(args.music, duration, score)
            music_only(args.video, score, args.output, preserve_intro=args.preserve_intro)
    elif args.music_only:
        music_only(args.video,args.music,args.output,args.music_start,args.preserve_intro)
    else:
        mix(args.video,args.music,args.output,args.music_start,args.speech_margin_db)
