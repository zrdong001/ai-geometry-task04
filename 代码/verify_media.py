"""Decode the submitted film and compare its burned-in captions with the edit."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import av
import numpy as np

from film_scene import load_scene, render_svg


ROOT = Path(__file__).resolve().parent.parent
FPS = 30
CAPTION_BOX = (0, 640, 1280, 704)


def check_labels(scene):
    for time, label in [(14.5, "0.470 m"), (27.5, "4 mm"), (36, "2.512 m"), (46, "0.760 m")]:
        root = ET.fromstring(render_svg(time, scene))
        if label not in " ".join(root.itertext()):
            raise ValueError(f"SVG at {time}s is missing {label}")


def caption_references(scene):
    from record_demo import caption_cut_cues, caption_cut_frame

    cues = caption_cut_cues(scene)
    start = 0
    references = {}
    for cue in cues:
        if cue.end_frame <= start or not cue.text.strip():
            raise ValueError(f"Invalid caption after frame {start}")
        index = (start + cue.end_frame - 1) // 2
        image = caption_cut_frame(index, scene, cues)
        references[index] = (cue.text, np.asarray(image.crop(CAPTION_BOX).convert("L")))
        start = cue.end_frame
    if not references:
        raise ValueError("The edit contains no captions")
    return references, start


def explainer_references(new_chairs=False):
    from film_explainer import load_explainer, shots, frame_at

    data = load_explainer(new_chairs)
    edit = shots(data)
    official = data["official"]
    hit = data["hit"]
    chair = data["chair"]
    scores = data["score"]
    runs = data["case"]["runs"]
    split_ref, split_answer, split_result = data["split"]
    split_reviewed = split_result["splitReviewed"]
    n = len(scores["cases"])
    targets = {
        "① 房间里有家具吗？": [f"{official['checks']['count']['count']} 件"],
        "② 整把椅子都在地板内吗？": [f"{chair['footprintAreaM2']:.3f} m²", f"{chair['outsideAreaM2']:g} m²"],
        "③ 椅子有没有穿进墙体？": [f"{w['intersectionVolumeM3']:g} m³" for w in chair["wallChecks"]],
        "④ 椅子离门洞够远吗？": [f"{hit['distanceM']:.3f} m", f"{hit['shortfallM']:.3f} m", f"{data['threshold']:g} m", "门洞底边"],
        "模型 C 最终通过了吗？": ["总体", official["overall"]],
        "怎样复核这条尺寸线？": [f"{r['thresholdM']:.2f} m" for r in data["validation"]["thresholdTrials"]],
        "同一把椅子拆成节点，还认得出来吗？": [
            f"原椅 {split_ref['chairTriangleCount']} 个三角面保持原位",
            f"仅改为 {len(split_answer['groups'][0])} 个节点   /   颜色区分分片",
            f"{split_reviewed['minimumM']:.3f} m  <  {data['threshold']:g} m",
            f"{len(split_answer['uncertain'])} 个挂墙节点仍待定",
            f"全屋占地、穿墙仍为{split_reviewed['statuses']['footprint']}。"],
        "为什么靠接触拼不出近椅？": [f"{data['gap']*1000:g} mm", f"{data['contact_mm']:g} mm"],
        "同一个房间，为什么会有两个答案？": [f"{runs[k]['minimumM']:.3f} m" for k in ("connected","ai")],
        "换一批构造案例，各判对了多少？": [f"{m['overallCorrect']} / {n}" for m in
                             (scores["metrics"]["connected"], scores["metrics"]["ai"],
                              scores["semanticControl"]["metrics"], data["seat_audit"]["metrics"])],
    }
    from collections import Counter
    if new_chairs:
        from film_chair_test import required_labels

        targets.update(required_labels(data["blind"], edit[-3:]))
    captions, pictures, windows = {}, {}, []
    start = 0
    for shot in edit:
        if shot.end - start < 5 or not shot.caption.strip():
            raise ValueError(f"Insufficient reading time for {shot.question}")
        for time in (start,start+3):
            canvas = frame_at(time,data,edit)
            frame = canvas.result()
            idx = round(time * FPS)
            drawing = np.array(frame.crop((40,139,1240,617)).resize((600,239)), dtype=np.int16)
            values = []
            if time == start+3:
                labels = Counter(canvas.labels)
                missing = Counter(targets.get(shot.question,[])) - labels
                if missing:
                    raise ValueError(f"{shot.question} missing result text: {missing}")
                for text,box in canvas.label_bounds:
                    if text in targets.get(shot.question,[]):
                        values.append((text,box,np.array(frame.crop(box).convert("L"),dtype=np.int16)))
                captions[idx] = (shot.caption,np.asarray(frame.crop(CAPTION_BOX).convert("L")))
                windows.append((start*FPS,idx))
            pictures[idx] = drawing, values
        start = shot.end
    if targets.keys() - {s.question for s in edit}:
        raise ValueError("One or more measurement shots are missing")
    return captions, pictures, windows, start*FPS


def check_drawing(frame,index,reference):
    drawing,values=reference
    full=frame.to_image()
    im = full.crop((40,139,1240,617)).resize((600,239))
    pixels = np.asarray(im,dtype=np.int16)
    err = np.abs(pixels-drawing).mean(axis=2)
    if err.mean()>3.8 or np.mean(err>32)>.008:
        raise ValueError(f"Drawing or numeric labels differ from the edit at {index/FPS}s")
    for text,box,expected in values:
        actual = np.asarray(full.crop(box).convert("L"),dtype=np.int16)
        error_pixels = np.abs(actual-expected)>48
        if error_pixels.sum()>12:
            raise ValueError(f"Decoded label {text!r} differs by {error_pixels.sum()} pixels at {index/FPS}s")
    return pixels


def check_caption(frame, index, text, reference):
    pixels = np.asarray(frame.to_image().crop(CAPTION_BOX).convert("L"))
    # Compare bright strokes against the dark subtitle band in both directions.
    # Two luminance thresholds tolerate small codec changes at antialiased edges.
    strokes = reference > 155
    if strokes.sum() < 100:
        raise ValueError(f"Reference caption has no readable strokes at {index / FPS:.2f}s: {text}")
    different = (strokes & (pixels < 110)) | ((pixels > 155) & (reference < 110))
    # Local counts prevent a changed character from passing on a long line.
    rows, columns = different.shape
    tile_counts = different.reshape(rows // 16, 16, columns // 16, 16).sum(axis=(1, 3))
    if different.sum() > 0.02 * strokes.sum() or tile_counts.max() > 12:
        raise ValueError(f"Burned-in caption differs at {index / FPS:.2f}s: {text} "
                         f"({different.sum()} stroke pixels, {tile_counts.max()} in one tile)")


def check_picture(path, references, expected_frames, silent, pictures=None, windows=()):
    pictures = pictures or {}
    drawings = {}
    with av.open(str(path)) as movie:
        if len(movie.streams.video) != 1:
            raise ValueError("Expected one video stream")
        if len(movie.streams.audio) != (0 if silent else 1):
            raise ValueError(f"Expected {0 if silent else 1} audio streams, found {len(movie.streams.audio)}")
        video = movie.streams.video[0]
        if (video.codec_context.name, video.width, video.height, video.average_rate) != ("h264", 1280, 720, FPS):
            raise ValueError("Expected 1280x720 H.264 at 30 fps")
        frames = changes = comparisons = matched = 0
        previous = None
        for frame in movie.decode(video):
            if frame.pts is None or abs(frame.pts * frame.time_base - frames / FPS) > 0.0001:
                raise ValueError(f"Unexpected presentation timestamp at frame {frames}")
            if frames in references:
                check_caption(frame, frames, *references[frames])
                matched += 1
            if frames in pictures:
                drawings[frames] = check_drawing(frame,frames,pictures[frames])
            if frames % 6 == 0:
                # Exclude the header and subtitles. Check motion of the drawing itself.
                gray = frame.reformat(256, 144, format="gray").to_ndarray()
                drawing = gray[20:120, 8:248].astype(np.int16)
                if previous is not None:
                    changes += int(np.abs(drawing - previous).mean() > 0.35)
                    comparisons += 1
                previous = drawing
            frames += 1
        if not 0 < frames <= 300 * FPS or frames != video.frames:
            raise ValueError(f"Decoded {frames} frames, container reports {video.frames}")
        if expected_frames is not None and (frames != expected_frames or matched != len(references)):
            raise ValueError(f"Edit expects {expected_frames} frames and {len(references)} captions, "
                             f"found {frames} frames and checked {matched} captions")
        if windows:
            for first,last in windows:
                if np.abs(drawings[last]-drawings[first]).mean() < .12:
                    raise ValueError(f"No diagram movement after {first / FPS}s")
        elif not comparisons or changes / comparisons < 0.40:
            raise ValueError(f"Only {changes}/{comparisons} main drawing samples changed")
        return frames, changes, comparisons


def check_audio(path, seconds, legacy):
    with av.open(str(path)) as movie:
        audio = movie.streams.audio[0]
        rate = audio.codec_context.sample_rate
        channels = audio.codec_context.channels
        if audio.codec_context.name != "aac" or (not legacy and channels != 2):
            raise ValueError(f"Unexpected audio format: {audio.codec_context.name}, {channels} channel(s)")
        next_sample = 0
        energy = []
        for frame in movie.decode(audio):
            if frame.pts is None or frame.sample_rate != rate:
                raise ValueError("Invalid audio timestamp or sampling rate")
            start = round(frame.pts * frame.time_base * rate)
            if abs(start - next_sample) > 1:
                raise ValueError(f"Audio discontinuity at {next_sample / rate:.3f}s: next frame at {start / rate:.3f}s")
            samples = frame.to_ndarray()
            if samples.shape != (channels, frame.samples) or not np.isfinite(samples).all():
                raise ValueError("Decoded AAC has unexpected channel data or invalid samples")
            energy.append(np.mean(samples ** 2, axis=0))
            next_sample = start + frame.samples
        if not energy:
            raise ValueError("The audio stream contains no samples")
        # MP4 carries an exact presentation interval. Decoding the final AAC
        # packet can return as many as 1023 additional codec padding samples.
        if (audio.start_time != 0 or audio.duration is None
                or abs(float(audio.duration * audio.time_base) - seconds) > 0.002
                or not -0.002 <= next_sample / rate - seconds <= 1024 / rate + 0.002):
            raise ValueError(f"Audio interval does not cover the {seconds:.3f}s picture "
                             f"(decoded through {next_sample / rate:.3f}s)")
        power = np.concatenate(energy)[:round(seconds * rate)]
        if np.sqrt(power.mean()) <= 0.015:
            raise ValueError("Overall audio level too low")
        if not legacy:
            # Allow intentional opening and closing fades. Check every whole
            # second in the interior for a music bed that stops partway through.
            whole_seconds = len(power) // rate
            per_second = power[:whole_seconds * rate].reshape(-1, rate).mean(axis=1)
            quiet = np.flatnonzero(per_second[1:-1] < 10 ** (-65 / 10))
            if quiet.size:
                raise ValueError(f"Interior audio falls below -65 dBFS during second {quiet[0] + 1}")
    return f"{channels}-channel AAC covers {seconds:.3f}s"


def verify(path, silent=False, legacy=False, caption_cut=False, new_chairs=None):
    pictures, windows = {}, []
    if legacy or caption_cut:
        scene = load_scene()
        check_labels(scene)
        references, expected_frames = ({}, None) if legacy else caption_references(scene)
    else:
        if new_chairs is None:
            from film_explainer import ORIGINAL_SECONDS

            with av.open(str(path)) as movie:
                video, = movie.streams.video
                new_chairs = video.frames > ORIGINAL_SECONDS * FPS
        references, pictures, windows, expected_frames = explainer_references(new_chairs)
    frames, changes, comparisons = check_picture(path, references, expected_frames, silent, pictures, windows)
    seconds = frames / FPS
    audio = "no audio streams" if silent else check_audio(path, seconds, legacy)
    captions = "legacy edit" if legacy else f"{len(references)} burned-in captions matched"
    drawings = f"{len(pictures)} decoded diagrams matched the edit" if pictures else "four SVG measurements matched"
    print(f"PASS {frames} frames, {seconds:.3f}s, {captions}, {changes}/{comparisons} changing "
          f"drawing samples, {audio}, {drawings}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--file", type=Path, default=ROOT / "家具摆放检查.mp4")
    cli.add_argument("--silent", action="store_true", help="Require a video with zero audio streams")
    cli.add_argument("--legacy", action="store_true", help="Check an older edit with its own caption timing")
    cli.add_argument("--caption-cut", action="store_true", help="Check the earlier 48-second caption cut")
    cli.add_argument("--new-chairs", action="store_true", default=None,
                     help="Require the new-chair blind-test ending (default: auto-detect the 108s/132s edit)")
    args = cli.parse_args()
    if args.new_chairs and (args.legacy or args.caption_cut):
        cli.error("--new-chairs applies to the explainer edit")
    verify(args.file, args.silent, args.legacy, args.caption_cut, args.new_chairs)
