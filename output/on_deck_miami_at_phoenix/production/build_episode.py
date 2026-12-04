"""Build and render an editable 60 fps On Deck episode in Resolve Studio."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import wave

import numpy as np


ROOT = Path(__file__).resolve().parent
MEDIA = ROOT / "media"
REVIEW = ROOT / "review"
FPS = 60
SR = 48000


def frames(seconds):
    return round(seconds * FPS)


def run_ffmpeg(*args, stdout=None):
    return subprocess.run(
        [os.environ["SBV_FFMPEG"], "-hide_banner", "-loglevel", "error", "-y", *map(str, args)],
        check=True, stdout=stdout,
    ).stdout


def decode(path):
    raw = run_ffmpeg("-i", path, "-vn", "-ac", 2, "-ar", SR, "-f", "f32le", "pipe:1",
                     stdout=subprocess.PIPE)
    return np.frombuffer(raw, "<f4").reshape(-1, 2)


def save_wav(path, samples):
    pcm = np.round(np.clip(samples, -1, 0.99999988) * (1 << 23)).astype("<i4")
    packed = pcm.view("u1").reshape(-1, 4)[:, :3].copy()
    with wave.open(str(path), "wb") as dst:
        dst.setparams((2, 3, SR, 0, "NONE", "not compressed"))
        dst.writeframes(packed.tobytes())


def matched_phrase(source, seam, earliest, latest):
    """Match the waveform at an interior phrase repeat before crossfading."""
    stride = 12
    mid = source.mean(1)[::stride].astype("float64")
    rate = SR // stride
    before = round(0.30 * rate)
    span = 2 * before
    template = mid[round(seam * rate) - before:round(seam * rate) + before]
    begin = round(earliest * rate) - before
    search = mid[begin:round(latest * rate) + before]
    fft_size = 1 << (len(search) + span - 1).bit_length()
    numerator = np.fft.irfft(
        np.fft.rfft(search, fft_size) * np.conjugate(np.fft.rfft(template, fft_size)), fft_size
    )[:len(search) - span + 1]
    energy = np.r_[0, np.cumsum(search * search)]
    scores = numerator / np.sqrt((energy[span:] - energy[:-span]) * np.dot(template, template))
    offset = int(scores.argmax())
    return (begin + offset + before) / rate, float(scores[offset])


def stage_audio_and_motion(ep):
    seconds = frames(ep["length"]) / FPS
    samples = round(seconds * SR)
    voice = decode(MEDIA / ep["wav"])
    save_wav(MEDIA / "Narration trim -5.1 dB.wav", voice * 10 ** (-5.1 / 20))

    diamond = decode(MEDIA / ep["diamond"])
    intro = 13.85
    source_seam = 71.0
    repeat, score = matched_phrase(diamond, source_seam, 31.0, 43.0)
    # Place the familiar 163.717-second source phrase just before the logo exit.
    t_repeat = source_seam - intro
    source_at_exit = 163.717
    t_last = ep["closing"] - 2.0
    t_last_join = 156.0
    last_source = source_at_exit + t_last_join - t_last
    track = np.zeros((samples, 2), "float32")
    pieces = [(0, t_repeat, intro), (t_repeat, t_last_join, repeat),
              (t_last_join, seconds, last_source)]
    for i, (start, end, source_time) in enumerate(pieces):
        head = 0 if i == 0 else 0.14 if i == 1 else 0.42
        tail = 0 if i == len(pieces) - 1 else 0.14 if i == 0 else 0.42
        begin = round((start - head) * SR)
        finish = min(samples, round((end + tail) * SR))
        src_start = round((source_time - head) * SR)
        data = diamond[src_start:src_start + finish - begin].copy()
        if len(data) != finish - begin:
            raise ValueError("Diamond phrase selection exceeds source length")
        if head:
            fade = round(2 * head * SR)
            data[:fade] *= np.sin(np.linspace(0, math.pi / 2, fade))[:, None]
        if tail:
            fade = round(2 * tail * SR)
            data[-fade:] *= np.cos(np.linspace(0, math.pi / 2, fade))[:, None]
        track[begin:finish] += data
    times = np.arange(samples) / SR
    level = np.interp(times, [0, .35, .92, 3.8, 5.78, 189.3, 191.3, 194.35, 196.1, seconds],
                      [-105, -85, -16.5, -16.5, -24.5, -24.5, -17.3, -17.3, -91, -105])
    track *= (10 ** (level / 20))[:, None]
    save_wav(MEDIA / "Diamond edited stereo bed.wav", track)
    (ROOT / "music_edit.json").write_text(json.dumps({
        "source": ep["diamond"], "source_segments_seconds": pieces,
        "first_repeat_waveform_match": round(score, 4),
        "automation": "Quiet black head, crest/title lift, steady dialogue bed, logo lift and fade",
    }, indent=2), encoding="utf-8")

    run_ffmpeg("-i", MEDIA / "SBV Stinger - Blur.mp4", "-an", "-vf",
               "trim=end=1.18,fps=60,tpad=stop_mode=clone:stop_duration=4", "-c:v", "libx264",
               "-crf", "14", "-preset", "fast", "-pix_fmt", "yuv420p",
               "-color_primaries", "bt709", "-colorspace", "bt709", "-color_trc", "bt709",
               MEDIA / "SBV stinger 60p hold.mp4")


def resolve_api():
    os.environ.setdefault("RESOLVE_SCRIPT_LIB",
                          r"C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll")
    sys.path.insert(0, r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting\Modules")
    import DaVinciResolveScript
    resolve = DaVinciResolveScript.scriptapp("Resolve")
    if not resolve:
        raise RuntimeError("Start Resolve Studio with scripting enabled before building")
    return resolve


class Edit:
    def __init__(self, project, timeline):
        self.pool = project.GetMediaPool()
        self.timeline = timeline
        self.start = timeline.GetStartFrame()
        self.text_renders = []
        self.imported = {
            Path(clip.GetClipProperty("File Path")).name: clip
            for clip in self.pool.GetRootFolder().GetClipList()
            if clip.GetClipProperty("File Path")
        }

    def source(self, name):
        if name not in self.imported:
            items = self.pool.ImportMedia([str(MEDIA / name)])
            if not items:
                raise RuntimeError(f"Resolve could not import {name}")
            self.imported[name] = items[0]
        return self.imported[name]

    def clip(self, name, start, end, track, kind=1, offset=0):
        length = frames(end) - frames(start)
        if length <= 0:
            raise ValueError((name, start, end))
        items = self.pool.AppendToTimeline([{
            "mediaPoolItem": self.source(name), "startFrame": frames(offset),
            "endFrame": frames(offset) + length, "mediaType": kind,
            "trackIndex": track, "recordFrame": self.start + frames(start),
        }])
        if not items:
            raise RuntimeError(f"Could not append {name} to track {track}")
        item = items[0]
        if name.endswith(".png") and item.GetDuration() != length:
            if not item.SetEnd(self.start + frames(end), False, False):
                raise RuntimeError(f"Resolve could not trim or extend {name}")
        if item.GetStart() != self.start + frames(start) or abs(item.GetDuration() - length) > int(kind == 2):
            raise RuntimeError(f"Resolve placed {name} at {item.GetStart()} for {item.GetDuration()} frames, requested {start} for {length}")
        return item

    def graphics(self, name, start, end, track, labels=(), fade_in=0, fade_out=0):
        item = self.clip(name, start, end, track)
        if fade_in or fade_out:
            if not item.SetFades({"FadeIn": frames(fade_in), "FadeOut": frames(fade_out)}):
                raise RuntimeError(f"Could not set native fades on {name}")
        if not labels:
            return item
        serial = json.dumps(labels, ensure_ascii=False)
        digest = hashlib.sha256(serial.encode()).hexdigest()[:10]
        title_file = f"Type {digest}.png"
        self.text_renders.append((title_file, start, end, labels))
        comp = item.AddFusionComp()
        if not comp:
            raise RuntimeError(f"Fusion composition unavailable for {name}")
        comp.Lock()
        try:
            media_out = comp.FindTool("MediaOut1")
            output = comp.FindTool("MediaIn1").Output
            for text, y, size, gold in labels:
                title = comp.AddTool("TextPlus")
                title.StyledText = text
                title.Font = "Arial"
                title.Style = "Bold"
                title.Size = size
                title.SetInput("Center", {1: .5, 2: y})
                title.Red1, title.Green1, title.Blue1 = (0.92, 0.76, 0.47) if gold else (0.98, 0.96, 0.91)
                merge = comp.AddTool("Merge")
                merge.Background = output
                merge.Foreground = title.Output
                # Keep editable Text+ alternatives alongside independently
                # rendered glyphs. Enable the blends when swapping off that track.
                merge.Blend = 0
                output = merge.Output
            media_out.Input = output
        finally:
            comp.Unlock()
        return item

    def stage_type(self):
        jobs = {name: {"file": str(MEDIA / name), "labels": labels}
                for name, _, _, labels in self.text_renders}
        jobfile = ROOT / "type_render_jobs.json"
        jobfile.write_text(json.dumps(list(jobs.values()), ensure_ascii=False), encoding="utf-8")
        subprocess.run(["powershell.exe", "-NoProfile", "-File", str(ROOT / "paint_titles.ps1"),
                        "-JobFile", str(jobfile)], check=True)
        previous_end = 0
        for name, start, end, _ in sorted(self.text_renders, key=lambda entry: entry[1]):
            if frames(start) < frames(previous_end):
                raise RuntimeError(f"Typeset regions overlap at {start}: {name}")
            self.clip(name, start, end, 7)
            previous_end = end

    def footer(self, start, end, head, sub, large=False):
        item = self.graphics(
            "Replay recap footer.png" if large else "Editorial footer.png",
            start, end, 5, [(head, .185 if large else .163, .041, False),
                            (sub, .132 if large else .125, .022, True)],
        )
        item.AddMarker(0, "Yellow", head, sub, 1)


def build_picture(edit, ep):
    opening, closing, handoff = (ep[k] for k in ("opening", "closing", "handoff"))
    edit.clip("Opaque black.png", 0, opening, 1)
    edit.clip("Opaque black.png", handoff, ep["length"], 1)
    edit.graphics("SBV stinger 60p hold.mp4", .12, opening, 2, fade_out=.45)
    edit.graphics("On Deck Gold Title.png", opening - .1, closing + .22, 3,
                  fade_in=.93, fade_out=.77)
    edit.graphics("SBV stinger 60p hold.mp4", closing, handoff, 2, fade_out=1.08)

    has_replay = (MEDIA / ep["replay"]["file"]).is_file()
    has_park = (MEDIA / ep["park"]["file"]).is_file()
    # V4 carries badges and footage, V5 carries captions/stats and card art.
    for start, end, badge in ep["badges"]:
        if has_replay and start < ep["replay"]["end"] and end > ep["replay"]["start"]:
            if start < ep["replay"]["start"]:
                end = ep["replay"]["start"]
            else:
                start = ep["replay"]["end"]
        if start >= end:
            continue
        if has_park and start == ep["park"]["start"]:
            start = ep["park"]["end"]
        edit.graphics(badge, start, end, 4, fade_in=min(.22, (end - start) / 4))
    for start, end, name, team, stat in ep["cards"]:
        if has_replay and name == "Dwayne Postell":
            start, end = ep["replay"]["end"], 45.4
            stat = "WINNING RUN  /  MIAMI 6–5  /  AUG. 30"
        if has_replay and start < ep["replay"]["start"] < end:
            end = ep["replay"]["start"]
        labels = [(team, .894, .030, True), (name, .189, .045, False),
                  (stat, .126, .023, True)]
        card = edit.graphics(f"{name} portrait card.png", start, end, 5, labels)
        card.AddMarker(0, "Blue", name, stat, 1)
    for start, end, a, b in ep["details"]:
        if has_park and ep["park"]["start"] < start < ep["park"]["end"]:
            continue
        edit.footer(start, end, a, b)

    if has_park:
        park = ep["park"]
        edit.clip(park["file"], park["start"], park["end"], 4)
        edit.footer(park["start"], park["end"], park["name"], "PHOENIX  /  OOTP BALLPARK VIEW")
    replay = ep["replay"]
    if has_replay:
        edit.clip(replay["file"], replay["start"], replay["end"], 4)
        edit.graphics("Native insert footer.png", replay["start"], replay["contact"], 5,
                      [("PAT WATTERS  /  1–2  /  TWO OUTS", .098, .034, False),
                       ("NATIVE OOTP HIGHLIGHT  /  HURRICANES PARK  /  AUG. 30", .06, .021, True)])
        edit.graphics("Native insert footer.png", replay["contact"], replay["end"], 5,
                      [("WATTERS SINGLES TO LEFT", .098, .034, False),
                       ("NATIVE OOTP HIGHLIGHT  /  HURRICANES PARK  /  AUG. 30", .06, .021, True)])
    else:
        edit.footer(39.51, 41.12, "WATTERS SINGLES TO LEFT", "PLAY-BY-PLAY RECAP  /  AUGUST 30", True)
    return has_replay, has_park


def add_caption_markers(timeline, srt):
    def parse(stamp):
        h, m, s = stamp.replace(",", ".").split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    for cue in srt.read_text(encoding="utf-8-sig").strip().split("\n\n"):
        number, stamps, *body = cue.splitlines()
        start, end = map(parse, stamps.split(" --> "))
        text = " ".join(body)
        timeline.AddMarker(frames(start), "Cyan", f"Voice {number}", text,
                           frames(end) - frames(start))


def render(project, version):
    assert project.SetCurrentRenderMode(1)  # Single clip
    assert project.SetCurrentRenderFormatAndCodec("mp4", "H264_NVIDIA")
    assert project.SetRenderSettings({
        "SelectAllFrames": True, "TargetDir": str(REVIEW),
        "CustomName": f"On Deck - Miami at Phoenix - Review {version}", "ExportVideo": True,
        "ExportAudio": True, "FormatWidth": 1920, "FormatHeight": 1080, "FrameRate": 60.0,
        "EncodingProfile": "Main", "AudioSampleRate": 48000,
        "ColorSpaceTag": "Rec.709", "GammaTag": "Rec.709", "NetworkOptimization": True,
    })
    job = project.AddRenderJob()
    if not job or not project.StartRendering(job):
        raise RuntimeError(f"Could not start render job {job!r}")
    print(f"Render started: {job}", flush=True)
    last = None
    while project.IsRenderingInProgress():
        status = project.GetRenderJobStatus(job)
        percent = status.get("CompletionPercentage")
        if percent != last and (last is None or percent is None or percent >= last + 10):
            print(status, flush=True)
            last = percent
        time.sleep(2)
    status = project.GetRenderJobStatus(job)
    print(status, flush=True)
    if status.get("JobStatus") not in ("Complete", "Completed"):
        raise RuntimeError(f"Render failed or incomplete: {status}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=Path, default=ROOT / "episode.json")
    parser.add_argument("--version", default="01")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    ep = json.loads(args.episode.read_text(encoding="utf-8"))
    if not args.render_only:
        stage_audio_and_motion(ep)
    if args.prepare_only:
        return
    resolve = resolve_api()
    manager = resolve.GetProjectManager()
    project = manager.GetCurrentProject()
    if not project or project.GetName() != ep["project"]:
        project = manager.LoadProject(ep["project"]) or manager.CreateProject(ep["project"])
    if not project:
        raise RuntimeError("Could not open the named episode project")
    if args.render_only:
        resolve.OpenPage("deliver")
        render(project, args.version)
        return
    if project.GetTimelineCount():
        raise RuntimeError("Named project already has a timeline. Preserve it and use a new project name to rebuild.")
    for key, value in {
        "timelineResolutionWidth": "1920", "timelineResolutionHeight": "1080",
        "timelineFrameRate": "60", "timelinePlaybackFrameRate": "60",
        "colorSpaceTimeline": "Rec.709 Gamma 2.4",
    }.items():
        if not project.SetSetting(key, value):
            raise RuntimeError(f"Could not set {key}")

    resolve.OpenPage("edit")
    pool = project.GetMediaPool()
    timeline = pool.CreateEmptyTimeline(ep["timeline"])
    assert timeline and project.SetCurrentTimeline(timeline)
    for index, name in enumerate(("Black / handoff", "SBV bumper", "On Deck gold plate",
                                  "Team badges / native inserts", "Portrait cards / stats",
                                  "Optional graphics", "Typeset labels"), 1):
        assert index == 1 or timeline.AddTrack("video")
        assert timeline.SetTrackName("video", index, name)
    assert timeline.AddTrack("audio", "stereo")
    assert timeline.SetTrackName("audio", 1, "Narration")
    assert timeline.SetTrackName("audio", 2, "Diamond • music")
    edit = Edit(project, timeline)
    edit.source(ep["wav"])
    edit.source(ep["diamond"])
    replay, park = build_picture(edit, ep)
    edit.stage_type()
    edit.clip("Narration trim -5.1 dB.wav", 0, ep["length"], 1, kind=2)
    edit.clip("Diamond edited stereo bed.wav", 0, ep["length"], 2, kind=2)
    srt = ROOT.parent / "narration_transcript.srt"
    add_caption_markers(timeline, srt)
    timeline.AddMarker(frames(ep["handoff"]), "Green", "Clean handoff",
                       "On Deck finishes inside the pregame. Downstream feed starts separately.", 1)
    end = timeline.GetEndFrame() - timeline.GetStartFrame()
    if end != frames(ep["length"]):
        raise RuntimeError(f"Timeline should be {frames(ep['length'])} frames, got {end}")
    print(f"Timeline {end} frames. Authentic replay used={replay}; park used={park}.", flush=True)
    assert manager.SaveProject()
    assert manager.ExportProject(ep["project"], str(ROOT / "On Deck - Miami at Phoenix.drp"), False)
    resolve.OpenPage("deliver")
    render(project, args.version)


if __name__ == "__main__":
    main()
