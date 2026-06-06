"""
高速渲染引擎 — 直接用 ffmpeg filter_complex，不走 MoviePy

用法:  python make_fast.py
       python make_fast.py --local-tts
       python make_fast.py --no-tts --no-music
"""

import argparse
import subprocess
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
IMAGE_DIR = PROJECT_DIR / "input" / "images"
SUBTITLES_FILE = PROJECT_DIR / "input" / "subtitles.txt"
MUSIC_DIR = PROJECT_DIR / "input" / "music"
TTS_CACHE_DIR = PROJECT_DIR / ".tts_cache"

W, H = 1160, 2112
FPS = 30
FONT = "C:/Windows/Fonts/msyh.ttc"

# Gyan 版 ffmpeg（支持 NVENC）
FFMPEG_BIN = "D:/application/ffmpeg/bin/ffmpeg.exe"


def load_images(image_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted(
        [f for f in image_dir.iterdir() if f.suffix.lower() in exts],
        key=lambda f: f.stem,
    )
    if not files:
        print(f"⚠️  在 {image_dir} 中没找到图片")
        sys.exit(1)
    return files


def load_subtitles(sub_path: Path, image_count: int) -> list[str]:
    if not sub_path.exists():
        return [""] * image_count
    lines = sub_path.read_text(encoding="utf-8").strip().splitlines()
    lines = [l.strip() for l in lines if l.strip()]
    if len(lines) < image_count:
        lines += [""] * (image_count - len(lines))
    return lines[:image_count]


def build_filter(
    image_paths: list[Path],
    subtitles: list[str],
    durations: list[float],
    fade: float = 0.4,
) -> str:
    """
    构建 ffmpeg filter_complex 字符串

    流程：每个图片先缩放裁剪 → 加字幕drawtext → xfade串联
    durations = 每张图显示时长（可变）
    """
    n = len(image_paths)
    filters = []
    for i, (img, sub) in enumerate(zip(image_paths, subtitles)):
        label = f"v{i}"
        scale_filter = (
            f"[{i}:v]scale={W}:{H}:force_original_aspect_ratio=1,"
            f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black,"
            f"format=yuv420p,setsar=1,setpts=PTS"
        )
        if sub.strip():
            escaped_font = FONT.replace(":", "\\:")
            esc_text = sub.replace("'", "'\\\\''").replace(":", "\\:").replace(",", "\\,")
            drawtext = (
                f"drawtext=fontfile='{escaped_font}'"
                f":text='{esc_text}'"
                f":fontsize=48:fontcolor=white:borderw=1.5:bordercolor=black"
                f":x=(w-text_w)/2:y=h-280"
                f":box=1:boxcolor=black@0.55:boxborderw=20"
            )
            filters.append(f"{scale_filter},{drawtext}[{label}]")
        else:
            filters.append(f"{scale_filter}[{label}]")

    # xfade 串联，每张图时长不同
    xfade_parts = []
    cumul = 0.0
    for i in range(1, n):
        cumul += durations[i - 1]
        offset = cumul - fade
        prev = f"t{i-2:02d}" if i > 1 else "v0"
        out = "[video]" if i == n - 1 else f"[t{i-1:02d}]"
        xfade_parts.append(
            f"[{prev}][v{i}]xfade=transition=fade:duration={fade}:offset={offset:.2f}{out}"
        )

    return ";".join(filters + xfade_parts)


def build_audio_filter(
    tts_files: list[Path | None],
    bgm_file: Path | None,
    tts_starts: list[float],
    video_count: int = 0,
) -> str:
    """
    构建音频 filter_complex

    音轨叠加思路：
      音轨1 = 所有 TTS 按时间对齐混合
      音轨2 = 背景音乐
      [voice][bgm]amix=inputs=2 → 叠加输出
    """
    parts = []
    tts_labels = []

    # ── 音轨 1：TTS 人声 ──
    for i, (f, start) in enumerate(zip(tts_files, tts_starts)):
        if f is None or not f.exists():
            continue
        label = f"tts{i}"
        delay_ms = int(start * 1000)
        parts.append(
            f"[{video_count + i}:a]adelay={delay_ms}|{delay_ms},volume=8.0[{label}]"
        )
        tts_labels.append(label)

    # ── 音轨 2：背景音乐 ──
    bgm_label = None
    if bgm_file and bgm_file.exists():
        tts_count = len(tts_labels)
        bgm_idx = video_count + tts_count
        bgm_label = "bgm"
        parts.append(f"[{bgm_idx}:a]volume=1.0[{bgm_label}]")

    # ── 叠加两条音轨 ──
    has_voice = len(tts_labels) > 0
    has_bgm = bgm_label is not None

    if has_voice and has_bgm:
        # TTS 先混成一条 voice 音轨
        if len(tts_labels) == 1:
            parts[-1] = parts[-1].replace(f"[{tts_labels[0]}]", "[voice]")
        else:
            tts_in = "".join(f"[{l}]" for l in tts_labels)
            parts.append(f"{tts_in}amix=inputs={len(tts_labels)}:duration=longest:dropout_transition=2[voice]")
        # 叠加 BGM
        parts.append(f"[voice][{bgm_label}]amix=inputs=2:duration=longest:dropout_transition=2[audio]")
    elif has_voice:
        # 只有人声
        if len(tts_labels) == 1:
            parts[-1] = parts[-1].replace(f"[{tts_labels[0]}]", "[audio]")
        else:
            tts_in = "".join(f"[{l}]" for l in tts_labels)
            parts.append(f"{tts_in}amix=inputs={len(tts_labels)}:duration=longest:dropout_transition=2[audio]")
    elif has_bgm:
        parts.append(f"[{bgm_label}]amix=inputs=1:duration=longest[audio]")

    return ";".join(parts)


def get_tts_durations(subtitles: list[str], tts_cache: Path) -> tuple[list[float], list[Path | None]]:
    durs = []
    files = []
    for i, text in enumerate(subtitles):
        wav = tts_cache / f"local_tts_{i}.wav"
        if wav.exists():
            result = subprocess.run(
                ["ffprobe", "-v", "quiet", "-print_format", "json",
                 "-show_entries", "format=duration", str(wav)],
                capture_output=True, text=True,
            )
            data = json.loads(result.stdout)
            dur = float(data["format"]["duration"])
            durs.append(dur)
            files.append(wav)
        else:
            durs.append(0)
            files.append(None)
    return durs, files


def main():
    parser = argparse.ArgumentParser(description="高速视频渲染（ffmpeg 原生）")
    parser.add_argument("--images", default=str(IMAGE_DIR))
    parser.add_argument("--subs", default=str(SUBTITLES_FILE))
    parser.add_argument("--music", default=None)
    parser.add_argument("--no-music", action="store_true")
    parser.add_argument("--local-tts", action="store_true",
                        help="使用本地 GPT-SoVITS 声音克隆配音（全离线）")
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--output", default=str(PROJECT_DIR / "output" / "output.mp4"))
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--fade", type=float, default=0.4)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    images = load_images(Path(args.images))
    subs = load_subtitles(Path(args.subs), len(images))
    n = len(images)

    # ── 配音 ──
    tts_files: list[Path | None] = [None] * n
    tts_durs = [0.0] * n
    if args.local_tts:
        print("\n🎤 使用本地 GPT-SoVITS 配音...")
        from local_tts import LocalTTS
        tts = LocalTTS()
        for i, text in enumerate(subs):
            if not text.strip():
                continue
            wav_path = TTS_CACHE_DIR / f"local_tts_{i}.wav"
            TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            dur = tts.synthesize(text, wav_path, index=i)
            tts_durs[i] = dur
            tts_files[i] = wav_path
            print(f"   🎤 [{i+1}] 「{text}」 → {dur:.1f}s")

    # ── 按配音实际时长决定每张图的显示时长 ──
    if args.local_tts:
        image_durs = [max(d, 1.5) for d in tts_durs]
        args.duration = sum(image_durs)
    else:
        image_durs = [args.duration / n] * n

    tts_starts = []
    cur = 0.0
    for d in image_durs:
        tts_starts.append(cur)
        cur += d

    print(f"\n📋 {n} 张图, 每张 {[f'{d:.1f}s' for d in image_durs]}, 共 {args.duration:.0f}s")

    # ── 背景音乐（优先 Demucs 分离版） ──
    bgm = None
    if not args.no_music:
        if args.music:
            bgm = Path(args.music)
        else:
            demucs_bgm = MUSIC_DIR / "background_demucs.wav"
            if demucs_bgm.exists():
                bgm = demucs_bgm
            else:
                bgm_list = list(MUSIC_DIR.glob("*.mp3")) + list(MUSIC_DIR.glob("*.wav"))
                if bgm_list:
                    bgm = bgm_list[0]
        if bgm and not bgm.exists():
            bgm = None

    if args.preview:
        print("\n📋 预览 ──────────────────────────────────")
        for i, (img, sub) in enumerate(zip(images, subs)):
            td = tts_durs[i] if args.local_tts else "?"
            print(f"   [{i+1}] {img.name}  {td}s → 「{sub}」")
        if bgm:
            print(f"   背景音乐: {bgm.name}")
        print("──────────────────────────────────────")
        return

    # ═══════════════════════════════════════════════
    # 构建 ffmpeg 命令
    # ═══════════════════════════════════════════════
    ffmpeg_cmd = [FFMPEG_BIN, "-y"]

    # 输入文件：图片
    for i, img in enumerate(images):
        dur = image_durs[i] + args.fade * 2
        ffmpeg_cmd += ["-loop", "1", "-framerate", str(FPS), "-t", f"{dur:.1f}", "-i", str(img)]

    # 输入文件：TTS 音频
    if args.local_tts:
        for f in tts_files:
            if f:
                ffmpeg_cmd += ["-i", str(f)]

    # 输入文件：背景音乐
    if bgm:
        ffmpeg_cmd += ["-i", str(bgm)]

    # ── filter ──
    video_filter = build_filter(images, subs, image_durs, args.fade)
    audio_filter = build_audio_filter(
        tts_files if args.local_tts else [],
        bgm,
        tts_starts,
        video_count=n,
    )

    if video_filter and audio_filter:
        full_filter = video_filter + ";" + audio_filter
        ffmpeg_cmd += ["-filter_complex", full_filter, "-map", "[video]", "-map", "[audio]"]
    elif video_filter:
        ffmpeg_cmd += ["-filter_complex", video_filter, "-map", "[video]"]
    else:
        ffmpeg_cmd += ["-filter_complex", audio_filter, "-map", "[audio]"]

    ffmpeg_cmd += [
        "-c:v", "h264_nvenc", "-preset", "p7", "-b:v", "8M",
        "-c:a", "aac", "-b:a", "128k",
        "-r", str(FPS),
        str(args.output),
    ]

    print(f"\n🎬 渲染中 ({n} 张图, {args.duration:.0f}s)...")
    print(f"   编码: h264_nvenc (GPU)")

    result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"❌ 渲染失败:")
        err_lines = [l for l in result.stderr.splitlines() if 'Error' in l or 'Invalid' in l]
        for l in err_lines:
            print(f"  {l}")
        if not err_lines:
            print(result.stderr[-500:])
        sys.exit(1)

    out_path = Path(args.output)
    print(f"\n✅ 完成！{out_path}")
    print(f"   大小: {out_path.stat().st_size / 1024:.0f}KB")


if __name__ == "__main__":
    main()
