"""
准备声音克隆的参考音频

两种模式:
  --mode segment   参考音频包含和字幕相同的内容（如克隆当前视频的声音）
                   自动按字幕切分，每句话独立参考片段，避免串词

  --mode whole     参考音频是跟字幕不重叠的独立录音（如读新闻/古诗）
                   整段使用，不做切分

用法:
  # 模式1：从原视频提取的人声切分（当前场景）
  python prepare_voice.py cloned_voice.wav subtitles.txt -o voices/my_voice --mode segment

  # 模式2：用一段独立的录音
  python prepare_voice.py reading.wav subtitles.txt -o voices/new_voice --mode whole
  python prepare_voice.py reading.wav subtitles.txt -o voices/new_voice --mode whole --ref-text "这是参考音频的文字内容"
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def mode_whole(audio_path: Path, output_dir: Path, ref_text: str | None):
    """整段音频直接作为参考"""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 复制音频
    ext = audio_path.suffix or ".wav"
    dst = output_dir / f"ref{ext}"
    shutil.copy2(str(audio_path), str(dst))
    print(f"   📁 ref{ext}  整段参考音频")

    # 保存参考文字
    if ref_text:
        info_path = output_dir / "info.txt"
        info_path.write_text(ref_text, encoding="utf-8")
        print(f"   📄 info.txt  参考文字已保存")

    print(f"\n✅ 完成！使用方式：")
    print(f'   tts = LocalTTS(ref_audio=r"{dst}", ref_text="...")')


def similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    common = sum(1 for c in a if c in b)
    return common / max(len(a), len(b))


def mode_segment(audio_path: Path, subtitles: list[str], output_dir: Path,
                 min_duration: float = 3.0, lang: str = "zh"):
    """按字幕切分音频"""
    import whisper

    output_dir.mkdir(parents=True, exist_ok=True)

    # Whisper 识别
    print(f"🎤 识别音频: {audio_path.name}")
    model = whisper.load_model("tiny")
    result = model.transcribe(str(audio_path), language=lang, word_timestamps=True)
    segments = result.get("segments", [])
    print(f"   识别到 {len(segments)} 个片段")

    # 逐句匹配（支持合并）
    matched = []
    sub_idx = 0
    i = 0
    while i < len(segments) and sub_idx < len(subtitles):
        seg_clean = segments[i]["text"].strip().replace(" ","").replace("，","").replace(",","").replace("。","")
        target = subtitles[sub_idx].strip().replace(" ","").replace("，","").replace(",","").replace("。","")

        sim = similarity(seg_clean, target)
        if sim >= 0.4:
            matched.append((segments[i]["start"], segments[i]["end"], subtitles[sub_idx]))
            print(f"   ✅ 匹配({sim:.0%}): 「{subtitles[sub_idx]}」")
            sub_idx += 1; i += 1
            continue

        if i + 1 < len(segments):
            merged = seg_clean + segments[i+1]["text"].strip().replace(" ","").replace("，","").replace(",","").replace("。","")
            if similarity(merged, target) >= 0.4:
                matched.append((segments[i]["start"], segments[i+1]["end"], subtitles[sub_idx]))
                print(f"   ✅ 合并匹配: 「{subtitles[sub_idx]}」")
                sub_idx += 1; i += 2
                continue
        i += 1

    if len(matched) < len(subtitles):
        print(f"⚠️  只匹配到 {len(matched)}/{len(subtitles)} 段")

    # 切分
    audio, sr = sf.read(str(audio_path))
    for idx, (start, end, text) in enumerate(matched):
        s = int(start * sr)
        e = int(end * sr)
        clip = audio[s:e]
        dur = len(clip) / sr
        if dur < min_duration:
            target_n = int(min_duration * sr)
            if clip.ndim > 1:
                padded = np.zeros((target_n, clip.shape[1]), dtype=clip.dtype)
            else:
                padded = np.zeros(target_n, dtype=clip.dtype)
            pad_front = (target_n - len(clip)) // 2
            padded[pad_front:pad_front + len(clip)] = clip
            clip = padded
        out_path = output_dir / f"seg_{idx}.wav"
        sf.write(str(out_path), clip, sr)
        print(f"   📁 seg_{idx}.wav  {len(clip)/sr:.1f}s")

    info_path = output_dir / "info.txt"
    with open(info_path, "w", encoding="utf-8") as f:
        for idx, (_, _, text) in enumerate(matched):
            f.write(f"seg_{idx}.wav  {text}\n")

    print(f"\n✅ 完成！使用方式：")
    print(f'   tts = LocalTTS(ref_segments_dir=r"{output_dir.resolve()}")')


def main():
    parser = argparse.ArgumentParser(
        description="准备声音克隆参考音频",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("audio", help="参考音频文件")
    parser.add_argument("subtitles", nargs="?", default=None,
                        help="字幕文件（segment 模式必需）")
    parser.add_argument("-o", "--output", default="voices/default",
                        help="输出目录")
    parser.add_argument("--mode", choices=["segment", "whole"], default="segment",
                        help="segment=切分(内容重叠时用), whole=整段(内容独立时用)")
    parser.add_argument("--ref-text", default=None,
                        help="whole 模式的参考文字（可选）")
    parser.add_argument("--min-duration", type=float, default=3.0,
                        help="每段最短时长秒（segment 模式，默认 3.0）")
    parser.add_argument("--lang", default="zh", help="音频语言")
    args = parser.parse_args()

    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"❌ 音频文件不存在: {audio_path}")
        sys.exit(1)

    if args.mode == "segment":
        if not args.subtitles:
            print("❌ segment 模式需要提供字幕文件")
            sys.exit(1)
        sub_path = Path(args.subtitles)
        if not sub_path.exists():
            print(f"❌ 字幕文件不存在: {sub_path}")
            sys.exit(1)
        subtitles = [l.strip() for l in sub_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"📝 字幕: {len(subtitles)} 行")
        mode_segment(audio_path, subtitles, Path(args.output),
                     args.min_duration, args.lang)
    else:
        mode_whole(audio_path, Path(args.output), args.ref_text)


if __name__ == "__main__":
    main()
