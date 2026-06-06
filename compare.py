"""
对比分析：原视频 vs 生成视频
运行:  python compare.py
输出:  客观指标对比 + 问题诊断
"""

import subprocess
import json
import numpy as np
from pathlib import Path

REF_VIDEO = Path("D:/zero_track/Reset/input/edb4add8bf15f29790d92e20a91137dd.mp4")
GEN_VIDEO = Path("D:/zero_track/Reset/video_maker/output/output.mp4")
TEMP_DIR = Path("D:/zero_track/Reset/video_maker/output")
FFMPEG = "D:/application/ffmpeg/bin/ffmpeg.exe"
FFPROBE = "D:/application/ffmpeg/bin/ffprobe.exe"

SR = 24000  # 分析采样率


def ffprobe_info(path: str) -> dict:
    r = subprocess.run([FFPROBE, "-v", "quiet", "-print_format", "json",
                        "-show_format", "-show_streams", path],
                       capture_output=True, text=True)
    return json.loads(r.stdout)


def extract_audio(video_path: str, out_path: str):
    subprocess.run([FFMPEG, "-y", "-i", video_path, "-vn",
                    "-acodec", "pcm_s16le", "-ar", str(SR), "-ac", "1",
                    out_path], capture_output=True)


def load_audio(wav_path: str) -> tuple:
    import soundfile as sf
    return sf.read(wav_path)


def analyze_silence_gaps(audio, sr, threshold=0.015, min_gap=0.3):
    """
    检测音频中的静音段落
    返回 [(start_s, end_s, duration_s), ...]
    """
    mask = np.abs(audio) > threshold
    gaps = []
    in_silence = False
    silence_start = 0

    for i in range(len(mask)):
        if not mask[i] and not in_silence:
            in_silence = True
            silence_start = i
        elif mask[i] and in_silence:
            in_silence = False
            gap_dur = (i - silence_start) / sr
            if gap_dur >= min_gap:
                gaps.append((silence_start / sr, i / sr, gap_dur))

    return gaps


def analyze_audio_levels(audio, sr):
    """按秒分析音量"""
    levels = []
    for sec in range(int(len(audio) / sr)):
        seg = audio[sec * sr:(sec + 1) * sr]
        if len(seg) == 0:
            continue
        rms = np.sqrt(np.mean(seg ** 2))
        levels.append(rms)
    return levels


def analyze_spectral_content(audio, sr):
    """分析频谱特征"""
    from scipy import signal
    freqs, times, Sxx = signal.spectrogram(audio, sr, nperseg=1024)
    # 计算各频段能量
    total_energy = np.sum(Sxx)
    # 低频 (0-500Hz)
    low_mask = freqs < 500
    low_energy = np.sum(Sxx[low_mask]) / total_energy if total_energy > 0 else 0
    # 中频 (500-4000Hz) — 人声主要频段
    mid_mask = (freqs >= 500) & (freqs < 4000)
    mid_energy = np.sum(Sxx[mid_mask]) / total_energy if total_energy > 0 else 0
    # 高频 (4000Hz+)
    high_mask = freqs >= 4000
    high_energy = np.sum(Sxx[high_mask]) / total_energy if total_energy > 0 else 0
    return {"low": low_energy, "mid": mid_energy, "high": high_energy}


def main():
    print("=" * 60)
    print("🎬 原视频 vs 生成视频 对比分析")
    print("=" * 60)

    if not REF_VIDEO.exists():
        print(f"❌ 原视频不存在: {REF_VIDEO}")
        return
    if not GEN_VIDEO.exists():
        print(f"❌ 生成视频不存在: {GEN_VIDEO}")
        return

    # ── 1. 基本信息 ──
    ref_info = ffprobe_info(str(REF_VIDEO))
    gen_info = ffprobe_info(str(GEN_VIDEO))

    ref_dur = float(ref_info["format"]["duration"])
    gen_dur = float(gen_info["format"]["duration"])
    ref_size = int(ref_info["format"]["size"]) / 1024
    gen_size = int(gen_info["format"]["size"]) / 1024

    print(f"\n📊 基本信息")
    print(f"  {'':20s} {'原视频':>12s} {'生成视频':>12s}")
    print(f"  {'时长':20s} {ref_dur:>7.1f}s {'':4s} {gen_dur:>7.1f}s")
    print(f"  {'大小':20s} {ref_size:>7.0f}KB {'':4s} {gen_size:>7.0f}KB")

    # ── 2. 提取音频并对比 ──
    ref_wav = str(TEMP_DIR / "_cmp_ref.wav")
    gen_wav = str(TEMP_DIR / "_cmp_gen.wav")
    TEMP_DIR.mkdir(exist_ok=True)

    print("\n🎵 提取音频...")
    extract_audio(str(REF_VIDEO), ref_wav)
    extract_audio(str(GEN_VIDEO), gen_wav)

    ref_audio, ref_sr = load_audio(ref_wav)
    gen_audio, gen_sr = load_audio(gen_wav)
    print(f"  原视频音频: {ref_sr}Hz, {len(ref_audio)/ref_sr:.1f}s")
    print(f"  生成视频音频: {gen_sr}Hz, {len(gen_audio)/gen_sr:.1f}s")

    # ── 3. 音量对比 ──
    ref_rms = np.sqrt(np.mean(ref_audio ** 2))
    gen_rms = np.sqrt(np.mean(gen_audio ** 2))
    ref_peak = np.max(np.abs(ref_audio))
    gen_peak = np.max(np.abs(gen_audio))

    print(f"\n🔊 音量对比")
    print(f"  {'':20s} {'原视频':>12s} {'生成视频':>12s}")
    print(f"  {'RMS':20s} {ref_rms:>7.3f} {'':4s} {gen_rms:>7.3f}")
    print(f"  {'RMS(dB)':20s} {20*np.log10(ref_rms+1e-10):>7.1f}dB {'':4s} {20*np.log10(gen_rms+1e-10):>7.1f}dB")
    print(f"  {'峰值':20s} {ref_peak:>7.3f} {'':4s} {gen_peak:>7.3f}")

    # ── 4. 静音/节奏分析 ──
    ref_gaps = analyze_silence_gaps(ref_audio, SR)
    gen_gaps = analyze_silence_gaps(gen_audio, SR)

    print(f"\n⏸️  停顿/节奏分析（大于 0.3s 的静音段落）")
    print(f"  原视频: {len(ref_gaps)} 处停顿")
    for s, e, d in ref_gaps[:8]:
        print(f"    {s:5.1f}s - {e:5.1f}s → {d:.1f}s 停顿")
    print(f"  生成视频: {len(gen_gaps)} 处停顿")
    for s, e, d in gen_gaps[:8]:
        print(f"    {s:5.1f}s - {e:5.1f}s → {d:.1f}s 停顿")

    # ── 5. 频谱分析（区分人声/音乐特征） ──
    ref_spec = analyze_spectral_content(ref_audio, SR)
    gen_spec = analyze_spectral_content(gen_audio, SR)

    print(f"\n🎛️  频谱分布（人声主要集中在 500-4000Hz）")
    print(f"  {'频段':20s} {'原视频':>12s} {'生成视频':>12s} {'说明':>20s}")
    print(f"  {'低频 <500Hz':20s} {ref_spec['low']*100:>7.1f}% {'':4s} {gen_spec['low']*100:>7.1f}% {'':>20s}")
    print(f"  {'中频 500-4kHz':20s} {ref_spec['mid']*100:>7.1f}% {'':4s} {gen_spec['mid']*100:>7.1f}% {'人声/配音':>20s}")
    print(f"  {'高频 >4kHz':20s} {ref_spec['high']*100:>7.1f}% {'':4s} {gen_spec['high']*100:>7.1f}% {'':>20s}")

    # ── 6. 响度动态范围（语音的自然感） ──
    ref_levels = analyze_audio_levels(ref_audio, SR)
    gen_levels = analyze_audio_levels(gen_audio, SR)

    ref_dynamic = np.std(ref_levels) / (np.mean(ref_levels) + 1e-10)
    gen_dynamic = np.std(gen_levels) / (np.mean(gen_levels) + 1e-10)

    print(f"\n📈 动态范围（越高越有起伏感）")
    print(f"  {'':20s} {'原视频':>12s} {'生成视频':>12s}")
    print(f"  {'动态系数':20s} {ref_dynamic:>7.3f} {'':4s} {gen_dynamic:>7.3f}")
    print(f"  {'音量波动':20s} {np.std(ref_levels):>7.4f} {'':4s} {np.std(gen_levels):>7.4f}")

    # ── 7. 问题诊断 ──
    print(f"\n🔍 问题诊断")
    issues = []

    # 节奏问题
    if len(gen_gaps) < len(ref_gaps):
        issues.append(f"⚠️  节奏过紧：原视频有 {len(ref_gaps)} 处自然停顿，生成视频只有 {len(gen_gaps)} 处")
    if len(gen_gaps) == 0:
        issues.append("❌ 严重：生成视频完全没有停顿，原视频有明显的节奏分段")

    # 中频能量（人声特征）
    mid_diff = abs(gen_spec['mid'] - ref_spec['mid'])
    if mid_diff > 0.05:
        issues.append(f"⚠️  人声频段能量差异 {mid_diff*100:.0f}%（原 {ref_spec['mid']*100:.0f}% vs 生成 {gen_spec['mid']*100:.0f}%）")

    # 低频（BGM 特征）
    low_diff = abs(gen_spec['low'] - ref_spec['low'])
    if low_diff > 0.05:
        issues.append(f"⚠️  低频差异 {low_diff*100:.0f}%（BGM 分离可能不完整）")

    # 动态范围
    if gen_dynamic < ref_dynamic * 0.5:
        issues.append(f"⚠️  动态范围偏低 ({gen_dynamic:.2f} vs {ref_dynamic:.2f})，声音可能太平")

    for issue in issues:
        print(f"  {issue}")

    print(f"\n{'='*60}")
    print("💡 改进建议")
    print("=" * 60)
    print("""
1. ⏸️  增加句间停顿：在每条 TTS 末尾加 0.3-0.5s 静音
2. 🎵 使用 Demucs 提取的 BGM（htdemucs/no_vocals.wav）替代当前 BGM
3. 🎚️  调整音量曲线：让配音之间有小幅波动，更自然
4. 🔉 BGM 和人声音量平衡优化
""")


if __name__ == "__main__":
    main()
