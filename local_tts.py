"""
LocalTTS — 用 GPT-SoVITS v2Pro 做本地声音克隆 TTS

依赖: 模型文件已下载到 D:\zero_track\Reset\GPT-SoVITS\GPT_SoVITS\pretrained_models\

用法:
  from local_tts import LocalTTS
  tts = LocalTTS()
  dur = tts.synthesize("文字内容", "output.wav")
"""

import os
import sys
import soundfile as sf
import torch
from pathlib import Path

# ── 路径配置 ──
PROJECT_DIR = Path("D:/zero_track/Reset/GPT-SoVITS")
GPT_DIR = PROJECT_DIR / "GPT_SoVITS"
PRETRAINED = GPT_DIR / "pretrained_models"

# 模型文件路径
GPT_MODEL = str(PRETRAINED / "s1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt")
SOVITS_MODEL = str(PRETRAINED / "v2Pro" / "s2Gv2Pro.pth")

# 参考音频分段目录（每句一个独立片段，内容不重叠）
REF_SEGMENTS_DIR = "D:/zero_track/Reset/output/ref_segments"


class LocalTTS:
    """本地 GPT-SoVITS TTS 引擎

    每句话使用对应的参考音频片段，避免内容重叠导致的串词。
    """

    def __init__(
        self,
        gpt_path: str = GPT_MODEL,
        sovits_path: str = SOVITS_MODEL,
        ref_segments_dir: str = REF_SEGMENTS_DIR,
        temperature: float = 0.8,
        top_p: float = 0.9,
    ):
        self.gpt_path = gpt_path
        self.sovits_path = sovits_path
        self.ref_segments_dir = ref_segments_dir
        self.temperature = temperature
        self.top_p = top_p
        self._loaded = False

    def _lazy_load(self):
        """延迟加载（首次合成时加载模型，约 5-10 秒）"""
        if self._loaded:
            return

        # 必须切到 GPT-SoVITS 目录（项目硬编码了相对路径）
        os.chdir(str(PROJECT_DIR))
        for p in [str(PROJECT_DIR), str(GPT_DIR)]:
            if p not in sys.path:
                sys.path.insert(0, p)

        # 去除 HF 镜像设置（用代理直连）
        os.environ.pop("HF_ENDPOINT", None)

        # 修补 torchaudio.load（torchcodec 兼容问题）
        import torchaudio as _ta

        def _patched_load(path, **kwargs):
            audio, sr = sf.read(path)
            audio_t = torch.from_numpy(audio).float()
            if audio_t.ndim == 1:
                audio_t = audio_t.unsqueeze(0)
            else:
                audio_t = audio_t.T
            return audio_t, sr

        _ta.load = _patched_load

        # 加载模型
        from tools.i18n.i18n import I18nAuto
        from GPT_SoVITS.inference_webui import (
            change_gpt_weights,
            change_sovits_weights,
        )

        self._i18n = I18nAuto()
        print("  🎤 加载 GPT 模型...")
        change_gpt_weights(gpt_path=self.gpt_path)
        print("  🎤 加载 SoVITS 模型...")
        change_sovits_weights(sovits_path=self.sovits_path)

        self._loaded = True

    def synthesize(self, text: str, output_path: str | Path, index: int = -1) -> float:
        """
        合成语音，自动去除首尾静音

        Args:
            text: 要合成的文字
            output_path: 输出 wav 路径
            index: 字幕序号（-1 表示不分段，用全局参考音频）

        Returns:
            float: 音频时长（秒）
        """
        self._lazy_load()

        from GPT_SoVITS.inference_webui import get_tts_wav
        import numpy as np

        # 每句话用对应的参考片段，内容完全匹配，不串词
        if index >= 0:
            ref_audio = Path(self.ref_segments_dir) / f"seg_{index}.wav"
            ref_text = text  # 参考文字 = 目标文字，完全一致
        else:
            ref_audio = self.ref_audio
            ref_text = self.ref_text

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        for sr_out, audio in get_tts_wav(
            ref_wav_path=str(ref_audio),
            prompt_text=ref_text,
            prompt_language=self._i18n("中文"),
            text=text,
            text_language=self._i18n("中文"),
            top_p=self.top_p,
            temperature=self.temperature,
        ):
            # 去除首尾静音
            threshold = np.max(np.abs(audio)) * 0.01
            mask = np.abs(audio) > threshold
            if mask.any():
                first = np.argmax(mask)
                last = len(mask) - np.argmax(mask[::-1]) - 1
                audio = audio[first:last+1]
            # 句末加 0.4 秒停顿
            pause = np.zeros(int(0.4 * sr_out), dtype=audio.dtype)
            audio = np.concatenate([audio, pause])
            sf.write(str(output_path), audio, sr_out)
            duration = len(audio) / sr_out
            return duration

        return 0.0

    def close(self):
        """释放资源"""
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._loaded = False
