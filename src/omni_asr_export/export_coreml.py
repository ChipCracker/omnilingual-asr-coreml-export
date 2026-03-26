#!/usr/bin/env python3
"""
Export Omni-ASR CTC (wav2vec2 300M, fairseq2) to CoreML format.

Usage:
    # Load pre-trained model via model card (auto-downloads checkpoint + tokenizer):
    omni-asr-export \
        --model-card omniASR_CTC_300M \
        --output OmniASR_CTC_300M.mlpackage

    # Load from local checkpoint:
    omni-asr-export \
        --checkpoint /path/to/checkpoint.pt \
        --arch 300m \
        --output OmniASR_CTC_300M.mlpackage \
        --spm-model /path/to/tokenizer.model

    # Validate CoreML vs PyTorch:
    omni-asr-export \
        --model-card omniASR_CTC_300M \
        --output OmniASR_CTC_300M.mlpackage \
        --validate --test-audio /path/to/test.wav

Available model cards (auto-download from dl.fbaipublicfiles.com):
    omniASR_CTC_300M       9812 tokens, v1
    omniASR_CTC_1B         9812 tokens, v1
    omniASR_CTC_3B         9812 tokens, v1
    omniASR_CTC_7B         9812 tokens, v1
    omniASR_CTC_300M_v2   10288 tokens, v2
    omniASR_CTC_1B_v2     10288 tokens, v2
    omniASR_CTC_3B_v2     10288 tokens, v2
    omniASR_CTC_7B_v2     10288 tokens, v2
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# Ensure the omni-asr-ft packages are importable
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[2]
OMNI_ASR_FT = PROJECT_ROOT / "omni-asr-ft"
OMNI_SRC = OMNI_ASR_FT / "omnilingual-asr" / "src"

if OMNI_SRC.exists():
    sys.path.insert(0, str(OMNI_SRC))

# Known pre-trained CTC model cards with download URLs
MODEL_CARDS: dict[str, dict] = {
    "omniASR_CTC_300M": {
        "checkpoint": "https://dl.fbaipublicfiles.com/mms/omniASR-CTC-300M.pt",
        "tokenizer": "https://dl.fbaipublicfiles.com/mms/omniASR_tokenizer.model",
        "arch": "300m",
    },
    "omniASR_CTC_1B": {
        "checkpoint": "https://dl.fbaipublicfiles.com/mms/omniASR-CTC-1B.pt",
        "tokenizer": "https://dl.fbaipublicfiles.com/mms/omniASR_tokenizer.model",
        "arch": "1b",
    },
    "omniASR_CTC_3B": {
        "checkpoint": "https://dl.fbaipublicfiles.com/mms/omniASR-CTC-3B.pt",
        "tokenizer": "https://dl.fbaipublicfiles.com/mms/omniASR_tokenizer.model",
        "arch": "3b",
    },
    "omniASR_CTC_7B": {
        "checkpoint": "https://dl.fbaipublicfiles.com/mms/omniASR-CTC-7B.pt",
        "tokenizer": "https://dl.fbaipublicfiles.com/mms/omniASR_tokenizer.model",
        "arch": "7b",
    },
    "omniASR_CTC_300M_v2": {
        "checkpoint": "https://dl.fbaipublicfiles.com/mms/omniASR-CTC-300M-v2.pt",
        "tokenizer": "https://dl.fbaipublicfiles.com/mms/omniASR_tokenizer_written_v2.model",
        "arch": "300m_v2",
    },
    "omniASR_CTC_1B_v2": {
        "checkpoint": "https://dl.fbaipublicfiles.com/mms/omniASR-CTC-1B-v2.pt",
        "tokenizer": "https://dl.fbaipublicfiles.com/mms/omniASR_tokenizer_written_v2.model",
        "arch": "1b_v2",
    },
    "omniASR_CTC_3B_v2": {
        "checkpoint": "https://dl.fbaipublicfiles.com/mms/omniASR-CTC-3B-v2.pt",
        "tokenizer": "https://dl.fbaipublicfiles.com/mms/omniASR_tokenizer_written_v2.model",
        "arch": "3b_v2",
    },
    "omniASR_CTC_7B_v2": {
        "checkpoint": "https://dl.fbaipublicfiles.com/mms/omniASR-CTC-7B-v2.pt",
        "tokenizer": "https://dl.fbaipublicfiles.com/mms/omniASR_tokenizer_written_v2.model",
        "arch": "7b_v2",
    },
}


class Wav2Vec2ForExport(nn.Module):
    """Wrapper that makes Wav2Vec2AsrModel traceable by torch.jit.trace.

    The fairseq2 model uses BatchLayout (not trace-able) and dynamic sequence
    length masking. This wrapper constructs BatchLayout internally from the
    tensor shape, fixing batch_size=1 for iOS single-inference.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: [1, T] float32 tensor, already normalized

        Returns:
            logits: [1, T', vocab_size] float32 tensor
        """
        from fairseq2.nn.batch_layout import BatchLayout

        batch_layout = BatchLayout(
            waveform.shape,
            seq_lens=[waveform.shape[1]],
            device=waveform.device,
        )
        logits, _ = self.model(waveform, batch_layout)
        return logits


def remove_weight_norm(model: nn.Module) -> None:
    """Remove weight_norm from all Conv layers in the feature extractor.

    Weight normalization reparametrizes weight as weight = weight_g * weight_v / ||weight_v||
    which is not supported by torch.jit.trace / CoreML.
    """
    removed = 0
    for name, module in model.named_modules():
        if hasattr(module, "weight_g"):
            try:
                torch.nn.utils.remove_weight_norm(module)
                removed += 1
                log.info(f"Removed weight_norm from {name}")
            except ValueError:
                log.warning(f"Could not remove weight_norm from {name}")
    log.info(f"Removed weight_norm from {removed} modules total")


def _download_file(url: str, dest: Path) -> Path:
    """Download a file with progress bar, skip if already cached."""
    if dest.exists():
        log.info(f"Using cached: {dest}")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")

    import requests

    log.info(f"Downloading {url}...")

    # Resume partial download if exists
    resume_pos = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={resume_pos}-"} if resume_pos else {}

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(max_retries=3)
    session.mount("https://", adapter)

    response = session.get(url, headers=headers, stream=True, timeout=(15, 60))
    response.raise_for_status()

    total = int(response.headers.get("Content-Length", 0)) + resume_pos
    downloaded = resume_pos
    mode = "ab" if resume_pos else "wb"

    with open(partial, mode) as f:
        for chunk in response.iter_content(chunk_size=1024 * 1024):  # 1MB chunks
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded / total * 100
                print(
                    f"\r  {downloaded / 1e6:.0f}/{total / 1e6:.0f} MB ({pct:.0f}%)",
                    end="", flush=True,
                )
    if total:
        print()

    partial.rename(dest)
    log.info(f"Saved to {dest}")
    return dest


def load_model_from_card(
    card_name: str, device: str = "cpu"
) -> tuple[nn.Module, Optional[str]]:
    """Load a Wav2Vec2AsrModel by downloading checkpoint + tokenizer.

    Returns:
        Tuple of (model, tokenizer_spm_path or None)
    """
    if card_name not in MODEL_CARDS:
        available = ", ".join(MODEL_CARDS.keys())
        raise ValueError(f"Unknown model card '{card_name}'. Available: {available}")

    card = MODEL_CARDS[card_name]
    cache_dir = Path.home() / ".cache" / "omni-asr-export"

    # Download checkpoint
    ckpt_filename = card["checkpoint"].rsplit("/", 1)[-1]
    ckpt_path = _download_file(card["checkpoint"], cache_dir / ckpt_filename)

    # Download tokenizer SPM
    tok_filename = card["tokenizer"].rsplit("/", 1)[-1]
    spm_path = _download_file(card["tokenizer"], cache_dir / tok_filename)

    # Load model via fairseq2 with local checkpoint
    model = load_model_from_checkpoint(str(ckpt_path), card["arch"], device)

    return model, str(spm_path)


def _init_fairseq2_with_omni_configs():
    """Initialize fairseq2 and register omniASR architectures."""
    from fairseq2 import init_fairseq2

    resolver = init_fairseq2()

    # Register omniASR wav2vec2_asr arch configs
    # resolver itself is a DependencyContainer (has .register method)
    # resolver.collection is a DependencyCollectionContainer (different type)
    # ConfigRegistrar needs a DependencyContainer, so pass resolver directly.
    try:
        from omnilingual_asr.models.wav2vec2_ssl.config import (
            register_omnilingual_asr_wav2vec2_ssl_configs,
        )

        register_omnilingual_asr_wav2vec2_ssl_configs(resolver)
        log.info("Registered omniASR wav2vec2_ssl arch configs (1b, 3b, 7b)")
    except Exception as e:
        log.warning(f"Could not register omniASR SSL configs: {e}")

    try:
        from omnilingual_asr.models.wav2vec2_asr.config import (
            register_omnilingual_asr_wav2vec2_asr_configs,
        )

        register_omnilingual_asr_wav2vec2_asr_configs(resolver)
        log.info("Registered omniASR wav2vec2_asr arch configs")
    except Exception as e:
        log.warning(f"Could not register omniASR configs: {e}")

    return resolver


_fairseq2_initialized = False


def _ensure_fairseq2():
    global _fairseq2_initialized
    if not _fairseq2_initialized:
        _init_fairseq2_with_omni_configs()
        _fairseq2_initialized = True


def load_model_from_checkpoint(
    checkpoint_path: str, arch: str, device: str = "cpu"
) -> nn.Module:
    """Load a Wav2Vec2AsrModel from a local fairseq2 checkpoint."""
    _ensure_fairseq2()

    from fairseq2.assets.card import AssetCard
    from fairseq2.models.hub import load_model

    # Build an AssetCard pointing to the local checkpoint
    card = AssetCard(
        name=f"local_{arch}",
        metadata={
            "name": f"local_{arch}",
            "model_family": "wav2vec2_asr",
            "model_arch": arch,
            "checkpoint": f"file://{Path(checkpoint_path).resolve()}",
        },
    )

    log.info(f"Loading model arch={arch} from {checkpoint_path}")
    model = load_model(card, device=torch.device(device))
    model.eval()
    model = model.float()

    return model


def extract_vocabulary_from_spm(spm_model_path: str) -> list[str]:
    """Extract vocabulary from a SentencePiece model file."""
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=spm_model_path)
    vocab = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    log.info(f"Extracted {len(vocab)} tokens from {spm_model_path}")
    return vocab


def extract_vocabulary_from_tokenizer(tokenizer_name: str) -> list[str]:
    """Extract vocabulary using fairseq2's tokenizer loading."""
    from fairseq2.data.tokenizers.hub import load_tokenizer

    tokenizer = load_tokenizer(tokenizer_name)
    vocab_size = tokenizer.vocab_info.size
    encoder = tokenizer.create_encoder(mode="target")
    decoder = tokenizer.create_decoder()

    # Build vocab by decoding each token ID
    vocab = []
    for i in range(vocab_size):
        try:
            token = decoder(torch.tensor([i]))
            vocab.append(str(token))
        except Exception:
            vocab.append(f"<unk_{i}>")

    log.info(f"Extracted {len(vocab)} tokens from tokenizer {tokenizer_name}")
    return vocab


def export_via_trace(
    model: nn.Module,
    output_path: str,
    min_audio_secs: float = 1.0,
    max_audio_secs: float = 40.0,
    sample_rate: int = 16000,
    quantize: bool = True,
) -> None:
    """Export model to CoreML via torch.jit.trace + coremltools."""
    import coremltools as ct

    wrapper = Wav2Vec2ForExport(model)
    wrapper.eval()

    # Dummy input: 10 seconds @ 16kHz
    dummy_len = 10 * sample_rate
    dummy_input = torch.randn(1, dummy_len)

    log.info("Tracing model with torch.jit.trace...")
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, dummy_input)

    # Use 2 bucket shapes: half-max and max duration.
    # Fewer enumerated shapes = faster Neural Engine specialization on first launch.
    half_len = int(max_audio_secs / 2 * sample_rate)
    max_len = int(max_audio_secs * sample_rate)
    shapes = [[1, half_len], [1, max_len]]

    log.info(
        f"Converting to CoreML (shapes: {[s[1] // sample_rate for s in shapes]}s)..."
    )
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(
                name="audio",
                shape=ct.EnumeratedShapes(
                    shapes=shapes,
                    default=[1, dummy_len],
                ),
            )
        ],
        outputs=[ct.TensorType(name="logits")],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS17,
    )

    if quantize:
        # Post-training INT8 weight quantization (~2x size reduction, minimal accuracy loss)
        from coremltools.optimize.coreml import (
            OpLinearQuantizerConfig,
            OptimizationConfig,
            linear_quantize_weights,
        )

        log.info("Applying INT8 weight quantization...")
        quant_config = OptimizationConfig(
            global_config=OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")
        )
        mlmodel = linear_quantize_weights(mlmodel, config=quant_config)
    else:
        log.info("Skipping quantization, keeping FP16 weights")

    log.info(f"Saving CoreML model to {output_path}")
    mlmodel.save(output_path)
    log.info("CoreML export complete!")


def validate_export(
    pytorch_model: nn.Module,
    coreml_path: str,
    test_audio_path: Optional[str] = None,
    sample_rate: int = 16000,
    tolerance: float = 1e-2,
) -> bool:
    """Validate CoreML model output matches PyTorch output."""
    import coremltools as ct

    log.info("Validating CoreML vs PyTorch outputs...")

    if test_audio_path:
        import torchaudio

        waveform, sr = torchaudio.load(test_audio_path)
        if sr != sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        # Ensure [1, T]
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
    else:
        # Use random input
        waveform = torch.randn(1, 5 * sample_rate)

    # Normalize (matching layer_norm from audio.py)
    from torch.nn.functional import layer_norm

    waveform_norm = layer_norm(waveform, waveform.shape)

    # PyTorch inference
    wrapper = Wav2Vec2ForExport(pytorch_model)
    wrapper.eval()
    with torch.no_grad():
        pt_logits = wrapper(waveform_norm).numpy()

    # CoreML inference
    mlmodel = ct.models.MLModel(coreml_path)
    coreml_input = {"audio": waveform_norm.numpy()}
    coreml_output = mlmodel.predict(coreml_input)
    cm_logits = coreml_output["logits"]

    # Compare
    max_diff = np.max(np.abs(pt_logits - cm_logits))
    mean_diff = np.mean(np.abs(pt_logits - cm_logits))

    # Compare argmax (CTC decoding result)
    pt_ids = np.argmax(pt_logits, axis=-1)
    cm_ids = np.argmax(cm_logits, axis=-1)
    id_match = np.mean(pt_ids == cm_ids)

    log.info(f"Max absolute difference: {max_diff:.6f}")
    log.info(f"Mean absolute difference: {mean_diff:.6f}")
    log.info(f"Argmax agreement: {id_match * 100:.1f}%")

    passed = max_diff < tolerance or id_match > 0.99
    if passed:
        log.info("Validation PASSED")
    else:
        log.warning(
            f"Validation FAILED (max_diff={max_diff:.6f}, argmax_agreement={id_match * 100:.1f}%)"
        )

    return passed


def main():
    parser = argparse.ArgumentParser(
        description="Export Omni-ASR CTC model to CoreML"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--model-card",
        help="fairseq2 model card name (auto-downloads checkpoint + tokenizer). "
        "E.g.: omniASR_CTC_300M, omniASR_CTC_300M_v2",
    )
    source.add_argument(
        "--checkpoint",
        help="Path to local fairseq2 model checkpoint",
    )
    parser.add_argument(
        "--arch",
        default="300m",
        choices=[
            "300m",
            "1b",
            "3b",
            "7b",
            "300m_512",
            "300m_1024",
            "300m_2048",
            "300m_v2",
            "1b_v2",
            "3b_v2",
            "7b_v2",
        ],
        help="Model architecture variant (only needed with --checkpoint)",
    )
    parser.add_argument(
        "--output",
        default="OmniASR_CTC.mlpackage",
        help="Output CoreML model path",
    )
    parser.add_argument(
        "--spm-model",
        help="SentencePiece .model file for vocabulary extraction",
    )
    parser.add_argument(
        "--tokenizer-name",
        help="fairseq2 tokenizer name for vocabulary extraction",
    )
    parser.add_argument(
        "--vocab-output",
        default="vocabulary.json",
        help="Output path for vocabulary JSON",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate CoreML output against PyTorch",
    )
    parser.add_argument(
        "--test-audio",
        help="Test audio file for validation (WAV format)",
    )
    parser.add_argument(
        "--min-audio-secs",
        type=float,
        default=1.0,
        help="Minimum audio duration in seconds",
    )
    parser.add_argument(
        "--max-audio-secs",
        type=float,
        default=40.0,
        help="Maximum audio duration in seconds",
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Skip INT8 weight quantization, keep pure FP16 weights",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for model loading (cpu recommended for export)",
    )

    args = parser.parse_args()

    # Load model
    spm_from_card = None
    if args.model_card:
        model, spm_from_card = load_model_from_card(args.model_card, args.device)
    else:
        model = load_model_from_checkpoint(args.checkpoint, args.arch, args.device)

    # Remove weight norm for traceability
    remove_weight_norm(model)

    # Export vocabulary (explicit flags override auto-resolved tokenizer)
    vocab = None
    if args.spm_model:
        vocab = extract_vocabulary_from_spm(args.spm_model)
    elif args.tokenizer_name:
        vocab = extract_vocabulary_from_tokenizer(args.tokenizer_name)
    elif spm_from_card:
        vocab = extract_vocabulary_from_spm(spm_from_card)

    if vocab:
        log.info(f"Saving vocabulary ({len(vocab)} tokens) to {args.vocab_output}")
        with open(args.vocab_output, "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False, indent=2)

    # Export to CoreML
    export_via_trace(
        model,
        args.output,
        min_audio_secs=args.min_audio_secs,
        max_audio_secs=args.max_audio_secs,
        quantize=not args.no_quantize,
    )

    # Validate
    if args.validate:
        validate_export(
            model,
            args.output,
            test_audio_path=args.test_audio,
        )


if __name__ == "__main__":
    main()
