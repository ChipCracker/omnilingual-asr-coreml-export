# Omnilingual ASR — CoreML Export

Convert [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) CTC models from PyTorch/fairseq2 to CoreML for on-device inference on Apple hardware (iOS 17+, macOS 14+).

## Features

- Export pre-trained or fine-tuned Omnilingual ASR CTC models to CoreML
- Float16 precision optimized for Apple Neural Engine
- Optional INT8 post-training quantization (~2x size reduction)
- Variable audio length via enumerated input shapes (10s, 20s, 40s)
- Vocabulary extraction from SentencePiece tokenizer to JSON
- Validation pipeline comparing PyTorch vs CoreML outputs

## Quick Start

```bash
pip install -e .

# Export pre-trained 300M model (auto-downloads from Meta)
omni-asr-export --model-card omniASR_CTC_300M_v2 \
    --output OmniASR_CTC_300M.mlpackage \
    --vocab-output vocabulary.json

# Export with INT8 quantization (default)
# Use --no-quantize for pure FP16

# Export fine-tuned checkpoint
omni-asr-export --checkpoint /path/to/finetuned.pt \
    --arch 300m_v2 \
    --spm-model /path/to/tokenizer.model \
    --output Custom_Model.mlpackage

# Compile for device
xcrun coremlcompiler compile OmniASR_CTC_300M.mlpackage .
```

## Export Pipeline

1. **Load** fairseq2 checkpoint + wrap for JIT compatibility
2. **Remove weight normalization** from feature extractor Conv1d layers
3. **JIT trace** with dummy 10s audio input (batch size 1)
4. **Convert to CoreML** (FP16, enumerated shapes, iOS 17+)
5. **Quantize** weights to INT8 (optional, ~2x compression)
6. **Extract vocabulary** from SentencePiece to JSON

## Model Sizes

| Model | Parameters | FP16 | INT8 |
|-------|-----------|------|------|
| 300M  | 317M      | 621 MB | 312 MB |
| 1B    | 965M      | 1.8 GB | 933 MB |

## Pre-converted Models

Ready-to-use CoreML models are available on HuggingFace:
[ChipCracker/omni-asr-coreml](https://huggingface.co/ChipCracker/omni-asr-coreml)

## Related Projects

- [OmniASRKit](https://github.com/ChipCracker/OmniASRKit) — Swift Package for on-device inference
- [OmniASRPlayground](https://github.com/ChipCracker/OmniASRPlayground) — iOS demo app with live transcription
- [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) — Original model by Meta

## Requirements

- Python >= 3.10
- PyTorch >= 2.0
- coremltools >= 7.0
- fairseq2 >= 0.6
- sentencepiece
