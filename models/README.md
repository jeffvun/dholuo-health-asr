# Trained model

After training, `models/whisper-small-dholuo-lora/` contains:

| Folder | Content |
|---|---|
| `adapter/` | LoRA adapter: `adapter_config.json`, `adapter_model.safetensors` (~52 MB) |
| `processor/` | Whisper feature extractor and tokenizer (Kiswahili proxy prefix) |
| `merged/` | Full model with the adapter merged (git-ignored, ~970 MB; recreate with `--merge`) |

The adapter is small enough to commit to GitHub. It is also pushed to the Hugging Face Hub (set `training.push_to_hub: true` and `hub_model_id` in `configs/config.yaml`).

Load it:

```python
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import PeftModel

base = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
model = PeftModel.from_pretrained(base, "models/whisper-small-dholuo-lora/adapter").merge_and_unload()
processor = WhisperProcessor.from_pretrained("models/whisper-small-dholuo-lora/processor")
```

or simply `python -m src.infer clip.wav`.
