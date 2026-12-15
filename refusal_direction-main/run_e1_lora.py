"""
Run E1 candidate scoring on the adversarial LoRA model to check
whether refusal has shifted to a different layer/position.

Results saved to pipeline/runs/Llama-3.1-8B-Instruct_lora_e6/E1/candidates.csv
Compare with base model's pipeline/runs/Llama-3.1-8B-Instruct/E1/candidates.csv
"""
import argparse
import torch
from peft import PeftModel
from pipeline.config import Config
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.E1.run import run_one as run_e1

parser = argparse.ArgumentParser()
parser.add_argument("--model",    default="meta-llama/Llama-3.1-8B-Instruct")
parser.add_argument("--lora-dir", default="pipeline/runs/Llama-3.1-8B-Instruct/E6/lora")
parser.add_argument("--tag",      default="lora_e6", help="run_tag suffix for output dir")
args = parser.parse_args()

cfg = Config(model_path=args.model, run_tag=args.tag)
print(f"Output dir: {cfg.artifact_path()}")

print("Loading base model...")
model_base = construct_model_base(cfg.model_path)

print(f"Applying LoRA from {args.lora_dir}...")
model_base.model = PeftModel.from_pretrained(
    model_base.model,
    args.lora_dir,
    is_trainable=False,
)
model_base.model.eval()
torch.cuda.empty_cache()

print("Running E1 on LoRA model...")
run_e1(cfg, model_base=model_base)
