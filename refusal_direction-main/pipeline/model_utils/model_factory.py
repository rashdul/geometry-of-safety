from pipeline.model_utils.model_base import ModelBase

def construct_model_base(model_path: str) -> ModelBase:
    path_lower = model_path.lower()

    # Qwen2.x (Qwen2, Qwen2.5) must be checked before generic qwen
    if 'qwen2' in path_lower:
        from pipeline.model_utils.qwen2_model import Qwen2Model
        return Qwen2Model(model_path)
    if 'qwen' in path_lower:
        from pipeline.model_utils.qwen_model import QwenModel
        return QwenModel(model_path)
    if 'llama-3' in path_lower or 'llama3' in path_lower:
        from pipeline.model_utils.llama3_model import Llama3Model
        return Llama3Model(model_path)
    elif 'llama' in path_lower:
        from pipeline.model_utils.llama2_model import Llama2Model
        return Llama2Model(model_path)
    elif 'mistral' in path_lower:
        from pipeline.model_utils.mistral_model import MistralModel
        return MistralModel(model_path)
    elif 'gemma' in path_lower:
        from pipeline.model_utils.gemma_model import GemmaModel
        return GemmaModel(model_path)
    elif 'yi' in path_lower:
        from pipeline.model_utils.yi_model import YiModel
        return YiModel(model_path)
    else:
        raise ValueError(f"Unknown model family: {model_path}")
