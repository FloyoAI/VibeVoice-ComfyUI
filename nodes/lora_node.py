# Created by Fabio Sarracino
# Original LoRa code implementation by jpgallegoar-vpai user via PR #127 
# LoRA configuration node for VibeVoice

import logging
import os
from typing import Dict, Any, List

# Setup logging
logger = logging.getLogger("VibeVoice")

# Cache for LoRA scanning to avoid repeated logs
_lora_cache = {
    "first_load_logged": False
}

def get_loras_directories() -> List[str]:
    """Return ComfyUI's registered models/loras directories."""
    import folder_paths

    loras_dirs = []
    try:
        loras_dirs = list(folder_paths.get_folder_paths("loras"))
    except Exception:
        pass

    if not loras_dirs:
        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            loras_dirs = [os.path.join(models_dir, "loras")]

    return [d for d in loras_dirs if d]


def _is_vibevoice_lora_folder(item_path: str) -> bool:
    """True if a directory looks like a VibeVoice LoRA adapter folder."""
    if not os.path.isdir(item_path):
        return False
    adapter_config = os.path.join(item_path, "adapter_config.json")
    adapter_model_st = os.path.join(item_path, "adapter_model.safetensors")
    adapter_model_bin = os.path.join(item_path, "adapter_model.bin")
    return os.path.exists(adapter_config) or os.path.exists(adapter_model_st) or os.path.exists(adapter_model_bin)


def resolve_lora_path(lora_name: str) -> str:
    """Resolve a LoRA folder name to its full path under models/loras."""
    loras_dirs = get_loras_directories()
    for loras_dir in loras_dirs:
        lora_path = os.path.join(loras_dir, lora_name)
        if os.path.isdir(lora_path):
            return lora_path
    fallback_dir = loras_dirs[0] if loras_dirs else "loras"
    return os.path.join(fallback_dir, lora_name)


def get_available_loras() -> List[str]:
    """Get list of available LoRA folders in ComfyUI/models/loras"""
    try:
        lora_folders = []
        seen = set()
        for loras_dir in get_loras_directories():
            if not os.path.exists(loras_dir):
                continue
            for item in os.listdir(loras_dir):
                if item in seen:
                    continue
                item_path = os.path.join(loras_dir, item)
                if _is_vibevoice_lora_folder(item_path):
                    lora_folders.append(item)
                    seen.add(item)

        # Only log on first scan to avoid spam
        if not _lora_cache["first_load_logged"]:
            if not lora_folders:
                logger.info("No LoRA adapters found in ComfyUI/models/loras")
            _lora_cache["first_load_logged"] = True

        # Always include "None" option to disable LoRA
        if not lora_folders:
            return ["None"]

        # Sort alphabetically and add None option at the beginning
        lora_folders.sort()
        return ["None"] + lora_folders

    except Exception as e:
        logger.error(f"Error listing LoRA folders: {e}")
        return ["None"]

class VibeVoiceLoRANode:
    """Node for configuring LoRA adapters for VibeVoice models"""

    def __init__(self):
        pass

    @classmethod
    def INPUT_TYPES(cls):
        # Get available LoRA folders dynamically
        available_loras = get_available_loras()

        return {
            "required": {
                "lora_name": (available_loras, {
                    "default": "None",
                    "tooltip": "Select a LoRA adapter from ComfyUI/models/loras folder"
                }),
                "llm_strength": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": "Strength of the LLM LoRA adapter. Controls how much the LoRA affects the language model"
                }),
                "use_llm": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Apply LLM (language model) LoRA component when available"
                }),
                "use_diffusion_head": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Apply diffusion head LoRA/replacement when available"
                }),
                "use_acoustic_connector": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Apply acoustic connector LoRA component when available"
                }),
                "use_semantic_connector": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Apply semantic connector LoRA component when available"
                }),
            }
        }

    RETURN_TYPES = ("LORA_CONFIG",)
    RETURN_NAMES = ("lora",)
    FUNCTION = "configure_lora"
    CATEGORY = "VibeVoiceWrapper"
    DESCRIPTION = "Configure LoRA adapters for fine-tuned VibeVoice models. Place LoRA folders in ComfyUI/models/loras/"

    def configure_lora(self, lora_name: str = "None", llm_strength: float = 1.0,
                      use_llm: bool = True, use_diffusion_head: bool = True,
                      use_acoustic_connector: bool = True, use_semantic_connector: bool = True):
        """Configure LoRA settings and validate the path"""

        # Handle "None" selection
        if lora_name == "None":
            logger.info("No LoRA selected, using base model")
            return ({
                "path": None,
                "llm_strength": llm_strength,
                "use_llm": use_llm,
                "use_diffusion_head": use_diffusion_head,
                "use_acoustic_connector": use_acoustic_connector,
                "use_semantic_connector": use_semantic_connector
            },)

        try:
            lora_path = resolve_lora_path(lora_name)

            # Validate the path exists
            if not os.path.exists(lora_path):
                logger.error(f"LoRA path does not exist: {lora_path}")
                raise Exception(f"LoRA folder not found: {lora_name}")

            if not os.path.isdir(lora_path):
                logger.error(f"LoRA path is not a directory: {lora_path}")
                raise Exception(f"LoRA path must be a directory: {lora_name}")

            # Check for required files
            adapter_config = os.path.join(lora_path, "adapter_config.json")
            adapter_model_st = os.path.join(lora_path, "adapter_model.safetensors")
            adapter_model_bin = os.path.join(lora_path, "adapter_model.bin")

            if not os.path.exists(adapter_config):
                logger.warning(f"adapter_config.json not found in {lora_name}")

            if not os.path.exists(adapter_model_st) and not os.path.exists(adapter_model_bin):
                logger.warning(f"No adapter model file found in {lora_name}")
                logger.warning("Expected: adapter_model.safetensors or adapter_model.bin")

            logger.info(f"LoRA configured: {lora_name} ({lora_path})")

            # Check for optional components
            components_found = []
            diffusion_head_path = os.path.join(lora_path, "diffusion_head")
            acoustic_connector_path = os.path.join(lora_path, "acoustic_connector")
            semantic_connector_path = os.path.join(lora_path, "semantic_connector")

            if os.path.exists(diffusion_head_path):
                components_found.append("diffusion_head")
            if os.path.exists(acoustic_connector_path):
                components_found.append("acoustic_connector")
            if os.path.exists(semantic_connector_path):
                components_found.append("semantic_connector")

            if components_found:
                logger.info(f"Additional LoRA components found: {', '.join(components_found)}")

            # Create configuration dictionary
            lora_config = {
                "path": lora_path,
                "llm_strength": llm_strength,
                "use_llm": use_llm,
                "use_diffusion_head": use_diffusion_head,
                "use_acoustic_connector": use_acoustic_connector,
                "use_semantic_connector": use_semantic_connector
            }

            # Log configuration
            enabled_components = []
            if use_llm:
                enabled_components.append(f"LLM (strength: {llm_strength})")
            if use_diffusion_head:
                enabled_components.append("Diffusion Head")
            if use_acoustic_connector:
                enabled_components.append("Acoustic Connector")
            if use_semantic_connector:
                enabled_components.append("Semantic Connector")

            if enabled_components:
                logger.info(f"LoRA components enabled: {', '.join(enabled_components)}")
            else:
                logger.warning("All LoRA components are disabled")

            return (lora_config,)

        except ImportError:
            logger.error("Could not import folder_paths from ComfyUI")
            raise Exception("Failed to access ComfyUI folders")
        except Exception as e:
            logger.error(f"Error configuring LoRA: {e}")
            raise

    @classmethod
    def IS_CHANGED(cls, lora_name: str = "None", **kwargs):
        """Cache key for ComfyUI - includes all parameters"""
        return f"{lora_name}_{kwargs.get('llm_strength', 1.0)}_{kwargs.get('use_llm', True)}_{kwargs.get('use_diffusion_head', True)}_{kwargs.get('use_acoustic_connector', True)}_{kwargs.get('use_semantic_connector', True)}"