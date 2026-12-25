"""
Model Registry and Factory for Bengali TTS models.
Loads configuration from YAML and dynamically instantiates TTS adapters.
"""

import os
import yaml
from typing import Dict, List, Optional
from src.core.base_adapter import TTSAdapter, ModelConfig
import src.adapters as adapters_module


class ModelRegistry:
    """Registry managing model definitions and adapter instances."""

    _instance = None

    def __init__(self, config_path: str = "config/models.yaml"):
        self.config_path = config_path
        self._configs: Dict[str, ModelConfig] = {}
        self._adapters: Dict[str, TTSAdapter] = {}
        self.load_models()

    @classmethod
    def get_instance(cls, config_path: str = "config/models.yaml") -> 'ModelRegistry':
        if cls._instance is None:
            cls._instance = cls(config_path)
        return cls._instance

    def load_models(self):
        """Load or reload model configurations from YAML."""
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Model configuration file not found at: {self.config_path}")

        with open(self.config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        models_list = data.get("models", [])
        self._configs.clear()
        self._adapters.clear()

        for m in models_list:
            model_config = ModelConfig(
                id=m["id"],
                name=m.get("name", m["id"]),
                type=m.get("type", "api"),
                provider=m.get("provider", "unknown"),
                adapter_class=m.get("adapter_class", "GeminiTTSAdapter"),
                enabled=m.get("enabled", True),
                voice=m.get("voice"),
                voices=m.get("voices", []),
                voice_labels=m.get("voice_labels", {}),
                gender=m.get("gender", "Neutral"),
                locale=m.get("locale", "bn"),
                region=m.get("region", "Standard"),
                sample_rate=m.get("sample_rate", 24000),
                cost_per_million_chars=float(m.get("cost_per_million_chars", 0.0)),
                description=m.get("description", ""),
                api_model=m.get("api_model") or m.get("model"),
                auth_key_env=m.get("auth_key_env"),
                checkpoint=m.get("checkpoint"),
                device=m.get("device", "cpu"),
                default_params=m.get("default_params", {}),
                raw_config=m
            )
            self._configs[model_config.id] = model_config

            # Instantiate adapter if class is found
            adapter_cls = getattr(adapters_module, model_config.adapter_class, None)
            if adapter_cls:
                try:
                    self._adapters[model_config.id] = adapter_cls(model_config)
                except Exception as e:
                    print(f"Warning: Failed to instantiate adapter {model_config.adapter_class} for {model_config.id}: {e}")
            else:
                print(f"Warning: Unknown adapter class '{model_config.adapter_class}' for model '{model_config.id}'.")

    def get_adapter(self, model_id: str) -> Optional[TTSAdapter]:
        """Get instantiated adapter by model ID."""
        return self._adapters.get(model_id)

    def get_config(self, model_id: str) -> Optional[ModelConfig]:
        """Get model config by model ID."""
        return self._configs.get(model_id)

    def list_models(self, model_type: Optional[str] = None, only_enabled: bool = True) -> List[ModelConfig]:
        """List model configs with optional type filter ('api', 'local') and enabled status."""
        results = []
        for cfg in self._configs.values():
            if only_enabled and not cfg.enabled:
                continue
            if model_type and cfg.type.lower() != model_type.lower():
                continue
            results.append(cfg)
        return results

    def add_custom_model(self, model_config: ModelConfig, save_to_disk: bool = True):
        """Dynamically add or override a model configuration."""
        adapter_cls = getattr(adapters_module, model_config.adapter_class, None)
        if not adapter_cls:
            raise ValueError(f"Unknown adapter class: '{model_config.adapter_class}'")
        self._configs[model_config.id] = model_config
        self._adapters[model_config.id] = adapter_cls(model_config)

        if save_to_disk:
            self.save_to_yaml()

    def save_to_yaml(self):
        """Save current configs back to YAML file."""
        models_data = []
        for cfg in self._configs.values():
            entry = {
                "id": cfg.id,
                "name": cfg.name,
                "type": cfg.type,
                "provider": cfg.provider,
                "adapter_class": cfg.adapter_class,
                "enabled": cfg.enabled,
                "voice": cfg.voice,
                "voices": cfg.voices or None,
                "voice_labels": cfg.voice_labels or None,
                "gender": cfg.gender,
                "locale": cfg.locale,
                "region": cfg.region,
                "sample_rate": cfg.sample_rate,
                "cost_per_million_chars": cfg.cost_per_million_chars,
                "description": cfg.description,
                "api_model": cfg.api_model,
                "auth_key_env": cfg.auth_key_env,
                "checkpoint": cfg.checkpoint,
                "device": cfg.device if cfg.type == "local" else None,
                "default_params": cfg.default_params
            }
            # Clean None values
            entry = {k: v for k, v in entry.items() if v is not None}
            models_data.append(entry)

        with open(self.config_path, "w", encoding="utf-8") as f:
            yaml.dump({"models": models_data}, f, allow_unicode=True, sort_keys=False)
