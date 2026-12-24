# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reject unsupported AscendStore caps before a request reaches EngineCore."""

from functools import wraps

from vllm.exceptions import VLLMValidationError
from vllm.v1.engine.input_processor import InputProcessor

_original_validate_params = InputProcessor._validate_params


def _has_layerwise_store(name: str | None, extra: dict | None) -> bool:
    extra = extra or {}
    if name == "MultiConnector":
        return any(
            _has_layerwise_store(child.get("kv_connector"), child.get("kv_connector_extra_config"))
            for child in extra.get("connectors", ())
            if isinstance(child, dict)
        )
    return name in ("AscendStoreConnector", "MooncakeConnectorStoreV1") and extra.get("use_layerwise", False)


@wraps(_original_validate_params)
def _validate_params(self, params, *args, **kwargs):
    extra = getattr(params, "extra_args", None)
    transfer = extra and extra.get("kv_transfer_params")
    if isinstance(transfer, dict) and "max_offload_tokens" in transfer:
        # Keep connector dependencies out of platform initialization.
        from vllm.distributed.kv_transfer.kv_connector.utils import get_max_offload_tokens

        config = self.vllm_config.kv_transfer_config
        if (
            config is not None
            and _has_layerwise_store(config.kv_connector, config.kv_connector_extra_config)
            and get_max_offload_tokens(transfer) is not None
        ):
            raise VLLMValidationError(
                "AscendStore does not support max_offload_tokens with use_layerwise=True. "
                "Omit the limit or disable layerwise transfer.",
                parameter="kv_transfer_params.max_offload_tokens",
            )
    return _original_validate_params(self, params, *args, **kwargs)


InputProcessor._validate_params = _validate_params
