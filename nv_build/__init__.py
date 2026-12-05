"""
NeuroVerify v5.0 -- LLM hallucination detection (real signals only).

Public API
----------
    from nv_build import NeuroVerifyKernel, get_config
    k = NeuroVerifyKernel()
    report = k.process("Einstein invented the telephone in 1876",
                       mode="verify_claim")
"""
from config import get_config, reload_config, NeuroVerifyConfig
from neuro_kernel import NeuroVerifyKernel
from grounded_llm import MultiProviderLLM, WikipediaAutoFetcher
from evidence_nli import EvidenceNLI
from static_kb import StaticKB
from token_uncertainty import TokenUncertaintyAnalyzer
from self_consistency import SelfConsistencyChecker
from meta_fusion import MetaFusionEngine
from graph_verifier import GraphVerifier

__version__ = "5.0.0"

__all__ = [
    "get_config", "reload_config", "NeuroVerifyConfig",
    "NeuroVerifyKernel", "MultiProviderLLM", "WikipediaAutoFetcher",
    "EvidenceNLI", "StaticKB", "TokenUncertaintyAnalyzer",
    "SelfConsistencyChecker", "MetaFusionEngine", "GraphVerifier",
]
