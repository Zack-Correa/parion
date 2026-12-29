"""Parion: evidence-based model and reasoning-effort selection for agent workflows."""

from .budget import BudgetBalance, SessionBudgetLedger, TurnConflict
from .contextual import (
    DEFAULT_NEIGHBORHOODS,
    SOFTWARE_TASKS_V1,
    ContextualEstimate,
    ContextualEvidence,
    DecisionError,
    DecisionFeaturizer,
    Embedding,
    Neighborhood,
    Observation,
    PairedCase,
    Question,
    Questionnaire,
    SystemOneClient,
)
from .generalist import (
    Choice,
    ContextualCalibration,
    Deployment,
    GeneralistEngine,
    IdentityMismatch,
    PairedRisk,
    PolicyReport,
    PolicyScore,
    PolicyUnsatisfied,
    Preferences,
    Session,
    Signal,
)
from .packs import PackRouter, Route, RouterReport
from .pretrained import PackMatch, available_packs, compatible_packs, match_pack, pack_info, packaged_evidence, read_pack
from .portability import Equivalence, EquivalenceCheck, check_equivalence, identity_differences
from .profiles import InferenceConfig, ModelProfile
from .transports import Invocation, NativeAdapter, Prepared, ServingReceipt, Unsupported

__version__ = "0.3.1"

__all__ = [
    # engine
    "GeneralistEngine", "Deployment", "Preferences", "Session", "Choice", "PolicyUnsatisfied", "IdentityMismatch",
    "Signal", "PairedRisk",
    # contextual evidence and calibration
    "ContextualEvidence", "ContextualEstimate", "Neighborhood", "DEFAULT_NEIGHBORHOODS", "PairedCase", "Observation",
    "ContextualCalibration", "PolicyScore", "PolicyReport", "Embedding", "packaged_evidence", "pack_info", "read_pack",
    # evidence packs
    "PackRouter", "Route", "RouterReport", "PackMatch", "available_packs", "compatible_packs", "match_pack",
    # portable evidence
    "Equivalence", "EquivalenceCheck", "check_equivalence", "identity_differences",
    # decision models
    "Question", "Questionnaire", "SOFTWARE_TASKS_V1", "SystemOneClient", "DecisionFeaturizer", "DecisionError",
    # catalog and transport
    "ModelProfile", "InferenceConfig", "NativeAdapter", "Invocation", "Prepared", "ServingReceipt", "Unsupported",
    # budget
    "SessionBudgetLedger", "BudgetBalance", "TurnConflict",
]
