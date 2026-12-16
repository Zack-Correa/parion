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
    PolicyScore,
    PolicyUnsatisfied,
    Preferences,
    Session,
    Signal,
)
from .pretrained import pack_info, packaged_evidence
from .profiles import InferenceConfig, ModelProfile
from .transports import Invocation, NativeAdapter, Prepared, ServingReceipt, Unsupported

__version__ = "0.3.0rc2"

__all__ = [
    # engine
    "GeneralistEngine", "Deployment", "Preferences", "Session", "Choice", "PolicyUnsatisfied", "IdentityMismatch",
    "Signal", "PairedRisk",
    # contextual evidence and calibration
    "ContextualEvidence", "ContextualEstimate", "Neighborhood", "DEFAULT_NEIGHBORHOODS", "PairedCase", "Observation",
    "ContextualCalibration", "PolicyScore", "Embedding", "packaged_evidence", "pack_info",
    # decision models
    "Question", "Questionnaire", "SOFTWARE_TASKS_V1", "SystemOneClient", "DecisionFeaturizer", "DecisionError",
    # catalog and transport
    "ModelProfile", "InferenceConfig", "NativeAdapter", "Invocation", "Prepared", "ServingReceipt", "Unsupported",
    # budget
    "SessionBudgetLedger", "BudgetBalance", "TurnConflict",
]
