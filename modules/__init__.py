"""ΔP-42 Gate 2: Specialized Modules (Amygdala Override, Synesthesia, PFC Executive)."""

from modules.amygdala_override import AmygdalaOverride, EmergencyAction
from modules.emotion_mapper import analyze_partner_emotion
from modules.pfc_executive import GoalStructure, PrefrontalCortex
from modules.synesthesia_mixer import SynesthesiaMixer

__all__ = [
    "AmygdalaOverride",
    "EmergencyAction",
    "analyze_partner_emotion",
    "SynesthesiaMixer",
    "GoalStructure",
    "PrefrontalCortex",
]
