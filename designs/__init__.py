"""All memory designs, by the name used on the evaluate command line."""
from designs.baselines import FullContext, NoMemory, Truncation
from designs.d1_summary import SummaryMemory
from designs.d2_judged_store import JudgedStoreMemory
from designs.d2s_strict_judge import StrictJudgedStoreMemory

DESIGNS = {cls.name: cls for cls in (NoMemory, FullContext, Truncation, SummaryMemory, JudgedStoreMemory,
                                      StrictJudgedStoreMemory)}
