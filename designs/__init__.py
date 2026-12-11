"""All memory designs, by the name used on the evaluate command line."""
from designs.baselines import FullContext, NoMemory, Truncation
from designs.d1_summary import SummaryMemory

DESIGNS = {cls.name: cls for cls in (NoMemory, FullContext, Truncation, SummaryMemory)}
