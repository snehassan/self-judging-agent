"""All memory designs, by the name used on the evaluate command line."""
from designs.baselines import FullContext, NoMemory, Truncation
from designs.d1_summary import SummaryMemory
from designs.d2_judged_store import JudgedStoreMemory
from designs.d2r_reasons import ReasonsJudgedStoreMemory
from designs.d2s_strict_judge import StrictJudgedStoreMemory
from designs.d2t_trained import SmallWriterMemory, TrainedWriterMemory
from designs.d3_debate import DebateJudgedStoreMemory
from designs.d4_structured import StructuredMemory
from designs.d5_dense import DenseArchiveMemory, DenseMergedArchiveMemory, HybridArchiveMemory
from designs.d5_keys import NoteKeyedArchiveMemory, QuestionKeyedArchiveMemory
from designs.d5_layered import ArchiveMemory, LayeredMemory
from designs.d5_variants import (CautiousMergedArchiveMemory, ExpandedArchiveMemory, ExpandedLayeredMemory,
                                 MergedArchiveMemory, NeighborMergedArchiveMemory, SmallWriterLayeredMemory,
                                 TrainedWriterLayeredMemory, TwoStepArchiveMemory)
from designs.d6_conflict import (JudgedFullContext, JudgedMergedArchiveMemory, LatestJudgedMergedArchiveMemory,
                                 ThinkingJudgedFullContext, ThinkingJudgedMergedArchiveMemory)

DESIGNS = {cls.name: cls for cls in (NoMemory, FullContext, Truncation, SummaryMemory, JudgedStoreMemory,
                                      StrictJudgedStoreMemory, DebateJudgedStoreMemory,
                                      ReasonsJudgedStoreMemory, SmallWriterMemory, TrainedWriterMemory,
                                      ArchiveMemory, LayeredMemory, StructuredMemory, ExpandedArchiveMemory,
                                      ExpandedLayeredMemory, SmallWriterLayeredMemory,
                                      TrainedWriterLayeredMemory, MergedArchiveMemory,
                                      CautiousMergedArchiveMemory, NeighborMergedArchiveMemory,
                                      TwoStepArchiveMemory, DenseArchiveMemory, HybridArchiveMemory,
                                      DenseMergedArchiveMemory, NoteKeyedArchiveMemory,
                                      QuestionKeyedArchiveMemory, JudgedMergedArchiveMemory,
                                      LatestJudgedMergedArchiveMemory, JudgedFullContext,
                                      ThinkingJudgedMergedArchiveMemory, ThinkingJudgedFullContext)}
