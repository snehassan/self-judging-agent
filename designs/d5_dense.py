"""Archive search with embeddings (dense retrieval), alone and merged with keyword search.

Reworded questions share few words with the turn that answers them, so keyword search
(d5a) loses them; LLM query expansion (d5am) recovers part. Embedding search matches by
meaning, so it should not depend on shared words. The merged ranking takes any number of
rankings, interleaved round by round, the question's keyword ranking first
(archive.search_archive):
    d5ae   embeddings only, with the question
    d5ah   hybrid: keyword ranking of the question + embedding ranking of the question
           (no model call)
    d5ame  d5am + embeddings: keyword(question), embedding(question), keyword(expansion)
Needs an embedding server (designs/embed.py).
"""
from designs.d5_layered import ArchiveMemory
from designs.d5_variants import MergedSearch


class DenseArchiveMemory(ArchiveMemory):
    name = "d5ae"

    def search_query(self, probe: str):
        return ("dense", probe)


class HybridArchiveMemory(ArchiveMemory):
    name = "d5ah"

    def search_query(self, probe: str):
        return [probe, ("dense", probe)]


class DenseMergedArchiveMemory(MergedSearch, ArchiveMemory):
    name = "d5ame"

    def search_query(self, probe: str):
        question, expansion = super().search_query(probe)
        return [question, ("dense", probe), expansion]
