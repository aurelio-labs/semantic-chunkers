from typing import Any, List

import numpy as np
from pydantic import SkipValidation
from tqdm.auto import tqdm

from semantic_chunkers.chunkers.base import BaseChunker
from semantic_chunkers.encoders import DenseEncoder, acall_encoder
from semantic_chunkers.schema import Chunk
from semantic_chunkers.splitters.base import BaseSplitter
from semantic_chunkers.splitters.regex import RegexSplitter


class ConsecutiveChunker(BaseChunker):
    """
    Called "consecutive sim chunker" because we check the similarities of consecutive document embeddings (compare ith to i+1th document embedding).
    """

    encoder: SkipValidation[DenseEncoder]

    def __init__(
        self,
        encoder: DenseEncoder,
        splitter: BaseSplitter = RegexSplitter(),
        name: str = "consecutive_chunker",
        score_threshold: float = 0.45,
    ):
        super().__init__(name=name, encoder=encoder, splitter=splitter)
        self.score_threshold = score_threshold

    def _chunk(self, splits: List[Any], batch_size: int = 64) -> List[Chunk]:
        """Merge splits into chunks using semantic similarity.

        :param splits: splits to be merged into chunks.

        :return: list of chunks.
        """
        split_embeds: List[Any] = []
        num_splits = len(splits)
        for i in tqdm(range(0, num_splits, batch_size)):
            split_embeds.extend(self.encoder(splits[i : i + batch_size]))
        return self._chunk_embeddings(splits, split_embeds)

    async def _async_chunk(
        self, splits: List[Any], batch_size: int = 64
    ) -> List[Chunk]:
        """Merge splits into chunks using semantic similarity.

        :param splits: splits to be merged into chunks.

        :return: list of chunks.
        """
        split_embeds: List[Any] = []
        num_splits = len(splits)
        for i in tqdm(range(0, num_splits, batch_size)):
            split_embeds.extend(
                await acall_encoder(self.encoder, splits[i : i + batch_size])
            )
        return self._chunk_embeddings(splits, split_embeds)

    def _chunk_embeddings(
        self, splits: List[Any], split_embeds: List[Any]
    ) -> List[Chunk]:
        embeddings = np.asarray(split_embeds)
        # Release the temporary batch rows before allocating the normalized array.
        split_embeds.clear()
        norm_embeds = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Only adjacent rows can trigger a cut. Compute their dot products
        # directly instead of materializing the full pairwise similarity matrix.
        similarities = np.einsum("ij,ij->i", norm_embeds[:-1], norm_embeds[1:])
        chunks = []
        curr_split_start_idx = 0

        for idx, curr_sim_score in enumerate(tqdm(similarities), start=1):
            if curr_sim_score < self.score_threshold:
                chunks.append(
                    Chunk(
                        splits=splits[curr_split_start_idx:idx],
                        is_triggered=True,
                        triggered_score=curr_sim_score,
                    )
                )
                curr_split_start_idx = idx
        # append final chunk
        chunks.append(Chunk(splits=splits[curr_split_start_idx:]))
        self.chunks = chunks
        return chunks

    def __call__(self, docs: List[Any]) -> List[List[Chunk]]:
        """Split documents into smaller chunks based on semantic similarity.

        :param docs: list of text documents to be split, if only wanted to
            split a single document, pass it as a list with a single element.

        :return: list of list objects containing the chunks.
        """
        all_chunks = []
        for doc in docs:
            # split the document into sentences (if needed), keeping track of
            # where each split sits in it
            splits, spans = self._split_spans(doc)
            doc_chunks = self._chunk(splits)
            all_chunks.append(self._attach_spans(doc, spans, doc_chunks))
        return all_chunks

    async def acall(self, docs: List[Any]) -> List[List[Chunk]]:
        all_chunks = []
        for doc in docs:
            # split the document into sentences (if needed), keeping track of
            # where each split sits in it
            splits, spans = self._split_spans(doc)
            doc_chunks = await self._async_chunk(splits)
            all_chunks.append(self._attach_spans(doc, spans, doc_chunks))
        return all_chunks
