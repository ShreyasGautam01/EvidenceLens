"""Exception hierarchy for EvidenceLens.

All expected failures derive from :class:`EvidenceLensError` so the CLI and
API can distinguish them from programming errors.
"""

from __future__ import annotations


class EvidenceLensError(Exception):
    """Base class for all expected EvidenceLens failures."""


class ConfigError(EvidenceLensError):
    """Invalid or unusable configuration."""


class StoreError(EvidenceLensError):
    """Storage layer failure."""


class MigrationError(StoreError):
    """A schema migration could not be applied."""


class IngestionError(EvidenceLensError):
    """A document could not be parsed or normalized."""


class IndexingError(EvidenceLensError):
    """Chunking, embedding or index maintenance failed."""


class EvaluationError(EvidenceLensError):
    """An evaluation dataset or run is invalid."""


class RetrievalError(EvidenceLensError):
    """Retrieval pipeline failure."""


class GenerationError(EvidenceLensError):
    """Answer generation failure."""


class VerificationError(EvidenceLensError):
    """Claim verification failure."""


class ConversationError(EvidenceLensError):
    """A conversation could not be resolved or updated."""
