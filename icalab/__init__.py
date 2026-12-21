"""icalab: blind source separation and ICA from first principles in NumPy."""
from .fastica import fastica
from .infomax import infomax
from .jade import cumulant_tensor, jade
from .jointdiag import joint_diagonalize, off_diagonal_mass
from .metrics import (align_sources, amari_index, excess_kurtosis, hungarian,
                      match_sources, negentropy_logcosh)
from .preprocessing import Whitener, whiten
from .result import ICAResult
from .sobi import amuse, lagged_covariance, sobi

METHODS = {
    "fastica": lambda X, **kw: fastica(X, algorithm="symmetric", **kw),
    "fastica-deflation": lambda X, **kw: fastica(X, algorithm="deflation", **kw),
    "infomax": lambda X, **kw: infomax(X, **kw),
    "jade": lambda X, **kw: jade(X, **kw),
    "amuse": lambda X, **kw: amuse(X, **kw),
    "sobi": lambda X, **kw: sobi(X, **kw),
}

__all__ = [
    "fastica", "infomax", "jade", "amuse", "sobi", "whiten", "Whitener",
    "ICAResult", "joint_diagonalize", "off_diagonal_mass", "cumulant_tensor",
    "lagged_covariance", "amari_index", "match_sources", "align_sources",
    "hungarian", "excess_kurtosis", "negentropy_logcosh", "METHODS",
]
__version__ = "1.0.0"
