"""Game task prompt templates.

The grid-chase controller implementation lives in :mod:`airdrive.grid_chase`;
this module keeps the prompt snippet and the public helper export stable for
the Pi harness and ControllerAPI.
"""

from .grid_chase import (
    GRID_CHASE_TEMPLATE,
    _head_from_eyes,
    run_grid_chase,
)

__all__ = ["GRID_CHASE_TEMPLATE", "_head_from_eyes", "run_grid_chase"]
