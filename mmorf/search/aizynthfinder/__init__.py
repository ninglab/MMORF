"""AiZynthFinder backend exposed through MMORF's ``BaseSearch`` interface."""

from pathlib import Path

from ..base import BaseSearch
from .search import MCTS
from .value_function_manager import ValueFunctionManager


class AiZynthFinder(BaseSearch):
    def __init__(self, config, value_fun_string="Synth()", restrictions=None,
                 output="output", stock=None, policy=None, filter_policy=None, **kwargs):
        super().__init__(**kwargs)
        try:
            from aizynthfinder.aizynthfinder import AiZynthFinder as NativeAiZynthFinder
        except ImportError as error:
            raise ImportError("Install aizynthfinder to use this search backend") from error
        config = Path(config)
        if not config.is_file():
            raise FileNotFoundError(f"AiZynthFinder configuration not found: {config}")

        self.finder = NativeAiZynthFinder(configfile=str(config))
        self.finder.stock.select(stock or self.finder.stock.items)
        self.finder.expansion_policy.select(policy or self.finder.expansion_policy.items[0])
        if filter_policy:
            self.finder.filter_policy.select(filter_policy)
        else:
            self.finder.filter_policy.select_all()
        self.vfm = ValueFunctionManager(value_fun_string)
        self.vfm.config = self.finder.config
        self.restrictions = restrictions or {
            "molecules": [], "specific_reactions": [],
            "reaction_templates": [], "max_depth": -1,
        }
        self.output = output
        self.player = None

    def __call__(self, mol, context=None, iteration_limit=500, top_n=5, start_iter=20, **kwargs):
        self.player = MCTS(
            mol, self.finder.stock, self.vfm, self.interrupt_mgr, self.output,
            restrictions=self.restrictions, task_context=context, starting_iterations=start_iter,
        )
        self.player.top_n = top_n
        success, route, _ = self.player.search(iteration_limit)
        self.restrictions = self.player.restrictions
        return route if success else None
