"""Value-function adapter independent of the MEEA package."""

from ...utils.logger import Logger
from mmorf.value_functions import *  # noqa: F401,F403 - expressions use these names


class ValueFunctionManager:
    def __init__(self, value_fun):
        self.set_value_function(value_fun)

    def set_value_function(self, value_fun):
        self.value_fun = value_fun
        Logger.log("DEBUGGING>>> Evaluating value function: " + value_fun.strip())
        self.parsed_function = eval(value_fun.strip())
        self.parsed_function(
            reaction="C.C>>CC", v_orig=1.0, output="test_output", node=None,
            is_leaf=True, force_compute=True,
        )

    def evaluate(self, v_orig, reaction, output, node, is_leaf=False, force_compute=False):
        return self.parsed_function(
            reaction=reaction, v_orig=v_orig, output=output, node=node,
            is_leaf=is_leaf, force_compute=force_compute,
        )

    def all_evaluate(self, v_orig, node, output, force_compute=False):
        return self.evaluate(v_orig, node.reaction, output, node=node, force_compute=force_compute)
