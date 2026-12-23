"""MMORF integration for AiZynthFinder's native MCTS implementation."""

import json

import numpy as np

from ..interrupt_manager import InterruptManager
from ...utils.canonicalize import canonicalize
from ...utils.template_matching import reaction_from_smiles
from rdkit.Chem import AllChem, rdChemReactions


class _RouteNode:
    """A lightweight MEEA-node-shaped view of an AiZynthFinder action path."""
    def __init__(self, reaction, parent=None, action_index=None, owner=None):
        self.reaction = reaction
        self.parent = parent
        self.action_index = action_index
        self.owner = owner
        self.depth = 0 if parent is None else parent.depth + 1

    def partial_route(self):
        route, current = [], self
        while current is not None:
            if current.reaction:
                route.append(current.reaction)
            current = current.parent
        return list(reversed(route))


class MCTS:
    def __init__(self, target_mol, known_mols, vfm, interrupt_mgr: InterruptManager,
                 output, restrictions=None, task_context=None, starting_iterations=20):
        self.target_mol = target_mol
        self.known_mols = known_mols
        self.vfm = vfm
        self.interrupt_mgr = interrupt_mgr
        self.output = output
        self.restrictions = restrictions or {"specific_reactions": [], "molecules": [], "max_depth": -1}
        self.task_context = task_context or ""
        self.feedback = ""
        self.rejected_routes = []
        self.route = None
        self.times = self.iterations = 0
        self.continue_iterations = starting_iterations
        self.next_node = None
        self.coordinator_memory = []
        self.tree = None
        self.restricted_nodes = []
        self._restricted_edges = {}
        self._applied_restrictions = None
        self.top_n = 5
        self._coordinate_selection = False

    def all_evaluate(self, *args, **kwargs):
        return self.vfm.all_evaluate(*args, **kwargs)

    def evaluate(self, *args, **kwargs):
        return self.vfm.evaluate(*args, **kwargs)

    def _make_tree(self):
        if self.tree is None:
            try:
                from aizynthfinder.search.mcts.search import MctsSearchTree
            except ImportError as error:
                raise ImportError("Install aizynthfinder to use this search backend") from error
            self.tree = MctsSearchTree(getattr(self.vfm, "config", self.vfm), self.target_mol)
            self.tree._mmorf_search = self
            node_class = type(self.tree.root)
            if not getattr(node_class, "_mmorf_restriction_filter", False):
                original_filter = node_class._filter_child_reaction

                def restriction_filter(node, action):
                    search = getattr(node.tree, "_mmorf_search", None)
                    if search is not None and search._action_is_restricted(node, action):
                        return True
                    return original_filter(node, action)

                node_class._filter_child_reaction = restriction_filter
                node_class._mmorf_restriction_filter = True
            if not getattr(node_class, "_mmorf_selection_filter", False):
                original_promising_child = node_class.promising_child

                def promising_child(node):
                    search = getattr(node.tree, "_mmorf_search", None)
                    if search is None:
                        return original_promising_child(node)
                    coordinate = search._coordinate_selection
                    search._coordinate_selection = False
                    return search._select_child(node, coordinate)

                node_class.promising_child = promising_child
                node_class._mmorf_selection_filter = True
        return self.tree

    def _tree_nodes(self):
        """Return the current tree nodes, bypassing AiZynthFinder's graph cache."""
        return list(self.tree.graph(recreate=True))

    def _restriction_fingerprint(self):
        return json.dumps(self.restrictions, sort_keys=True, default=str)

    def _apply_restrictions_if_changed(self):
        fingerprint = self._restriction_fingerprint()
        if fingerprint != self._applied_restrictions:
            self.revise_restrictions()
            self._applied_restrictions = fingerprint

    @staticmethod
    def _reaction_smiles(action):
        reaction = getattr(action, "reaction_smiles", None)
        if not callable(reaction):
            return reaction
        try:
            return reaction()
        except IndexError:
            # Uninstantiated actions can have no applicable reactant outcome.
            # AiZynthFinder will disable those normally if selected.
            return None

    def _route(self, node):
        return [self._reaction_smiles(action) for action in node.actions_to()]

    def _route_node(self, node, action=None, action_index=None):
        result = None
        for path_action in node.actions_to():
            result = _RouteNode(self._reaction_smiles(path_action), result)
        if action is not None:
            result = _RouteNode(self._reaction_smiles(action), result, action_index, node)
        return result

    def _selection_candidates(self, node):
        # This is AiZynthFinder's native stop condition.  Individual
        # zero/negative-valued children remain eligible because their U term
        # can still make them the best action.
        if not node._children_actions or not max(node._children_values) > 0:
            return []
        base_scores = node._children_q() + node._children_u()
        candidates = []
        for index, (action, base_score) in enumerate(zip(node._children_actions, base_scores)):
            if self._action_is_restricted(node, action):
                continue
            candidate = self._route_node(node, action, index)
            score = self.all_evaluate(float(base_score), candidate, self.output, force_compute=False)
            candidates.append((float(score), float(base_score), candidate))
        return sorted(candidates, key=lambda item: item[0], reverse=True)[:self.top_n]

    def _select_child(self, node, coordinate):
        candidates = self._selection_candidates(node)
        if not candidates:
            node.is_expanded = False
            node.is_expandable = False
            return None
        if coordinate:
            displayed = candidates[:self.top_n]
            context = self.task_context + ("\n" + self.feedback if self.feedback else "")
            allowed = self.interrupt_mgr.emit(
                "simulation_complete",
                value_fn_scores=[item[0] for item in displayed],
                original_scores=[item[1] for item in displayed],
                nodes=[item[2] for item in displayed],
                search=self,
                context=context,
            )
            if not allowed:
                self._apply_restrictions_if_changed()
                candidates = self._selection_candidates(node)
                if not candidates:
                    return None
            if isinstance(self.next_node, _RouteNode) and self.next_node.owner is node:
                selected = self.next_node
                self.next_node = None
                candidates = [item for item in candidates if item[2].action_index == selected.action_index] or candidates
        while candidates:
            best_score = candidates[0][0]
            tied = [item for item in candidates if item[0] == best_score]
            # Match AiZynthFinder's np.random.choice tie-breaking.  This is
            # crucial for an identity VFM to preserve native MCTS trajectories.
            selected_index = np.random.choice([item[2].action_index for item in tied])
            candidate = next(item[2] for item in tied if item[2].action_index == selected_index)
            child = node._select_child(candidate.action_index)
            if child is not None:
                return child
            candidates = self._selection_candidates(node)
        node.is_expanded = False
        node.is_expandable = False
        return None

    @staticmethod
    def _reaction_signature(reaction):
        if not reaction or ">>" not in reaction:
            return None
        reactants, product = reaction.split(">>", 1)
        try:
            return frozenset(canonicalize(smi) for smi in reactants.split(".") if smi), canonicalize(product)
        except Exception:
            return None

    def _reaction_is_restricted(self, reaction):
        if not reaction:
            return False
        signature = self._reaction_signature(reaction)
        for restricted in self.restrictions.get("specific_reactions", []):
            if signature is not None and signature == self._reaction_signature(restricted):
                return True
        molecules = set()
        if signature is not None:
            molecules.update(signature[0])
            molecules.add(signature[1])
        for molecule in self.restrictions.get("molecules", []):
            if canonicalize(molecule) in molecules:
                return True
        if ">>" not in reaction:
            return False
        reactants, product = reaction.split(">>", 1)
        for smarts in self.restrictions.get("reaction_templates", []):
            try:
                template = AllChem.ReactionFromSmarts(smarts)
                candidate = reaction_from_smiles(reactants, product)
                template.Initialize()
                candidate.Initialize()
                if rdChemReactions.HasReactionSubstructMatch(candidate, template):
                    return True
            except Exception:
                continue
        return False

    def _action_is_restricted(self, node, action):
        maximum_depth = self.restrictions.get("max_depth", -1)
        if maximum_depth > 0 and len(node.actions_to()) + 1 > maximum_depth:
            return True
        return self._reaction_is_restricted(self._reaction_smiles(action))

    def _is_restricted(self, node):
        route = self._route(node)
        if self.restrictions.get("max_depth", -1) > 0 and len(route) > self.restrictions["max_depth"]:
            return True
        return any(self._reaction_is_restricted(reaction) for reaction in route)

    def revise_restrictions(self):
        if self.tree is None:
            return
        # Restore edges first: a coordinator may have relaxed a restriction.
        for parent, index, value in self._restricted_edges.values():
            parent._children_values[index] = value
        self._restricted_edges.clear()
        self.restricted_nodes = []
        for node in self._tree_nodes():
            if node is not self.tree.root and self._is_restricted(node):
                self.restricted_nodes.append(node)
                parent = node.parent
                if parent is not None:
                    index = parent._children.index(node)
                    self._restricted_edges[(id(parent), index)] = (
                        parent, index, parent._children_values[index]
                    )
                    parent._disable_child(index)
            # AiZynthFinder expands lazily, so prune actions as soon as its
            # policy creates them, before they can be instantiated or selected.
            for index, action in enumerate(node._children_actions):
                if self._action_is_restricted(node, action):
                    self._restricted_edges[(id(node), index)] = (
                        node, index, node._children_values[index]
                    )
                    node._disable_child(index)

    def search(self, times):
        self.times = times
        tree = self._make_tree()
        while self.iterations < times:
            self._apply_restrictions_if_changed()
            # The first native selection in an iteration exposes the top-N
            # VFM-scored actions to MMORF; rollout remains native MCTS.
            self._coordinate_selection = True
            solved = tree.one_iteration()
            self.iterations += 1
            if solved:
                for node in self._tree_nodes():
                    if node is tree.root or not node.is_solved or self._is_restricted(node):
                        continue
                    route = self._route(node)
                    self.interrupt_mgr.emit("all_routes", route=route)
                    # Make the candidate available to a rejecting callback
                    # (RFAS uses the recent rejected routes to formulate its
                    # pruning request).  Remove it again if it is accepted.
                    rejected_route = {"reactions": route}
                    self.rejected_routes.append(rejected_route)
                    if self.interrupt_mgr.emit("route_found", node=node, route=route, search=self):
                        self.rejected_routes.pop()
                        self.route = route
                        return True, route, self.iterations
        return False, None, self.iterations
