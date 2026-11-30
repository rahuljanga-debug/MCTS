
import json
import math
import random
from dataclasses import dataclass, field

from .pipeline import (
    SEARCH_SPACE,
    PARAMETER_ORDER,
    validate_configuration,
    get_configuration_id,
    generate_all_configurations,
)


# =========================================================
# 1. MCTS NODE
# =========================================================

@dataclass
class MCTSNode:

    choices: dict
    depth: int
    parent: object = None
    action: object = None

    children: dict = field(default_factory=dict)

    visits: int = 0
    total_reward: float = 0.0

    untried_actions: list = field(default_factory=list)

    @property
    def average_reward(self):

        if self.visits == 0:
            return 0.0

        return self.total_reward / self.visits


# =========================================================
# 2. MONTE CARLO TREE SEARCH
# =========================================================

class MonteCarloTreeSearch:

    def __init__(
        self,
        evaluator,
        budget=50,
        exploration_constant=1.414,
        random_state=42,
        initial_history=None,
        on_evaluation=None,
    ):

        if budget < 1:
            raise ValueError("Budget must be at least 1.")

        self.evaluator = evaluator
        self.budget = budget
        self.exploration_constant = exploration_constant

        self.random = random.Random(random_state)

        self.on_evaluation = on_evaluation

        self.root = MCTSNode(
            choices={},
            depth=0,
            untried_actions=list(
                SEARCH_SPACE[PARAMETER_ORDER[0]]
            ),
        )

        self.evaluation_cache = {}

        self.history = list(initial_history or [])

        self.iteration_count = 0

        # Reuse completed evaluations when resuming.
        for record in self.history:

            configuration_id = record["configuration_id"]

            reward = float(
                record.get(
                    "reward",
                    record["macro_f1"]
                )
            )

            self.evaluation_cache[configuration_id] = {
                "configuration_id": configuration_id,
                "configuration": record["configuration"],
                "reward": reward,
                "details": record.get("details", {}),
            }

        if len(self.history) > self.budget:
            raise ValueError(
                "Completed evaluations exceed the requested budget."
            )

    # -----------------------------------------------------
    # CHECKPOINT CALLBACK
    # -----------------------------------------------------

    def notify_evaluation(self):

        if self.on_evaluation is not None:

            self.on_evaluation(self.history)

    # -----------------------------------------------------
    # UCT SCORE
    # -----------------------------------------------------

    def calculate_uct(self, child, parent):

        if child.visits == 0:
            return float("inf")

        exploitation = child.average_reward

        exploration = (
            self.exploration_constant
            * math.sqrt(
                math.log(max(parent.visits, 1))
                / child.visits
            )
        )

        return exploitation + exploration

    # -----------------------------------------------------
    # SELECTION AND EXPANSION
    # -----------------------------------------------------

    def select_and_expand(self):

        node = self.root

        path = [node]

        while node.depth < len(PARAMETER_ORDER):

            parameter = PARAMETER_ORDER[node.depth]

            # Expand an unexplored action.
            if node.untried_actions:

                action = self.random.choice(
                    node.untried_actions
                )

                node.untried_actions.remove(action)

                new_choices = dict(node.choices)

                new_choices[parameter] = action

                child_depth = node.depth + 1

                if child_depth < len(PARAMETER_ORDER):

                    next_parameter = PARAMETER_ORDER[
                        child_depth
                    ]

                    next_actions = list(
                        SEARCH_SPACE[next_parameter]
                    )

                else:

                    next_actions = []

                action_key = json.dumps(
                    action,
                    sort_keys=True,
                    default=list,
                )

                child = MCTSNode(
                    choices=new_choices,
                    depth=child_depth,
                    parent=node,
                    action=action,
                    untried_actions=next_actions,
                )

                node.children[action_key] = child

                path.append(child)

                return child, path

            # All actions expanded: select using UCT.
            if not node.children:
                return node, path

            node = max(
                node.children.values(),
                key=lambda child: self.calculate_uct(
                    child,
                    node,
                ),
            )

            path.append(node)

        return node, path

    # -----------------------------------------------------
    # ROLLOUT
    # -----------------------------------------------------

    def rollout(self, partial_choices):

        configuration = dict(partial_choices)

        for parameter in PARAMETER_ORDER:

            if parameter not in configuration:

                configuration[parameter] = self.random.choice(
                    SEARCH_SPACE[parameter]
                )

        validate_configuration(configuration)

        return configuration

    # -----------------------------------------------------
    # EVALUATE CONFIGURATION
    # -----------------------------------------------------

    def evaluate(self, configuration):

        configuration_id = get_configuration_id(
            configuration
        )

        # Reuse an already evaluated configuration.
        if configuration_id in self.evaluation_cache:

            return self.evaluation_cache[
                configuration_id
            ], False

        result = self.evaluator(configuration)

        if isinstance(result, dict):

            details = result

            reward = float(
                details["macro_f1"]
            )

        else:

            reward = float(result)

            details = {
                "reward": reward,
                "macro_f1": reward,
            }

        if not math.isfinite(reward):

            raise ValueError(
                "Evaluator returned a non-finite reward."
            )

        evaluation = {
            "configuration_id": configuration_id,
            "configuration": configuration,
            "reward": reward,
            "details": details,
        }

        self.evaluation_cache[
            configuration_id
        ] = evaluation

        return evaluation, True

    # -----------------------------------------------------
    # BACKPROPAGATION
    # -----------------------------------------------------

    def backpropagate(self, path, reward):

        for node in reversed(path):

            node.visits += 1

            node.total_reward += reward

    # -----------------------------------------------------
    # SAVE COMPLETED EVALUATION
    # -----------------------------------------------------

    def record_evaluation(
        self,
        evaluation,
        configuration,
        path,
    ):

        record = {

            "evaluation_number": len(self.history) + 1,

            "iteration": self.iteration_count,

            "configuration_id": evaluation[
                "configuration_id"
            ],

            "reward": evaluation["reward"],

            "macro_f1": evaluation["reward"],

            "configuration": configuration,

            "details": evaluation["details"],

            # Used for diagnostics and future tree reconstruction.
            "tree_path": [
                node.action
                for node in path[1:]
            ],
        }

        self.history.append(record)

        print(
            f"Evaluation "
            f"{len(self.history)}/{self.budget} | "
            f"Macro F1: {evaluation['reward']:.6f}"
        )

        # Save immediately after each successful evaluation.
        self.notify_evaluation()

    # -----------------------------------------------------
    # SEARCH
    # -----------------------------------------------------

    def search(self):

        print("\n========================================")
        print("MONTE CARLO TREE SEARCH")
        print("========================================")

        print("Search budget:", self.budget)

        completed = len(self.history)

        if completed:
            print("Previously completed evaluations:", completed)

        if completed >= self.budget:

            print("Requested budget is already completed.")

            return self.history

        max_iterations = max(
            self.budget * 100,
            1000,
        )

        while (
            len(self.history) < self.budget
            and self.iteration_count < max_iterations
        ):

            self.iteration_count += 1

            # 1. Selection and expansion.
            node, path = self.select_and_expand()

            # 2. Rollout.
            configuration = self.rollout(
                node.choices
            )

            # 3. Evaluation.
            evaluation, is_new = self.evaluate(
                configuration
            )

            reward = evaluation["reward"]

            # 4. Backpropagation.
            self.backpropagate(
                path,
                reward,
            )

            if is_new:

                self.record_evaluation(
                    evaluation,
                    configuration,
                    path,
                )

        # -------------------------------------------------
        # FALLBACK
        # -------------------------------------------------

        if len(self.history) < self.budget:

            print(
                "\nUsing unseen-configuration fallback "
                "to complete the evaluation budget."
            )

            all_configs = generate_all_configurations()

            unseen = [
                config
                for config in all_configs
                if get_configuration_id(config)
                not in self.evaluation_cache
            ]

            self.random.shuffle(unseen)

            for configuration in unseen:

                if len(self.history) >= self.budget:
                    break

                evaluation, is_new = self.evaluate(
                    configuration
                )

                if is_new:

                    # Fallback evaluations update root statistics.
                    self.backpropagate(
                        [self.root],
                        evaluation["reward"],
                    )

                    self.record_evaluation(
                        evaluation,
                        configuration,
                        [self.root],
                    )

        print("\nMCTS search finished.")

        print(
            "Completed evaluations:",
            len(self.history),
        )

        return self.history

    # -----------------------------------------------------
    # BEST CONFIGURATION
    # -----------------------------------------------------

    def get_best_result(self):

        if not self.history:
            return None

        return max(
            self.history,
            key=lambda item: item["reward"],
        )


# =========================================================
# 3. RANDOM SEARCH
# =========================================================

class RandomSearch:

    def __init__(
        self,
        evaluator,
        budget=50,
        random_state=42,
        initial_history=None,
        on_evaluation=None,
    ):

        if budget < 1:
            raise ValueError("Budget must be at least 1.")

        self.evaluator = evaluator

        self.budget = budget

        self.random_state = random_state

        self.random = random.Random(random_state)

        self.history = list(initial_history or [])

        self.on_evaluation = on_evaluation

        if len(self.history) > self.budget:
            raise ValueError(
                "Completed evaluations exceed the requested budget."
            )

    # -----------------------------------------------------
    # CHECKPOINT CALLBACK
    # -----------------------------------------------------

    def notify_evaluation(self):

        if self.on_evaluation is not None:

            self.on_evaluation(self.history)

    # -----------------------------------------------------
    # SEARCH
    # -----------------------------------------------------

    def search(self):

        print("\n========================================")
        print("RANDOM SEARCH")
        print("========================================")

        print("Search budget:", self.budget)

        if len(self.history):
            print(
                "Previously completed evaluations:",
                len(self.history),
            )

        if len(self.history) >= self.budget:

            print("Requested budget is already completed.")

            return self.history

        all_configs = generate_all_configurations()

        if self.budget > len(all_configs):

            raise ValueError(
                "Budget exceeds the search-space size."
            )

        # Same seed recreates the original random selection.
        selected_configs = self.random.sample(
            all_configs,
            self.budget,
        )

        seen = {
            record["configuration_id"]
            for record in self.history
        }

        for configuration in selected_configs:

            if len(self.history) >= self.budget:
                break

            validate_configuration(configuration)

            configuration_id = get_configuration_id(
                configuration
            )

            # Skip evaluations already completed before a crash.
            if configuration_id in seen:
                continue

            result = self.evaluator(configuration)

            if isinstance(result, dict):

                details = result

                reward = float(
                    details["macro_f1"]
                )

            else:

                reward = float(result)

                details = {
                    "reward": reward,
                    "macro_f1": reward,
                }

            if not math.isfinite(reward):

                raise ValueError(
                    "Evaluator returned a non-finite reward."
                )

            record = {

                "evaluation_number": len(self.history) + 1,

                "configuration_id": configuration_id,

                "reward": reward,

                "macro_f1": reward,

                "configuration": configuration,

                "details": details,
            }

            self.history.append(record)

            seen.add(configuration_id)

            print(
                f"Evaluation {len(self.history)}/{self.budget} | "
                f"Macro F1: {reward:.6f}"
            )

            # Save immediately after each successful evaluation.
            self.notify_evaluation()

        print("\nRandom Search finished.")

        print(
            "Completed evaluations:",
            len(self.history),
        )

        return self.history

    # -----------------------------------------------------
    # BEST CONFIGURATION
    # -----------------------------------------------------

    def get_best_result(self):

        if not self.history:
            return None

        return max(
            self.history,
            key=lambda item: item["reward"],
        )
