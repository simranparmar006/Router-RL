import pandas as pd

MODEL_COSTS = {
    "qwen06b": 6,
    "ministral8b": 8,
    "qwen30ba3b": 30,
    "qwen30b_instruct": 30,
}

ACTIONS = ["qwen06b", "ministral8b", "qwen30ba3b", "qwen30b_instruct", "skip"]

class RoutingState:
    def __init__(self, difficulty, remaining_budget, queries_remaining):
        self.difficulty = difficulty
        self.remaining_budget = remaining_budget
        self.queries_remaining = queries_remaining

    def to_discrete_key(self):
        
        if self.queries_remaining > 0:
            budget_per_query = self.remaining_budget / self.queries_remaining
        else:
            budget_per_query = 0.0

        
        if budget_per_query < 10:
            budget_level = "low"
        elif budget_per_query < 25:
            budget_level = "medium"
        else:
            budget_level = "high"

        return (budget_level, self.difficulty)


class RoutingEnvironment:
    def __init__(self, dataframe, total_budget=10000):
        self.df = dataframe
        self.total_budget = total_budget
        self.remaining_budget = 0
        self.current_index = 0
        self.query_order = []
        self.quality_history = []

    def reset(self):
        self.remaining_budget = self.total_budget
        self.current_index = 0
        self.quality_history = []
        self.query_order = list(range(len(self.df)))
        return self._current_state()

    def _current_state(self):
        row_index = self.query_order[self.current_index]
        row = self.df.iloc[row_index]
        queries_left = len(self.query_order) - self.current_index

        return RoutingState(
            difficulty=int(row["difficulty"]),
            remaining_budget=self.remaining_budget,
            queries_remaining=queries_left,
        )

    def step(self, action):
        row_index = self.query_order[self.current_index]
        row = self.df.iloc[row_index]

        if action == "skip":
            quality = 0.0
            cost = 0
        else:
            quality = row[action + "_score"]
            cost = MODEL_COSTS[action]

        if cost > self.remaining_budget:
            reward = -50.0
        else:
            reward = quality - 0.01 * cost

        self.remaining_budget -= cost
        self.quality_history.append(quality)
        self.current_index += 1

        done = False
        if self.current_index >= len(self.query_order) or self.remaining_budget <= 0:
            done = True

        next_state = None if done else self._current_state()
        info = {"quality": quality, "cost": cost}
        return next_state, reward, done, info

    def episode_summary(self):
        answered = sum(1 for q in self.quality_history if q > 0)
        total_quality = sum(self.quality_history)
        avg_quality = total_quality / len(self.quality_history) if self.quality_history else 0.0

        return {
            "queries_answered": answered,
            "total_queries": len(self.query_order),
            "avg_quality": avg_quality,
            "budget_used": self.total_budget - self.remaining_budget,
        }