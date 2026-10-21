"""Opt-in improvements to the FMRec pool-LLM path.

Every option defaults to the original behaviour, so runs without these flags
reproduce the earlier results exactly.
"""
import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class PoolOptions:
    # How a selected lesson is written into the ranking prompt.
    #   legacy:   the stored factual sentence, cut to 55 words / 220 chars
    #   contrast: "chose Y, but the ranker had picked Z" first, short titles
    #   rule_first: reflection rule, then the stored sentence (220 chars total)
    lesson_render: str = "legacy"
    lesson_title_words: int = 10
    lesson_prefix_items: int = 1
    # Explain to the ranker what memory facts are, label own vs similar-user
    # lessons, and list the candidates the selector tied each lesson to.
    memory_guidance: bool = False
    # Point out when a similar user's chosen item is a current candidate, and
    # never present a current candidate as another user's wrong pick.
    cf_candidate_hint: bool = False
    # Fill empty selector slots up to L: "relevance" uses the selector's own
    # below-threshold picks, "relevance_coverage" then falls back to term coverage.
    selector_backfill: str = "none"
    # Shorter selector input rows (no repeated titles, contrast-first text).
    compact_selector_prompt: bool = False
    # Ask for 0-100 scores instead of 0.0-1.0 to reduce tied top scores.
    score_scale: int = 1
    # Memory build: profile from the last N training items (0 = original, the
    # same last max_positive_interactions items the ranking prompt already shows).
    profile_history_items: int = 0
    # Memory build: one LLM reflection per stored failure, adding an
    # attribute-level rule to the factual lesson (paper Eq. 3).
    reflection_lessons: bool = False
    # Test split: show the validation item as the most recent history item
    # (standard leave-one-out; the val split is unaffected).
    history_include_val: bool = False
    # Combine LLM scores with the LightGCN user-item score:
    #   lgcn_tiebreak: break equal LLM scores by LightGCN instead of candidate order
    #   lgcn_fusion:   (1 - alpha) * LLM score + alpha * min-max LightGCN score
    rank_prior: str = "none"
    rank_prior_alpha: float = 0.2
    # Add the k lessons (any user) whose chosen item is closest to a candidate.
    candidate_lessons: int = 0
    # Add the profiles of the k most similar users to the ranking prompt.
    neighbor_profiles: int = 0
    # Ranking prompt: list the selected lessons in two groups, the target user's own lessons (R_self)
    # and similar users' lessons (R_nbr), instead of one flat list (paper Eq. 9).
    split_lessons_by_source: bool = False
    # Seed of --memory_selector random (uniform choice of L lessons from the pool).
    selection_seed: int = 2027

    @property
    def structured_lessons(self) -> bool:
        return self.lesson_render != "legacy" or self.memory_guidance or self.cf_candidate_hint

    @property
    def custom_ranking_prompt(self) -> bool:
        return self.structured_lessons or self.score_scale != 1

    def run_tag(self) -> str:
        tag = ""
        if self.lesson_render != "legacy":
            tag += f"_lr{self.lesson_render[:3]}{self.lesson_title_words}p{self.lesson_prefix_items}"
        if self.memory_guidance:
            tag += "_mg1"
        if self.cf_candidate_hint:
            tag += "_cfh1"
        if self.selector_backfill != "none":
            tag += {"relevance": "_bfrel", "relevance_coverage": "_bfrelcov"}[self.selector_backfill]
        if self.compact_selector_prompt:
            tag += "_csp1"
        if self.score_scale != 1:
            tag += f"_ss{self.score_scale}"
        if self.profile_history_items:
            tag += f"_ph{self.profile_history_items}"
        if self.reflection_lessons:
            tag += "_refl1"
        if self.history_include_val:
            tag += "_hv1"
        if self.rank_prior == "lgcn_tiebreak":
            tag += "_rptb"
        elif self.rank_prior == "lgcn_fusion":
            tag += f"_rpf{self.rank_prior_alpha:g}"
        if self.candidate_lessons:
            tag += f"_cl{self.candidate_lessons}"
        if self.neighbor_profiles:
            tag += f"_np{self.neighbor_profiles}"
        if self.split_lessons_by_source:
            tag += "_split1"
        if self.selection_seed != 2027:
            tag += f"_ss{self.selection_seed}"
        return tag

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "PoolOptions":
        return cls(
            lesson_render=args.lesson_render,
            lesson_title_words=args.lesson_title_words,
            lesson_prefix_items=args.lesson_prefix_items,
            memory_guidance=args.memory_guidance,
            cf_candidate_hint=args.cf_candidate_hint,
            selector_backfill=args.memory_selector_backfill,
            compact_selector_prompt=args.compact_selector_prompt,
            score_scale=args.score_scale,
            profile_history_items=args.profile_history_items,
            reflection_lessons=args.reflection_lessons,
            history_include_val=args.history_include_val,
            rank_prior=args.rank_prior,
            rank_prior_alpha=args.rank_prior_alpha,
            candidate_lessons=args.candidate_lessons,
            neighbor_profiles=args.neighbor_profiles,
            split_lessons_by_source=args.split_lessons_by_source,
            selection_seed=args.selection_seed,
        )


def add_pool_option_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("pool-LLM improvements (all off by default)")
    g.add_argument("--lesson_render", type=str, default="legacy", choices=["legacy", "contrast", "rule_first"])
    g.add_argument("--lesson_title_words", type=int, default=10)
    g.add_argument("--lesson_prefix_items", type=int, default=1)
    g.add_argument("--memory_guidance", action="store_true", default=False)
    g.add_argument("--cf_candidate_hint", action="store_true", default=False)
    g.add_argument("--memory_selector_backfill", type=str, default="none",
                   choices=["none", "relevance", "relevance_coverage"])
    g.add_argument("--compact_selector_prompt", action="store_true", default=False)
    g.add_argument("--score_scale", type=int, default=1, choices=[1, 100])
    g.add_argument("--profile_history_items", type=int, default=0)
    g.add_argument("--reflection_lessons", action="store_true", default=False)
    g.add_argument("--history_include_val", action="store_true", default=False)
    g.add_argument("--rank_prior", type=str, default="none", choices=["none", "lgcn_tiebreak", "lgcn_fusion"])
    g.add_argument("--rank_prior_alpha", type=float, default=0.2)
    g.add_argument("--candidate_lessons", type=int, default=0)
    g.add_argument("--neighbor_profiles", type=int, default=0)
    g.add_argument("--split_lessons_by_source", action="store_true", default=False)
    g.add_argument("--selection_seed", type=int, default=2027)
