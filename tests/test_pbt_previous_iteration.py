"""pbt.rank_by_previous_iteration: every member ranks the saves of the iteration before, so one
iteration replaces at most the worst group, whoever arrives first; what is compared, copied and
recorded then; and the default, where a member ranks the newest saves it finds. CPU only."""

import os

import pytest
import torch

from rl_games.common.pbt import PbtCfg, pbt_utils
from tests.test_pbt_decisions import decisions
from tests.test_pbt_liveness import age_yaml, owner
from tests.test_pbt_rule import (INTERVAL, LR, WORKSPACE, Algo, fresh_launch, iterate, observer,  # noqa: F401
                                 report, restart_pth)

# the objectives of a population of eight: 5, 1 and 3 are the top group, 6 and 2 the worst
VALUES = {0: 0.10, 1: 0.40, 2: -0.30, 3: 0.35, 4: 0.00, 5: 0.45, 6: -0.25, 7: 0.05}
# a worst group of two and a grace window of two iterations; no member is judged by the clock
SECTION = {"mutation": {LR: "mutate_float"}, "mutation_rate": 1.0, "replace_fraction_worst": 0.25,
           "replace_threshold_absolute": 0.02, "start_after": 2 * INTERVAL, "max_member_lag": 0}
# orders in which the members arrive at an iteration: two mixed ones, from the worst up, from the best down
ARRIVALS = [(0, 3, 6, 4, 2, 7, 1, 5), (7, 4, 1, 6, 5, 2, 0, 3), (2, 6, 4, 7, 0, 3, 1, 5), (5, 1, 3, 0, 7, 4, 6, 2)]


class Population:
    """Eight members in one workspace that run an iteration one after the other."""

    def __init__(self, train_dir, **pbt):
        self.train_dir, self.values = train_dir, dict(VALUES)
        self.members = {idx: observer(train_dir, idx, 8, **dict(SECTION, **pbt)) for idx in VALUES}
        self.algos = {idx: Algo(train_dir) for idx in VALUES}

    def report(self, iteration, without=()):
        """The saves of an iteration at which every member could be replaced and none was."""
        for idx, objective in self.values.items():
            if idx not in without:
                report(self.train_dir, idx, iteration, objective)

    def arrive(self, idx, iteration):
        """Member `idx` runs the iteration: its line in decisions.jsonl. When it is replaced, its
        grace window starts over, as in the restarted process."""
        obs, algo = self.members[idx], self.algos[idx]
        iterate(obs, algo, iteration, self.values[idx])
        line = decisions(self.train_dir, idx)[-1]
        if line["outcome"] in ("transfer", "self_mutation"):
            obs.restart_flag[0], obs.initial_frame = 0, algo.frame
        return line

    def play(self, iteration, arrivals=range(8)):
        """{member: its line}, in the order of arrival."""
        return {idx: self.arrive(idx, iteration) for idx in arrivals}


def replaced(lines):
    return sorted(idx for idx, line in lines.items() if line["outcome"] in ("transfer", "self_mutation"))


def test_the_option_is_true_or_false():
    assert PbtCfg().rank_by_previous_iteration is False
    with pytest.raises(ValueError, match="pbt.rank_by_previous_iteration"):
        PbtCfg(rank_by_previous_iteration="false")


# ---------------------------------------------------------------------------------------------
# the default: what a member ranks depends on when it arrives

def seen(lines):
    """[(member, outcome, the worst group it saw)] in the order of arrival."""
    assert not any("ranked_iteration" in line for line in lines.values())
    return [(idx, line["outcome"], line["worst"]) for idx, line in lines.items()]


class TestNewestSaves:

    def test_the_first_to_arrive_after_the_initial_delay_counts_as_the_worst(self, tmp_path):
        """The saves of the wait say `replaceable: false`. Member 0, the fourth best, arrives first: it is
        the only one that can be replaced. Five of eight are replaced."""
        population = Population(tmp_path, initial_delay=3 * INTERVAL)
        for iteration in (1, 2):
            population.play(iteration)
        assert seen(population.play(3, (0, 3, 6, 4, 2, 7, 1, 5))) == [
            (0, "transfer", [0]), (3, "kept", [3]), (6, "transfer", [3, 6]), (4, "transfer", [3, 4]),
            (2, "transfer", [3, 2]), (7, "transfer", [3, 7]), (1, "kept", [1, 3]), (5, "not_worst", [1, 3])]

    def test_after_a_replacement_the_next_one_up_counts_as_the_worst(self, tmp_path):
        """A replaced member's save says `replaceable: false`, so the next one up takes its place in the
        worst group, in the same iteration. Five of eight are replaced."""
        population = Population(tmp_path)
        population.report(1)
        assert seen(population.play(2, (2, 6, 4, 7, 0, 3, 1, 5))) == [
            (2, "transfer", [6, 2]), (6, "transfer", [4, 6]), (4, "transfer", [7, 4]), (7, "transfer", [0, 7]),
            (0, "transfer", [3, 0]), (3, "kept", [1, 3]), (1, "kept", [1, 3]), (5, "not_worst", [1, 3])]


# ---------------------------------------------------------------------------------------------
# the option: one iteration replaces at most the worst group

class TestPreviousIteration:

    @pytest.mark.parametrize("arrivals", ARRIVALS)
    def test_after_the_initial_delay_only_the_worst_two_are_replaced(self, tmp_path, arrivals):
        """One iteration later than by default: the last saves of the wait say `replaceable: false`."""
        population = Population(tmp_path, initial_delay=3 * INTERVAL, rank_by_previous_iteration=True)
        for iteration in (1, 2):
            population.play(iteration, arrivals)
        assert replaced(population.play(3, arrivals)) == []
        lines = population.play(4, arrivals)
        assert replaced(lines) == [2, 6] and all(line["worst"] == [6, 2] for line in lines.values())

    @pytest.mark.parametrize("arrivals", ARRIVALS)
    def test_a_later_iteration_replaces_only_the_worst_two(self, tmp_path, arrivals):
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1)
        lines = population.play(2, arrivals)
        assert replaced(lines) == [2, 6] and all(line["worst"] == [6, 2] for line in lines.values())

    def test_replaced_members_are_left_alone_and_the_next_worst_follow(self, tmp_path):
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1)
        assert replaced(population.play(2)) == [2, 6]
        lines = population.play(3)
        assert lines[2]["outcome"] == lines[6]["outcome"] == "grace" and replaced(lines) == [4, 7]

    def test_a_grace_window_counts_one_iteration_longer(self, tmp_path):
        """What counts is whether a member could be replaced at the iteration that is ranked. Member 2
        stays the worst: its grace window ends at iteration 4, and it is replaced again at 5."""
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1)
        outcomes = [population.play(iteration)[2]["outcome"] for iteration in (2, 3, 4, 5)]
        assert outcomes == ["transfer", "grace", "grace", "transfer"]

    @pytest.mark.parametrize("rule", ["dexpbt", "threshold"])
    def test_a_replaced_member_is_not_judged_by_its_save_from_before(self, tmp_path, rule):
        """Without a grace window of its own: the save of iteration 2 still shows the old network."""
        population = Population(tmp_path, start_after=0, replace_rule=rule, rank_by_previous_iteration=True)
        population.report(1)
        assert population.play(2)[2]["outcome"] == "transfer"
        assert population.play(3)[2]["outcome"] == "grace"

    def test_a_member_launched_again_waits_out_its_grace_window(self, tmp_path):
        """Its save from before the launch says `replaceable: true`."""
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1)
        population.members[2].initial_frame = INTERVAL
        assert population.arrive(2, 2)["outcome"] == "grace"

    @pytest.mark.parametrize("rule", ["dexpbt", "threshold"])
    def test_the_first_iteration_compares_nobody(self, tmp_path, rule):
        population = Population(tmp_path, start_after=0, replace_rule=rule, rank_by_previous_iteration=True)
        lines = population.play(1)
        assert {(line["outcome"], line["reported"]) for line in lines.values()} == {("too_few_reported", 0)}

    def test_the_threshold_rule_compares_one_band(self, tmp_path):
        """The objectives of iteration 1 have a mean of 0.10, whatever the members have saved since."""
        population = Population(tmp_path, replace_rule="threshold", threshold_abs=0.08,
                                rank_by_previous_iteration=True)
        population.report(1)
        population.values = {idx: -objective for idx, objective in VALUES.items()}
        lines = population.play(2)
        assert replaced(lines) == [2, 4, 6]
        for line in lines.values():
            assert (line["lower"], line["upper"]) == (pytest.approx(0.02), pytest.approx(0.18))


# ---------------------------------------------------------------------------------------------
# what is compared, copied and recorded

class TestWhatIsCompared:

    def test_the_ranking_goes_by_the_objectives_of_the_iteration_before(self, tmp_path):
        """Member 0 was the best and is the worst now: it stays, and member 2 is replaced."""
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.values[0] = 0.50
        population.report(1)
        population.values[0] = -0.90
        lines = population.play(2)
        assert lines[0]["outcome"] == "not_worst" and replaced(lines) == [2, 6]
        assert lines[2]["best"] == [0, 5, 1]

    def test_the_lead_counts_from_the_members_own_objective_there(self, tmp_path):
        """Member 2 has improved since, but not up to the top group."""
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1)
        population.values[2] = 0.30
        line = population.arrive(2, 2)
        assert line["outcome"] == "transfer"
        assert line["lead"] == pytest.approx({5: 0.45, 1: 0.40, 3: 0.35}[line["candidate"]] + 0.30)

    def test_a_member_that_was_in_the_top_group_is_kept(self, tmp_path):
        """Only 0, 1, 3 and 5 can be replaced: member 3 is in the top group and in the worst group. It
        has lost a little since, and its best objective of this iteration misses the top group."""
        population = Population(tmp_path, rank_by_previous_iteration=True)
        for idx, objective in VALUES.items():
            report(tmp_path, idx, 1, objective, replaceable=idx in (0, 1, 3, 5))
        population.values[3] = 0.30
        line = population.arrive(3, 2)
        assert line["worst"] == [3, 0] and line["best"] == [5, 1, 3]
        assert (line["outcome"], line["best_in_iteration"]) == ("kept", 0.35)

    def test_a_member_that_has_caught_up_since_is_kept(self, tmp_path):
        """The worst of iteration 1 is now where the top group was then: a copy could bring it little."""
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1)
        population.values[2] = 0.36
        line = population.arrive(2, 2)
        assert (line["outcome"], line["best_in_iteration"], line["ranked_objective"]) == ("kept", 0.36, -0.30)

    def test_decision_lines_name_the_ranked_iteration(self, tmp_path):
        """`objective` is the member's newest; `worst`, `best` and `lead` go with `ranked_objective`."""
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1)
        population.values[2] = 0.30
        line = population.arrive(2, 2)
        assert (line["objective"], line["ranked_iteration"], line["ranked_objective"]) == (0.30, 1, -0.30)

    def test_the_learners_history_holds_the_compared_objectives(self, tmp_path):
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1)
        population.values = {idx: objective - 0.01 for idx, objective in VALUES.items()}
        line = population.play(2)[2]
        [entry] = torch.load(restart_pth(tmp_path, 2), weights_only=False)["pbt_history"]
        assert (entry["objective"], entry["source_objective"]) == (-0.30, VALUES[line["source"]])

    @pytest.mark.parametrize("rule", ["dexpbt", "threshold"])
    def test_a_member_without_an_earlier_save_keeps_training(self, tmp_path, rule):
        """The worst member's first objective came an iteration late: it has nothing to compare yet."""
        population = Population(tmp_path, replace_rule=rule, rank_by_previous_iteration=True)
        population.report(1, without=(2,))
        line = population.arrive(2, 2)
        assert line["outcome"] == "not_worst" and line["ranked_objective"] is None

    @pytest.mark.parametrize("member0, worst", [(0.10, [6, 2]), (-0.50, [4, 6])])
    def test_a_slow_member_is_compared_at_its_own_iteration(self, tmp_path, member0, worst):
        """Member 2 is still at iteration 1 when member 0 decides at 4. It holds a place in the worst
        group when it was below member 0 there, and leaves it to the next one up when it was not."""
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.values[0] = member0
        population.report(1)
        population.values[0] = VALUES[0]
        for iteration in (2, 3):
            population.report(iteration, without=(2,))
        assert population.arrive(0, 4)["worst"] == worst

    def test_members_that_skip_iterations_are_replaced_too(self, tmp_path):
        """Episodes of three intervals: at iteration 4 everybody's last save is the one of iteration 1."""
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1)
        assert replaced(population.play(4)) == [2, 6]

    def test_a_member_that_skipped_one_iteration_ranks_like_everybody(self, tmp_path):
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1)
        population.report(2, without=(2,))
        lines = population.play(3)
        assert replaced(lines) == [2, 6]
        assert all((line["ranked_iteration"], line["worst"]) == (2, [6, 2]) for line in lines.values())

    @pytest.mark.parametrize("rule", ["dexpbt", "threshold"])
    def test_a_member_that_skipped_iterations_ranks_those_of_its_last_one(self, tmp_path, rule):
        """Only 0 and 2 did, and everybody else has improved since. Member 2 was one of the worst at
        iteration 1, member 0 was not."""
        population = Population(tmp_path, replace_rule=rule, threshold_abs=0.15, rank_by_previous_iteration=True)
        population.report(1)
        population.values = {idx: objective + (idx not in (0, 2)) for idx, objective in VALUES.items()}
        for iteration in (2, 3):
            population.report(iteration, without=(0, 2))
        lines = population.play(4, (0, 2))
        assert [lines[idx]["outcome"] for idx in (0, 2)] == ["not_worst", "transfer"]
        assert lines[0]["ranked_iteration"] == lines[2]["ranked_iteration"] == 1

    def test_a_member_that_went_silent_is_left_out(self, tmp_path):
        """Member 5, the best, has shown no sign of life for an hour, ten minutes are allowed."""
        population = Population(tmp_path, max_member_lag=10, rank_by_previous_iteration=True)
        population.report(1)
        age_yaml(tmp_path, 5, 1, 3600)
        owner(tmp_path, 5, heartbeat_age=3600)
        population.members[2]._iteration_seconds.append(60.0)
        assert population.arrive(2, 2)["best"] == [1, 3, 0]

    def test_members_without_the_option_are_left_out(self, tmp_path):
        """It is a population setting: 1 and 5, the best, run without it, and nobody takes their network."""
        population = Population(tmp_path, start_after=0, rank_by_previous_iteration=True)
        for idx in (1, 5):
            population.members[idx] = observer(tmp_path, idx, 8, **dict(SECTION, start_after=0))
        population.play(1)
        lines = population.play(2, (0, 2, 3, 4, 6, 7))
        assert replaced(lines) == [2, 6] and lines[2]["best"] == lines[6]["best"] == [3, 0, 7]

    def test_a_member_that_left_the_population_since_is_no_donor(self, tmp_path):
        """Member 5, the best at iteration 1, was started again without the option and saved iteration 2 so:
        the network that would be copied is that one."""
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1)
        population.members[5] = observer(tmp_path, 5, 8, **SECTION)
        lines = population.play(2, (5, 0, 1, 2, 3, 4, 6, 7))
        assert replaced(lines) == [2, 6] and lines[2]["best"] == lines[6]["best"] == [1, 3, 0]

    def test_a_save_from_before_a_member_joined_is_not_ranked(self, tmp_path):
        """Member 5, the best, ran without the option at iteration 1 and with it since."""
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1, without=(5,))
        joined, population.members[5] = population.members[5], observer(tmp_path, 5, 8, **SECTION)
        population.arrive(5, 1)
        population.members[5] = joined
        lines = population.play(2, (5, 0, 1, 2, 3, 4, 6, 7))
        assert replaced(lines) == [2, 6] and lines[2]["best"] == lines[6]["best"] == [1, 3, 0]

    def test_the_donors_newest_checkpoint_is_copied(self, tmp_path):
        """The ranking is an iteration old, the network is not."""
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1)
        for idx, algo in population.algos.items():              # weights that say whose they are, and from when
            algo.get_full_state_weights = lambda idx=idx, algo=algo: {
                "model": torch.tensor([float(idx), float(algo.frame // INTERVAL)])}
        lines = population.play(2, (5, 1, 3, 0, 7, 4, 6, 2))
        for idx in (2, 6):
            state = torch.load(restart_pth(tmp_path, idx), weights_only=False)
            assert state["model"].tolist() == [lines[idx]["source"], 2]

    def test_the_population_best_is_recorded_with_its_newest_objective(self, tmp_path):
        population = Population(tmp_path, rank_by_previous_iteration=True)
        population.report(1)
        population.values[5] = 0.60
        population.play(2)
        best = pbt_utils.population_best(os.path.join(tmp_path, WORKSPACE))
        assert (best["policy_idx"], best["iteration"], best["true_objective"]) == (5, 2, 0.60)

    def test_a_first_save_between_the_two_reads_is_not_ranked(self, tmp_path, monkeypatch):
        """Member 5, the best, saves for the first time while member 2 reads the workspace. Whoever member
        2 ranks must have a save it can copy."""
        population = Population(tmp_path, replace_fraction_best=0.125, rank_by_previous_iteration=True)
        population.report(1, without=(5,))
        load, reads = pbt_utils.load_pbt_ckpts, []

        def load_then_report(*args):
            ckpts = load(*args)
            if not reads:
                report(tmp_path, 5, 1, VALUES[5])
            reads.append(args)
            return ckpts

        monkeypatch.setattr(pbt_utils, "load_pbt_ckpts", load_then_report)
        line = population.arrive(2, 2)
        assert len(reads) == 2 and (line["outcome"], line["source"]) == ("transfer", 1)

    def test_a_member_whose_saves_are_gone_at_the_second_read_is_not_ranked(self, tmp_path, monkeypatch):
        """Member 5, the best, starts over in its old folder (reuse_workspace) while member 2 reads."""
        population = Population(tmp_path, replace_fraction_best=0.125, rank_by_previous_iteration=True)
        population.report(1)
        load, reads = pbt_utils.load_pbt_ckpts, []

        def load_then_delete(*args):
            ckpts = load(*args)
            reads.append(args)
            pbt_utils.remove_iterations_above(os.path.join(tmp_path, WORKSPACE, "005"), 0)
            return ckpts

        monkeypatch.setattr(pbt_utils, "load_pbt_ckpts", load_then_delete)
        line = population.arrive(2, 2)
        assert len(reads) == 2 and (line["outcome"], line["source"]) == ("transfer", 1)

    @pytest.mark.parametrize("force, iteration, source", [("self", 1, 2), ("self", 2, 2), ("best", 1, 5),
                                                          ("donor:5", 1, 5)])
    def test_a_forced_outcome_needs_no_earlier_save(self, tmp_path, force, iteration, source):
        """pbt.force_outcome takes the rule's place at every iteration. Member 2 saves for the first time,
        at the iteration of the others' saves or at the next."""
        population = Population(tmp_path, start_after=0, force_outcome=force, rank_by_previous_iteration=True)
        population.report(1, without=(2,))
        assert population.arrive(2, iteration)["source"] == source
