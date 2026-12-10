import itertools
import re
from array import array
from collections import defaultdict

from EFParser import config
from EFParser.caching_module.cache_bucket import compute_similarity
from EFParser.caching_module.cache_tree import message_split

def check_length(log: str) -> int:
    return len(log.split())

def check_special_characters(log: str) -> int:
    tokens = log.split()
    situation = 8
    for token in tokens:
        if '-' in token:
            situation = min(situation, 1)
        elif '(' in token:
            situation = min(situation, 2)
        elif '[' in token:
            situation = min(situation, 3)
        elif '=' in token:
            situation = min(situation, 4)
        elif '/' in token:
            situation = min(situation, 5)
        elif ':' in token:
            situation = min(situation, 6)
        elif '.' in token:
            situation = min(situation, 7)
    return situation

def check_normal_characters(log: str) -> int:
    tokens = message_split(log)
    situation = 4
    for token in tokens:
        if bool(re.search(r'[a-zA-Z]', token)) and bool(re.search(r'\d', token)):
            situation = min(situation, 1)
        elif not bool(re.search(r'[a-zA-Z]', token)) and bool(re.search(r'\d', token)):
            situation = min(situation, 2)
        elif bool(re.search(r'[a-zA-Z]', token)) and not bool(re.search(r'\d', token)):
            situation = min(situation, 3)
    return situation

def computer_group_similarity(candidates: list[str]) -> float:
    total_similarity = 0
    pair_count = 0

    for s1, s2 in itertools.combinations(candidates, 2):
        total_similarity += compute_similarity(s1, s2)
        pair_count += 1

    if pair_count != 0:
        return total_similarity/pair_count
    else:
        return 1

def replace_candidate(candidates: list[str], new_candidate: str) -> list[str]:
    curr_result = candidates.copy()
    curr_similarity = computer_group_similarity(candidates)

    for i in range(len(candidates)):
        test_candidates = candidates.copy()
        test_candidates[i] = new_candidate

        test_similarity = computer_group_similarity(test_candidates)
        if test_similarity < curr_similarity:
            curr_result = test_candidates
            curr_similarity = test_similarity

    return curr_result

class ExampleGenerate:
    def __init__(self):
        super().__init__()
        # Line indexes per (length, special-character type, character type, first token) key, 4 bytes
        # a line: the parse indexes every line of its input before parsing any.
        self.log_map = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: array("I")))))

    def add_new_log(self, log: str, idx: int):
        length = check_length(log)
        special_character_type = check_special_characters(log)
        normal_character_type = check_normal_characters(log)
        if str.isalpha(log.split()[0]):
            self.log_map[length][special_character_type][normal_character_type]["<First alpha>"].append(idx)
        else:
            self.log_map[length][special_character_type][normal_character_type]["<other logs>"].append(idx)

    # `log_store` maps a line index to its content (EFParser.log_store.LogStore).
    def get_examples(self, log: str, log_store) -> list[str]:
        length = check_length(log)
        special_character_type = check_special_characters(log)
        normal_character_type = check_normal_characters(log)

        final_candidates = []
        if str.isalpha(log.split()[0]):
            candidates = self.log_map[length][special_character_type][normal_character_type]["<First alpha>"]
        else:
            candidates = self.log_map[length][special_character_type][normal_character_type]["<other logs>"]

        stride = max(int(len(candidates)/config.max_search_times), 1)

        idx = 0

        while idx < len(candidates):
            candidate = log_store[int(candidates[idx])]
            idx += stride
            if log == candidate:
                continue
            else:
                if compute_similarity(log,
                                      candidate) >= config.demonstration_threshold and candidate not in final_candidates:

                    if len(final_candidates) < 3:
                        final_candidates.append(candidate)
                    else:
                        final_candidates = replace_candidate(final_candidates, candidate)

                    if len(final_candidates) == 3 and computer_group_similarity(
                            final_candidates) <= config.demonstration_stop_threshold:
                        break

        return final_candidates