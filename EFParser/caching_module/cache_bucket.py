import math
import re
from collections import defaultdict
from typing import Tuple

from EFParser.caching_module.cache_tree import message_split

# use Levenshtein algorithm(Token level)
def token_edit_distance(log_template1: str, log_template2: str) -> int:

    if len(log_template1.strip().split()) >= 3 and len(log_template2.strip().split()) >= 3:
        tokens1 = log_template1.strip().split()
        tokens2 = log_template2.strip().split()
    else:
        tokens1 = message_split(log_template1)
        tokens2 = message_split(log_template2)

    m, n = len(tokens1), len(tokens2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if tokens1[i - 1] == tokens2[j - 1]:
                cost = 0
            else:
                cost = 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[m][n]

def compute_similarity(log_template1: str, log_template2: str) -> float:

    edit_distance = token_edit_distance(log_template1, log_template2)

    if len(log_template1.strip().split()) >= 3 and len(log_template2.strip().split()) >= 3:
        return 1 - edit_distance/max(len(log_template1.split()), len(log_template2.split()))
    else:
        longest = max(len(message_split(log_template1)), len(message_split(log_template2)))
        if longest == 0:
            return similarity_without_tokens(log_template1, log_template2)
        return 1 - edit_distance/longest

# Backstop for two strings that both split into no tokens (e.g. "[" and "]"), where the
# edit-distance ratio would divide by zero: alike only if the same text.
def similarity_without_tokens(log_template1: str, log_template2: str) -> float:
    return 1.0 if log_template1.strip() == log_template2.strip() else 0.0

# Compute similarity only when the two templates have the same number of tokens.
# The comparison considers replacements only (ignores insertions/deletions).
# Used for manual template merge
def compute_similarity_only_replace(log_template1: str, log_template2: str) -> float:

    edit_distance = 0

    if len(log_template1.strip().split()) >= 3 and len(log_template2.strip().split()) >= 3:
        log_template1, log_template2 = log_template1.split(), log_template2.split()

        for part1, part2 in zip(log_template1, log_template2):
            if part1 != part2:
                edit_distance += 1

        return 1 - edit_distance / max(len(log_template1), len(log_template2))
    else:
        tokens1, tokens2 = message_split(log_template1), message_split(log_template2)
        if not tokens1 and not tokens2:
            return similarity_without_tokens(log_template1, log_template2)
        log_template1, log_template2 = tokens1, tokens2

        for part1, part2 in zip(log_template1, log_template2):
            if part1 != part2:
                edit_distance += 1

        return 1 - edit_distance / max(len(log_template1), len(log_template2))

# Given the length of a template and a similarity threshold,
# compute the possible length range of templates that can be considered similar.
def compute_possible_similar_length_range(template_length: int, threshold: float) -> Tuple[int, int]:

    shortest = math.ceil(threshold * template_length)
    longest = math.floor(template_length / threshold)

    return shortest, longest

class CacheBucket:

    def __init__(self):
        super().__init__()
        self.bucket = defaultdict(list)

    def add_template(self, log_template: str, log_id: int):
        self.bucket[len(log_template.split())].append((log_template, log_id))

    def delete_template(self, log_template: str, log_id: int):
        length = len(log_template.split())
        if length not in self.bucket:
            return
        for i, (tmpl, id_) in enumerate(self.bucket[length]):
            if tmpl == log_template and id_ == log_id:
                self.bucket[length].pop(i)
                return

    def get_related_template(self, log_template: str, threshold: float) -> list:

        shortest, longest = compute_possible_similar_length_range(len(log_template.split()), threshold)

        result = []

        for i in range(shortest, longest + 1):
            if i in self.bucket:
                result.extend(self.bucket[i])

        return result

    # For log template length > 3
    def find_most_similar_template(self, log_template: str, threshold: float) -> Tuple[str, int]:

        candidate_templates = self.get_related_template(log_template, threshold)

        max_similarity = 0

        similar_template = ""
        similar_index = -1

        for candidate_template in candidate_templates:

            curr_similarity = compute_similarity(candidate_template[0], log_template)

            # For equal similarity scores, prefer templates containing special characters (e.g., digits or '/').
            if curr_similarity > max_similarity or (curr_similarity == max_similarity and ((bool(re.search(r'\d', candidate_template[0]))) or '/' in candidate_template[0])):
                max_similarity = curr_similarity
                similar_template = candidate_template[0]
                similar_index = candidate_template[1]

        if max_similarity < threshold:
            return "", -1
        else:
            return similar_template, similar_index