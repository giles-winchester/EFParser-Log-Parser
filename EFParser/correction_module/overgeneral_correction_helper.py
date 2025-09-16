import re
from collections import defaultdict

from EFParser.caching_module.parsing_cache import is_not_verb, is_words, \
    split_camel
from EFParser.utils.post_process import post_process_template

# Prevent LLM from treating normal words as variables for logs without similar examples
def restore_normal_words(log_template: str, log: str) -> str:
    wildcard = "(.*?)"
    regex_pattern = "^" + re.escape(log_template).replace(r"<\*>", wildcard) + "$"
    match = re.fullmatch(regex_pattern, log)

    if not match:
        return log_template

    idx = 1

    removed_wildcards = 0
    for matched in match.groups():
        if str.isalpha(matched):
            log_template = replace_nth_occurrence(log_template, "<*>", matched, idx - removed_wildcards)
            removed_wildcards += 1
        idx += 1

    return log_template

def find_all_over_general_equal_positions(text):
    positions = []
    start = 0
    pattern = re.compile(r'(?<=[ ,])<\*>\s*=\s*<\*>')

    while True:
        match = pattern.search(text, start)
        if not match:
            break
        positions.append(text[:match.start()].count("<*>") + 1)
        start = match.start() + 1
    return positions

def replace_nth_occurrence(text, old_substring, new_substring, n):

    if n <= 0:
        return text

    positions = []
    start = 0
    while True:
        pos = text.find(old_substring, start)
        if pos == -1:
            break
        positions.append(pos)
        start = pos + 1

    if n > len(positions):
        return text

    target_pos = positions[n - 1]

    before = text[:target_pos]
    after = text[target_pos + len(old_substring):]
    return before + new_substring + after

# Remove unmatched or extra brackets in the matched text, e.g., "(xxxxx or xxxxx)"
def fix_wrapper_over_general(log_template: str, log: str) -> str:
    pairs = {'(': ')', '[': ']', '<': '>'}
    reverse_pairs = {')': '(', ']': '[', '>': '<'}

    constant_parts = log_template.split("<*>")
    modified_template = []

    wildcard = "(.*?)"
    regex_pattern = "^" + re.escape(log_template).replace(r"<\*>", wildcard) + "$"
    match = re.fullmatch(regex_pattern, log)

    idx = 0

    for constant_part in constant_parts:
        modified_template.append(constant_part)
        if idx < len(match.groups()):
             if match.groups()[idx] and match.groups()[idx][0] in pairs and match.groups()[idx].count(pairs[match.groups()[idx][0]]) < match.groups()[idx].count(match.groups()[idx][0]):
                 modified_template.append(match.groups()[idx][0])
                 modified_template.append("<*>")
             else:
                 modified_template.append("<*>")
             if match.groups()[idx] and match.groups()[idx][-1] in reverse_pairs and match.groups()[idx].count(reverse_pairs[match.groups()[idx][-1]]) < match.groups()[idx].count(match.groups()[idx][-1]):
                 modified_template.append(match.groups()[idx][-1])
        idx += 1

    return "".join(modified_template)

def has_long_symbols_sequence(log: str, segment: str) -> bool:
    effective_length = len(log.replace(' ', ''))
    if effective_length == 0:
        return False

    symbol_runs = re.findall(r'[^A-Za-z0-9\s]+', segment)
    for run in symbol_runs:
        if len(run) >= effective_length / 2:
            return True
    return False

class OverGeneralCorrectionHelper:
    def __init__(self, is_functioning = True):
        super().__init__()
        self.is_functioning = is_functioning

    def check_over_general(self, log: str, log_template: str, len_examples: int) -> str:
        if not self.is_functioning:
            return log_template

        print("----------  start over-general check  ----------")

        if len(log_template.split()) == 1:
            print("----------  finish over-general check  ----------")
            print(f"template after check: {log_template}")
            return log_template

        wildcard = "(.*?)"
        regex_pattern = "^" + re.escape(log_template).replace(r"<\*>", wildcard) + "$"
        match = re.fullmatch(regex_pattern, log)

        if not match:
            print("----------  finish over-general check  ----------")
            print(f"template after check: {log_template}")
            return log_template

        original_template = log_template

        # Remove unmatched or extra brackets in the matched text, e.g., "(xxxxx or xxxxx)"
        log_template = fix_wrapper_over_general(log_template, log)

        # Treat single verbs as non-variables since they carry significant information,
        # are common among POS tags, and have fewer variations than nouns
        problematic_idx = defaultdict(str)
        idx = 1

        for matched in match.groups():

            not_upper_word = not matched.isupper()

            if not matched:
                is_verb = not is_not_verb(matched)
            else:
                is_verb = any(not is_not_verb(matched_part) for matched_part in matched.split())

            if not_upper_word and is_verb:
                problematic_idx[idx] = matched
            idx += 1

        removed_wildcards = 0
        for k, v in problematic_idx.items():
            log_template = replace_nth_occurrence(log_template, "<*>", v, k - removed_wildcards)
            removed_wildcards += 1

        # Do not treat the first token of a log as a variable if it is a normal word
        if log_template.count("<*>") > 1 and log_template.startswith('<*>') and len(match.groups()[0].split()) == 1 and any(is_words(token) for token in split_camel(match.groups()[0])):
            log_template = log_template.replace('<*>', match.groups()[0], 1)

        # Handle over-general "<*> = <*>" cases to remove meaningless variable assignments
        regex_pattern = "^" + re.escape(log_template).replace(r"<\*>", wildcard) + "$"
        match = re.fullmatch(regex_pattern, log)
        if match:
            removed_wildcards = 0
            for position in find_all_over_general_equal_positions(log_template):
                if match and re.search(r'\d', match.groups()[position - 1]):
                    continue
                log_template = replace_nth_occurrence(log_template, "<*>", match.groups()[position - 1],
                                                      position - removed_wildcards)
                removed_wildcards += 1

        # Prevent LLM from treating normal words as variables for logs without similar examples
        if len_examples == 0:
            log_template = restore_normal_words(log_template, log)

        # Prevent wildcard from matching overly long meaningless symbol sequences
        regex_pattern = "^" + re.escape(log_template).replace(r"<\*>", wildcard) + "$"
        match = re.fullmatch(regex_pattern, log)

        problematic_idx = defaultdict(str)
        idx = 1

        removed_wildcards = 0
        if match:
            for matched in match.groups():
                if has_long_symbols_sequence(log, matched):
                    problematic_idx[idx] = matched
                idx += 1

            for k, v in problematic_idx.items():
                log_template = replace_nth_occurrence(log_template, "<*>", v, k - removed_wildcards)
                removed_wildcards += 1

        log_template, result = post_process_template(log_template, [])

        if not result:
            print("----------  finish over-general check  ----------")
            print(f"template after check: {original_template}")
            return original_template

        print("----------  finish over-general check  ----------")
        print(f"template after check: {log_template}")
        return log_template