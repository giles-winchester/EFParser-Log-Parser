import re
import textwrap
from collections import defaultdict
from typing import Tuple

from openai import OpenAI
import stanza
import spacy_stanza

from EFParser import config
from EFParser.caching_module.cache_bucket import CacheBucket, compute_similarity_only_replace
from EFParser.caching_module.cache_tree import CacheTree
from EFParser.correction_module.format_correction_helper import FormatCorrectionHelper, check_match_simply
from EFParser.utils.post_process import post_process_template

stanza.download("en")
nlp = spacy_stanza.load_pipeline("en")

def extract_template_from_response(response_text: str) -> str:
    llm_output_template = re.search(r'Generalized Template:(.*)', response_text, flags=re.IGNORECASE)
    if llm_output_template:
        return llm_output_template.group(1).strip()
    return response_text.strip()

# Merge templates fully or partially by checking token types at each position
def manual_merge_two_templates(log_template1: str, log_template2: str) -> Tuple[str, str]:

    merged_template1, merged_template2 = [], []

    log_template1, log_template2 = log_template1.split(), log_template2.split()

    for part1, part2 in zip(log_template1, log_template2):
        if part1 == part2 or not check_whether_corresponding_tokens_need_merge([part1], [part2], " ".join(log_template1), " ".join(log_template2)):
            merged_template1.append(part1)
            merged_template2.append(part2)
        else:
            # Keep the longest common part to avoid merging unnecessary constants
            # Skip preserving if the common part is too short or looks like a file path.
            longest_common = longest_common_substring(part1, part2)
            if len(longest_common) <= 2 or '/' in longest_common[1:-1]:
                merged_template1.append("<*>")
                merged_template2.append("<*>")
            else:
                final_merged = longest_common
                if not part1.startswith(longest_common) or not part2.startswith(longest_common):
                    final_merged = "<*>" + final_merged
                if not part1.endswith(longest_common) or not part2.endswith(longest_common):
                    final_merged = final_merged + "<*>"
                merged_template1.append(final_merged)
                merged_template2.append(final_merged)
    return " ".join(merged_template1), " ".join(merged_template2)

def longest_common_substring(s1: str, s2: str) -> str:
    m, n = len(s1), len(s2)
    max_len = 0
    end_pos = 0
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m):
        for j in range(n):
            if s1[i] == s2[j]:
                dp[i + 1][j + 1] = dp[i][j] + 1
                if dp[i + 1][j + 1] > max_len:
                    max_len = dp[i + 1][j + 1]
                    end_pos = i + 1

    return s1[end_pos - max_len:end_pos]

# Do not merge if tokens contain different special symbols (may indicate different types)
def has_different_symbols(s1: str, s2: str) -> bool:
    pattern = re.compile(r'[^a-zA-Z0-9,._\-\s]')
    symbols1 = set(pattern.findall(s1))
    symbols2 = set(pattern.findall(s2))

    return symbols1 != symbols2

def check_template_too_general(merged_template: str, log_template1: str, log_template2: str) -> str:

    wildcard = "(.*?)"
    regex_pattern = "^" + re.escape(merged_template).replace(r"<\*>", wildcard) + "$"
    match_result1 = re.fullmatch(regex_pattern, log_template1)
    match_result2 = re.fullmatch(regex_pattern, log_template2)

    if not match_result1 or not match_result2:
        return merged_template

    wildcard_parts = []
    for m1_parts, m2_parts in zip(match_result1.groups(), match_result2.groups()):
        if m1_parts == m2_parts:
            wildcard_parts.append(m1_parts)
            continue

        shared_prefix = []
        shared_suffix = []

        m1_parts = m1_parts.split()
        m2_parts = m2_parts.split()
        min_len = min(len(m1_parts), len(m2_parts))

        i= 0
        while i < min_len and m1_parts[i] == m2_parts[i]:
            shared_prefix.append(m1_parts[i])
            i += 1

        j1, j2 = len(m1_parts) - 1, len(m2_parts) -1
        while j1 >= i and j2 >= i and m1_parts[j1] == m2_parts[j2]:
            shared_suffix.insert(0, m1_parts[j1])
            j1 -= 1
            j2 -= 1

        if not shared_prefix:
            shared_prefix = " ".join(shared_prefix)
        else:
            shared_prefix = ""

        if not shared_suffix:
            shared_suffix = " ".join(shared_suffix)
        else:
            shared_suffix = ""

        wildcard_parts.append(shared_prefix + "<*>" + shared_suffix)

    merged_templates = merged_template.split("<*>")

    corrected_templates = ""

    for i in range(len(wildcard_parts)):
        corrected_templates += merged_templates[i] + wildcard_parts[i]
    corrected_templates += merged_templates[-1]

    return corrected_templates

def is_pure_english(s):
    return not bool(re.search(r'[0-9/=]', s))

def is_not_verb(s):
    s = s.lower()
    if bool(re.search(r'\d', s)):
        return True
    doc = nlp(s)
    for token in doc:
        if token.pos_ ==  "VERB" or token.pos_ == "AUX":
            return False
    return True

def is_words(log_token: str):
    if bool(re.search(r'\d', log_token)) or not bool(re.search(r'[A-Za-z]', log_token)):
        return False
    log_token = re.sub(r'[^A-Za-z]', '', log_token)
    doc = nlp(log_token)
    for token in doc:
        if token.pos_ in ["X", "SYM", "PUNCT", "NUM", "PROPN", "INTJ"]:
            return False
    return True

def only_differs_at_wildcards(token1: str, token2: str) -> bool:
    token1 = token1.replace("<*>", "")
    token2 = token2.replace("<*>", "")
    if token1.strip() == token2.strip():
        return True
    return False

def split_camel(word: str):
    if not word:
        return []
    result = []
    current = word[0]
    for ch in word[1:]:
        if ch.isupper():
            result.append(current)
            current = ch
        else:
            current += ch
    result.append(current)
    return result

def longest_common_sequence_words(str1, str2):
    words1, words2 = str1.split(), str2.split()

    dp = [[0] * (len(words2) + 1) for _ in range(len(words1) + 1)]
    for i in range(1, len(words1) + 1):
        for j in range(1, len(words2) + 1):
            if words1[i - 1] == words2[j - 1]:
                dp[i][j] = 1 + dp[i - 1][j - 1]
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs_num = dp[len(words1)][len(words2)]

    lcs = []
    i, j = len(words1), len(words2)
    while i > 0 and j > 0:
        if words1[i - 1] == words2[j - 1]:
            lcs.append(words1[i - 1])
            i -= 1
            j -= 1
        elif dp[i - 1][j] > dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    lcs.reverse()

    return lcs, lcs_num

def merge_consecutive_placeholders(tokens):
    if not tokens:
        return []
    if "replace token" in tokens[0]:
        merged = ["<replace token>"]
    else:
        merged = [tokens[0]]
    for idx, token in enumerate(tokens[1:], start=1):
        if tokens[idx - 1] == token and "replace token" in tokens[idx - 1]:
            continue
        else:
            if "replace token" in token:
                merged.append("<replace token>")
            else:
                merged.append(token)
    return merged

def split_list_with_placeholders(lst, sep):
    result = []
    temp = []
    for item in lst:
        if item == sep:
            result.append(temp)
            temp = []
        else:
            temp.append(item)
    result.append(temp)
    return result

# Find the longest common subsequence and use it to align differing parts
# between the template and the similar template for one-to-one correspondence.
def check_whether_need_merge(log_template: str, similar_log_template: str) -> bool:

    longest_common_sequence, max_len = longest_common_sequence_words(log_template, similar_log_template)

    log_template_tokens = log_template.split()
    similar_log_template_tokens = similar_log_template.split()

    j = 0
    for i in range(len(log_template_tokens)):
        if j < max_len and log_template_tokens[i] == longest_common_sequence[j]:
            log_template_tokens[i] = ''
            j += 1

    j = 0
    for i in range(len(similar_log_template_tokens)):
        if j < max_len and similar_log_template_tokens[i] == longest_common_sequence[j]:
            similar_log_template_tokens[i] = ''
            j += 1

    final_log_template_tokens, final_similar_log_template_tokens = [], []

    store_list = []
    for log_template_token in log_template_tokens:
        if not log_template_token:
            final_log_template_tokens.append(store_list)
            store_list = []
        else:
            store_list.append(log_template_token)
    final_log_template_tokens.append(store_list)

    store_list = []
    for similar_log_template_token in similar_log_template_tokens:
        if not similar_log_template_token:
            final_similar_log_template_tokens.append(store_list)
            store_list = []
        else:
            store_list.append(similar_log_template_token)
    final_similar_log_template_tokens.append(store_list)

    print("----------- Check whether need merge -----------")
    print(f"Corresponding tokens: {final_log_template_tokens}")
    print(f"Corresponding similar tokens:{final_similar_log_template_tokens}")

    if len(final_log_template_tokens) != len(final_similar_log_template_tokens):
        print("check merge error")
        return False

    for log_token, similar_log_token in zip(final_log_template_tokens, final_similar_log_template_tokens):

        if not log_token and not similar_log_token:
            continue

        if check_whether_corresponding_tokens_need_merge(log_token, similar_log_token, log_template, similar_log_template):
            return True

    return False

def check_whether_corresponding_tokens_need_merge(tokens: list[str], similar_tokens: list[str], log_template1: str, log_template2: str):
    if not tokens and not similar_tokens:
        return False

    # Tokens only differ at "<*>", merge them
    if len(tokens) == len(similar_tokens):
        for token, similar_token in zip(tokens, similar_tokens):
            if only_differs_at_wildcards(token, similar_token):
                return True

    # Merge only tokens of the same type; do not merge tokens of different types.
    # For example, merge English-only tokens with English-only, and alphanumeric tokens with alphanumeric only.
    token_pure_english = all(is_pure_english(token) for token in tokens)

    similar_token_pure_english = all(is_pure_english(similar_token) for similar_token in similar_tokens)

    if token_pure_english and similar_token_pure_english:

        if has_different_symbols(" ".join(tokens), " ".join(similar_tokens)):
            return False

    if not token_pure_english and not similar_token_pure_english:
        return True

    # Do not merge if a verb is present, or if both tokens contain only normal words.
    token_without_verbs = all(is_not_verb(token) for token in tokens)
    token_without_normals = all(not is_words(token) for token in tokens)

    similar_token_without_verbs = all(is_not_verb(similar_token) for similar_token in similar_tokens)
    similar_token_without_normals = all(not is_words(similar_token) for similar_token in similar_tokens)

    if not (
            token_without_verbs and similar_token_without_verbs and (token_without_normals or similar_token_without_normals)):
        return False

    if '/' in "".join(tokens) or '/' in "".join(similar_tokens):
        return True

    if sum(s.count("<*>") for s in tokens) != sum(s.count("<*>") for s in similar_tokens):
        return True

    return False

class ParsingCache:

    def __init__(self, model_name, base_url, api_key, threshold, is_functioning = True):
        super().__init__()

        self.is_functioning = is_functioning
        self.cache_bucket = CacheBucket()
        self.cache_tree = CacheTree()
        self.model = model_name
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.total_query_times = 0
        self.total_consumed_tokens = 0
        self.threshold = threshold
        self.user_prompt = ""

        self.system_prompt = (
            "You are a log template generalization assistant. "
            "Your task is to merge two similar log templates into a single generalized template by "
            "identifying and replacing all differing parts with a wildcard \"<*>\".\n"
        )

        self.matched_tokens_record = defaultdict(list)

    def match(self, log: str) -> Tuple[str, str, list]:

        template, template_id, parameter_str =  self.cache_tree.match_event(log)

        if not self.is_functioning:
            return template, template_id, parameter_str

        if template == "NoMatch":
            return template, template_id, parameter_str

        wildcard = "(.*?)"
        regex_pattern = "^" + re.escape(template).replace(r"<\*>", wildcard) + "$"
        match = re.fullmatch(regex_pattern, log)

        # For a template, re-query if the token match pattern(the number of matched tokens for each part) is never seen before and contains normal parts.
        # This prevents a general template from fully covering a specific template,
        # ensuring the LLM can generate a new specific template for new logs.
        if match and [len(group.split()) for group in match.groups()] not in self.matched_tokens_record[template]:
            self.add_matched_tokens_record(template, log)
            without_normals = True
            for matched in match.groups():
                without_normals = without_normals and all(not is_words(token) for token in matched.split()) and not ('=' in matched or ':' in matched)
            if not without_normals:
                print("susceptible too general")
                print(f"Template: {template}")
                print(f"Log: {log}")
                template = "NoMatch"
                template_id = "NoMatch"
                parameter_str = []

        return template, template_id, parameter_str

    def merge_two_templates(self, log_template1: str, log_template2: str) -> str:

        self.user_prompt = textwrap.dedent("""
                Respond ONLY with the final result in this exact format:

                Generalized Template: <your result here>

                - Do not include explanations.
                - Do not repeat the task.
                - Do not include examples.
                - Do not add any other words or punctuation.
                
                [Example]
                Input Template 1: Received file from user Alice at path /home/alice/file.txt
                Input Template 2: Received file from user Bob at path /home/bob/data.csv
                Generalized Template: Received file from user <*> at path <*>
                
                --- Example Above / Task Below ---

                [Task]
                Input Template 1: {}
                Input Template 2: {}
                Generalized Template:
                """).format(log_template1, log_template2)

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.user_prompt},
        ]

        retry_times = 0
        while retry_times < 3:
            try:
                if retry_times != 0:
                    print(f"parsing cache module retry times = {retry_times}")
                answers = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0,
                    # seed=1603,
                    # n=1,
                    # stop=None,
                    # request extras from config, e.g. reasoning off on Ollama
                    extra_body=config.extra_body,
                )

                if not [response.message.content for response in answers.choices][0]:
                    retry_times += 1
                    continue
                else:
                    break
            except Exception as e:
                print("parsing cache module Exception :", e)
                if "list index out of range" in str(e):
                    break
                retry_times += 1

        response = extract_template_from_response([response.message.content for response in answers.choices][0])
        response = FormatCorrectionHelper(config.use_format_check).check_format(log_template1, response)
        response = FormatCorrectionHelper(config.use_format_check).check_format(log_template2, response)

        usage = answers.usage
        self.total_query_times += 1
        self.total_consumed_tokens += usage.total_tokens

        print("Total caching query times = " + str(self.total_query_times))
        print("Total caching tokens consumed = " + str(self.total_consumed_tokens))

        print("\t============  LLM Merge Response  ====================")
        print(response)

        merge_result, post_processed_result = post_process_template(response, [])

        if not post_processed_result:
            return ""

        wildcard = "(.*?)"
        regex_pattern = "^" + re.escape(merge_result).replace(r"<\*>", wildcard) + "$"
        match_result1 = re.fullmatch(regex_pattern, log_template1)
        match_result2 = re.fullmatch(regex_pattern, log_template2)

        if not match_result1 or not match_result2:
            merge_result = ""

        return merge_result

    def add_template(self, log_message: str, log_template: str) -> Tuple[str, int]:

        if not self.is_functioning:
            new_idx = self.cache_tree.add_templates(log_template)
            self.cache_bucket.add_template(log_template, new_idx)
            self.add_matched_tokens_record(log_template, log_message)
            return log_template, new_idx

        similar_log_template, similar_index = self.cache_bucket.find_most_similar_template(log_template, self.threshold)

        if similar_log_template == log_template:
            self.add_matched_tokens_record(log_template, log_message)
            return log_template, similar_index

        if not similar_log_template or not check_whether_need_merge(log_template, similar_log_template):
            if similar_log_template:
                print("log_template1: " + log_template)
                print("log_template2: " + similar_log_template)
                print("fail to pass check to merge")
            new_idx = self.cache_tree.add_templates(log_template)
            self.cache_bucket.add_template(log_template, new_idx)
            self.add_matched_tokens_record(log_template, log_message)
            return log_template, new_idx
        else:
            # Decide between manual merging and LLM-based merging based on template length and merge strategy:
            # - If templates have the same length and only-replacement similarity meets the threshold,
            #   manually merge differing tokens one by one.
            # - Otherwise, use the LLM to perform the merge.
            print("----------- Attempting to merge -----------")
            print(f"Template1: {log_template}")
            print(f"Template2: {similar_log_template}")

            merged_log_template2 = ""

            if len(log_template.split()) == len(similar_log_template.split()) and compute_similarity_only_replace(log_template, similar_log_template) >= self.threshold:
                merged_log_template, merged_log_template2 = manual_merge_two_templates(log_template, similar_log_template)
            else:
                merged_log_template = self.merge_two_templates(log_template, similar_log_template)

            if merged_log_template == merged_log_template2 or not merged_log_template2:
                merged_log_template = check_template_too_general(merged_log_template, log_template,
                                                                 similar_log_template)

                print("----------- Fully merge result-----------")
                print(f"Result: {merged_log_template}")

                merged_log_template, _ = post_process_template(merged_log_template, [])

                if not merged_log_template or not check_match_simply(log_message, merged_log_template):
                    new_idx = self.cache_tree.add_templates(log_template)
                    self.cache_bucket.add_template(log_template, new_idx)
                    self.add_matched_tokens_record(log_template, log_message)
                    return log_template, new_idx

                delete_result, old_idx = self.cache_tree.delete(similar_log_template)

                self.cache_bucket.delete_template(similar_log_template, similar_index)

                if delete_result:
                    self.cache_tree.add_templates(merged_log_template, old_idx)
                    self.cache_bucket.add_template(merged_log_template, old_idx)
                    self.add_matched_tokens_record(merged_log_template, log_message)
                    return merged_log_template, old_idx
                else:
                    print(
                        "Parsing cache query result inconsistent happens, template in bucket: " + similar_log_template + " index: " + str(
                            similar_index) + " not found")
                    new_idx = self.cache_tree.add_templates(log_template)
                    self.cache_bucket.add_template(log_template, new_idx)
                    self.add_matched_tokens_record(log_template, log_message)
                    return log_template, new_idx
            else:
                print("----------- Partly merge result-----------")
                print(f"Result1: {merged_log_template}")
                print(f"Result2: {merged_log_template2}")

                merged_log_template2, _ = post_process_template(merged_log_template2, [])

                if merged_log_template2:
                    delete_result, old_idx = self.cache_tree.delete(similar_log_template)
                    self.cache_bucket.delete_template(similar_log_template, similar_index)

                    if delete_result:
                        self.cache_tree.add_templates(merged_log_template2, old_idx)
                        self.cache_bucket.add_template(merged_log_template2, old_idx)
                    else:
                        print(
                            "Parsing cache query result inconsistent happens, template in bucket: " + similar_log_template + " index: " + str(
                                similar_index) + " not found")
                        new_idx = self.cache_tree.add_templates(merged_log_template2)
                        self.cache_bucket.add_template(merged_log_template2, new_idx)

                merged_log_template, _ = post_process_template(merged_log_template, [])

                if not merged_log_template or not check_match_simply(log_message, merged_log_template):
                    new_idx = self.cache_tree.add_templates(log_template)
                    self.cache_bucket.add_template(log_template, new_idx)
                    self.add_matched_tokens_record(log_template, log_message)
                    return log_template, new_idx
                else:
                    new_idx = self.cache_tree.add_templates(merged_log_template)
                    self.cache_bucket.add_template(merged_log_template, new_idx)
                    self.add_matched_tokens_record(merged_log_template, log_message)
                    return merged_log_template, new_idx

    # Track the number of tokens matched by each wildcard in a template.
    def add_matched_tokens_record(self, log_template: str, log: str):
        wildcard = "(.*?)"
        regex_pattern = "^" + re.escape(log_template).replace(r"<\*>", wildcard) + "$"
        match = re.fullmatch(regex_pattern, log)

        if match:
            self.matched_tokens_record[log_template].append([len(group.split()) for group in match.groups()])